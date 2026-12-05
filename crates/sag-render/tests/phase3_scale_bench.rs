//! Phase 3 `--release` GPU Scale, 2-Phase Hi-Z Indirect Culling, `1,024`-Light Froxel Forward+,
//! and `100,000+` Voxel-Nanite (`u64` Bitmask DDA + 6-Byte SGGX) Forest Benchmarks (`TDD-005` v2.1 / `TDD-007` v2.1).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

/// Prevents concurrent benchmark threads from saturating the single physical GPU simultaneously during timing!
static GPU_BENCH_LOCK: Mutex<()> = Mutex::new(());

use glam::{Mat4, Quat, Vec3};
use sag_anim::GpuBoneMat3x4;
use sag_assets::{
    cook_botanical_tree_dag, cook_mesh_data, generate_proxy_mesh, Aabb, AssetKind, AssetSlot,
    BotanicalTreePreset, ColliderSpec, MeshBudget, OverridePolicy, PivotKind, ProxyRecipe,
    SemanticRole, VoxelDistanceConfig, VoxelScalabilityPreset,
};
use sag_render::{
    build_post_tonemap_gizmo_and_volume_lines, CameraMode, CameraUniformData,
    ClusteredPhase3Engine, DirectionalLightInput, GizmoAxisId, GizmoDrawSpec, GizmoModeKind,
    HorizonVistaCellInput, Phase3SceneInput, PointLightInput, RenderError, SharedGpuContext,
    SpotLightInput, VolumeOverlayBox,
};
use sag_terrain::{
    build_clipmap_rings, ScatteredFoliageInstanceGpu, TerrainCellTile, TerrainWorld,
};
use sag_ui::{build_hud_primitives, HudLayoutManifest, HudTelemetryState};
use sag_vfx::{VfxEmitterSpec, VfxPreset, VfxSystem};

fn make_cooked_slot_mesh(recipe: ProxyRecipe, bounds: Aabb, role: SemanticRole) -> sag_assets::CookedMesh {
    let mesh = generate_proxy_mesh(&AssetSlot {
        kind: AssetKind::Mesh3D,
        semantic_role: role,
        bounds_local: bounds,
        pivot: PivotKind::BottomCenter,
        collider: ColliderSpec::None,
        proxy_recipe: recipe,
        sockets: Vec::new(),
        budgets: MeshBudget::default(),
        override_policy: OverridePolicy::AllowHumanAndAi,
    });
    cook_mesh_data(&mesh).expect("cook proxy mesh")
}

#[test]
fn bench_phase3_100k_voxel_nanite_forest_4_bands_hiz_and_sggx_transmittance() {
    let _gpu_guard = GPU_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = match SharedGpuContext::new_headless(None) {
        Ok(c) => c,
        Err(RenderError::NoAdapter) => return,
        Err(e) => panic!("SharedGpuContext::new_headless failed: {e}"),
    };
    let is_cpu_adapter = ctx.adapter_info.device_type == wgpu::DeviceType::Cpu;

    let mut engine =
        ClusteredPhase3Engine::new(&ctx, 1280, 720, wgpu::TextureFormat::Bgra8UnormSrgb);

    // 1. Cook Kovir AlpineSpruce Cluster-DAG (`64 B` u64 bricks + 6-Byte SGGX + hero meshopt LODs)
    let spruce_dag =
        cook_botanical_tree_dag(BotanicalTreePreset::AlpineSpruce, 19.0, 2026).expect("spruce dag");
    assert!(!spruce_dag.fine_bricks.is_empty());
    assert!(!spruce_dag.coarse_bricks.is_empty());
    engine
        .upload_voxel_nanite_dag(&ctx, &spruce_dag)
        .expect("upload spruce dag");

    // Register an opaque granite ridge wall mesh to test Reverse-Z Hi-Z canopy occlusion!
    let ridge_cooked = make_cooked_slot_mesh(
        ProxyRecipe::ChamferedBox {
            bevel: 0.05,
            grid_scale_m: 2.0,
        },
        Aabb::new([-28.0, 0.0, -4.0], [28.0, 32.0, 4.0]),
        SemanticRole::Environment,
    );
    let ridge_batch = engine
        .register_cooked_mesh(&ctx, &ridge_cooked, [0.35, 0.34, 0.33, 1.0], 0.02, 0.78)
        .expect("register ridge");

    // 2. Deterministically populate `104,000` botanical forest trees (`325 x 320` grid across ~3.6 km x 3.6 km)!
    let cols = 325usize;
    let rows = 320usize;
    let total_trees = cols * rows; // 104,000 Voxel-Nanite trees!
    assert_eq!(total_trees, 104_000);

    let mut forest = Vec::with_capacity(total_trees);
    for r in 0..rows {
        for c in 0..cols {
            let idx = (r * cols + c) as u32;
            let h = idx.wrapping_mul(0x9E37_79B9) ^ (idx >> 13);
            let jx = ((h & 0xFF) as f32 / 255.0 - 0.5) * 7.5;
            let jz = (((h >> 8) & 0xFF) as f32 / 255.0 - 0.5) * 7.5;
            let wx = (c as f32 - (cols as f32 * 0.5)) * 11.2 + jx;
            let wz = -(r as f32) * 11.2 + 120.0 + jz;
            let wy = ((wx * 0.006).sin() + (wz * 0.005).cos()) * 6.0;
            let scale = 0.82 + (((h >> 16) & 0xFF) as f32 / 255.0) * 0.45;
            let yaw = (((h >> 24) & 0xFF) as f32 / 255.0) * std::f32::consts::TAU;
            let q = Quat::from_rotation_y(yaw);
            forest.push(ScatteredFoliageInstanceGpu {
                pos_scale: [wx, wy, wz, scale],
                rot_quat: [q.x, q.y, q.z, q.w],
                meta_u32: [0, (h & 0xFFFF) | (48_000u32 << 16), h, 0],
            });
        }
    }
    engine.upload_persistent_vnanite_trees(&ctx, &forest);

    let cam = CameraUniformData {
        position: Vec3::new(0.0, 14.0, 42.0),
        target: Vec3::new(0.0, 11.0, -180.0),
        up: Vec3::Y,
        mode: CameraMode::Perspective3D {
            fov_y_deg: 65.0,
            near: 0.25,
            far: 2200.0,
        },
    };
    let horizon_vistas = [
        HorizonVistaCellInput {
            cell_xz: [-2, -7],
            base_elevation_m: 14.0,
            canopy_density: 1.2,
        },
        HorizonVistaCellInput {
            cell_xz: [0, -7],
            base_elevation_m: 18.0,
            canopy_density: 1.3,
        },
        HorizonVistaCellInput {
            cell_xz: [2, -7],
            base_elevation_m: 15.0,
            canopy_density: 1.1,
        },
    ];

    // Place ridge occluder at z = -95m blocking part of the distant valley
    let occluders = [(ridge_batch, Mat4::from_translation(Vec3::new(-32.0, -2.0, -95.0)), 0u32)];

    let high_cfg = VoxelDistanceConfig::from_preset(VoxelScalabilityPreset::High);
    let low_cfg = VoxelDistanceConfig::from_preset(VoxelScalabilityPreset::Low);

    let mk_input = |vcfg: VoxelDistanceConfig, sun_dir: [f32; 3], t: f32| Phase3SceneInput {
        camera: cam,
        sun: DirectionalLightInput {
            direction: sun_dir,
            color: [1.0, 0.93, 0.80],
            intensity: 4.2,
        },
        point_lights: &[],
        spot_lights: &[],
        opaque_instances: &occluders,
        bone_palettes_3x4: &[GpuBoneMat3x4::IDENTITY],
        terrain_clipmap_rings: &[],
        vnanite_trees: &[], // Uses GPU-resident 104,000 persistent trees (`0` PCIe tree copy/frame!)
        horizon_vista_cells: &horizon_vistas,
        voxel_distance_cfg: vcfg,
        vfx_particles: &[],
        post_tonemap_lines: &[],
        hud_primitives: &[],
        time_sec: t,
        wind_dir_xz: [0.82, 0.57],
        wind_speed: 1.35,
        fog_color: [0.36, 0.46, 0.58],
        fog_density: 0.00065,
        bloom_intensity: 0.18,
        exposure: 1.08,
    };

    // Seed Hi-Z on Frame 1, then inspect High vs Low (Older-GPU) 4-Band culling counts on Frame 2 & 3!
    let _ = engine.render_frame_phase3(&ctx, &mk_input(high_cfg, [-0.35, -0.42, 0.84], 0.5), None);
    let tel_high =
        engine.render_frame_phase3(&ctx, &mk_input(high_cfg, [-0.35, -0.42, 0.84], 0.6), None);
    let (band0_high, band1_bricks_high) = engine.readback_vnanite_cull_counts(&ctx);

    let _ = engine.render_frame_phase3(&ctx, &mk_input(low_cfg, [-0.35, -0.42, 0.84], 0.7), None);
    let (band0_low, band1_bricks_low) = engine.readback_vnanite_cull_counts(&ctx);

    println!(
        "[Voxel-Nanite 104k Forest] Adapter='{}' ({:?}) | High: band0_hero={}, band1_bricks={}, indirect_draws={} | Low (Older-GPU): band0_hero={}, band1_bricks={}",
        ctx.adapter_info.name,
        ctx.capability_tier,
        band0_high,
        band1_bricks_high,
        tel_high.indirect_draw_calls_issued,
        band0_low,
        band1_bricks_low,
    );

    assert_eq!(tel_high.submitted_vnanite_trees, 104_003);
    assert!(
        band1_bricks_high > 100 && band1_bricks_low > 100,
        "expected visible Band-1 u64 voxel bricks: high={band1_bricks_high}, low={band1_bricks_low}"
    );
    assert!(
        band0_low <= band0_high,
        "Low (older-GPU) preset must pull voxel transition closer and never emit more Band-0 hero trees than High ({band0_low} vs {band0_high})"
    );
    // Naive instancing would issue 104,000 draw calls; our pipeline issues <= 8 total indirect draws!
    assert!(
        tel_high.indirect_draw_calls_issued <= 8,
        "expected <= 8 indirect draws for 104,000 forest trees, got {}",
        tel_high.indirect_draw_calls_issued
    );

    // 3. Timed 16-frame steady-state GPU benchmark (`device.poll(Maintain::Wait)`)!
    for w in 0..4 {
        let _ = engine.render_frame_phase3(
            &ctx,
            &mk_input(high_cfg, [-0.35, -0.42, 0.84], 1.0 + w as f32 * 0.016),
            None,
        );
    }
    ctx.device.poll(wgpu::Maintain::Wait);

    let timed_frames = 16u32;
    let bench_start = Instant::now();
    for f in 0..timed_frames {
        let _ = engine.render_frame_phase3(
            &ctx,
            &mk_input(high_cfg, [-0.35, -0.42, 0.84], 2.0 + f as f32 * 0.016),
            None,
        );
    }
    ctx.device.poll(wgpu::Maintain::Wait);
    let avg_gpu_ms = (bench_start.elapsed().as_secs_f64() * 1000.0) / (timed_frames as f64);
    println!(
        "[Voxel-Nanite 104k Forest @ 1280x720] Synced GPU Frame Time = {:.3} ms/frame ({:.1} FPS)",
        avg_gpu_ms,
        1000.0 / avg_gpu_ms.max(0.001)
    );

    let budget_ms = if is_cpu_adapter {
        120.0
    } else if cfg!(debug_assertions) {
        18.0
    } else {
        6.50
    };
    assert!(
        avg_gpu_ms <= budget_ms,
        "104,000 Voxel-Nanite forest frame time {:.3} ms exceeded {:.2} ms budget on adapter '{}'",
        avg_gpu_ms,
        budget_ms,
        ctx.adapter_info.name
    );

    // 4. Read back 1280x720 output sRGB texture to verify rich lit canopy & sky pixels!
    let bpr = (1280u32 * 4).div_ceil(256) * 256;
    let read_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sag_bench_readback"),
        size: (bpr * 720) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::ImageCopyTexture {
            texture: engine.headless_output_texture(),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::ImageCopyBuffer {
            buffer: &read_buf,
            layout: wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(720),
            },
        },
        wgpu::Extent3d {
            width: 1280,
            height: 720,
            depth_or_array_layers: 1,
        },
    );
    ctx.queue.submit(std::iter::once(enc.finish()));
    let slice = read_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    ctx.device.poll(wgpu::Maintain::Wait);
    let mapped = slice.get_mapped_range();
    // Bgra8UnormSrgb: byte[0]=B, byte[1]=G, byte[2]=R
    let mut lit_px = 0usize;
    let mut green_canopy_px = 0usize;
    for y in 0..720usize {
        let row = &mapped[y * (bpr as usize)..y * (bpr as usize) + 1280 * 4];
        for &[b, g, r, _] in row.as_chunks::<4>().0 {
            if r > 10 || g > 10 || b > 10 {
                lit_px += 1;
            }
            if y >= 260 && g > r && g > b && g > 20 {
                green_canopy_px += 1;
            }
        }
    }
    drop(mapped);
    read_buf.unmap();
    assert!(lit_px > 600_000, "expected >600k lit HD pixels, got {lit_px}");
    assert!(
        green_canopy_px > 10_000,
        "expected >10k green SGGX pine canopy pixels in lower half of frame, got {green_canopy_px}"
    );
}

#[test]
fn bench_phase3_250k_pbr_1024_lights_4csm_terrain_anim_vfx_and_hud() {
    let _gpu_guard = GPU_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = match SharedGpuContext::new_headless(None) {
        Ok(c) => c,
        Err(RenderError::NoAdapter) => return,
        Err(e) => panic!("SharedGpuContext::new_headless failed: {e}"),
    };
    let is_cpu_adapter = ctx.adapter_info.device_type == wgpu::DeviceType::Cpu;

    let mut engine =
        ClusteredPhase3Engine::new(&ctx, 1280, 720, wgpu::TextureFormat::Bgra8UnormSrgb);

    // 1. Register 4 distinct `.sagmesh` batches (`28 B/vtx` de-interleaved + 4 meshopt LODs)
    let m0 = make_cooked_slot_mesh(
        ProxyRecipe::ChamferedBox {
            bevel: 0.08,
            grid_scale_m: 1.0,
        },
        Aabb::new([-0.8, 0.0, -0.8], [0.8, 2.6, 0.8]),
        SemanticRole::Cover,
    );
    let m1 = make_cooked_slot_mesh(
        ProxyRecipe::Cylinder { segments: 12 },
        Aabb::new([-0.6, 0.0, -0.6], [0.6, 3.2, 0.6]),
        SemanticRole::Environment,
    );
    let m2 = make_cooked_slot_mesh(
        ProxyRecipe::Capsule { segments: 10 },
        Aabb::new([-0.45, 0.0, -0.45], [0.45, 1.9, 0.45]),
        SemanticRole::Character,
    );
    let m3 = make_cooked_slot_mesh(
        ProxyRecipe::ChamferedBox {
            bevel: 0.14,
            grid_scale_m: 0.5,
        },
        Aabb::new([-1.8, 0.0, -0.5], [1.8, 3.4, 0.5]),
        SemanticRole::Environment,
    );

    let b0 = engine
        .register_cooked_mesh(&ctx, &m0, [0.76, 0.72, 0.66, 1.0], 0.05, 0.68)
        .unwrap();
    let b1 = engine
        .register_cooked_mesh(&ctx, &m1, [0.58, 0.62, 0.68, 1.0], 0.25, 0.48)
        .unwrap();
    let b2 = engine
        .register_cooked_mesh(&ctx, &m2, [0.84, 0.42, 0.28, 1.0], 0.12, 0.52)
        .unwrap();
    let b3 = engine
        .register_cooked_mesh(&ctx, &m3, [0.48, 0.46, 0.44, 1.0], 0.04, 0.78)
        .unwrap();
    let batches = [b0, b1, b2, b3];

    // 2. Upload `250,000` persistent GPUScene `GpuObjectRecord` instances (`500 x 500` across a `7 km x 7 km` world)!
    let side = 500usize;
    let total_objs = side * side; // 250,000 PBR instances!
    assert_eq!(total_objs, 250_000);
    let mut instances = Vec::with_capacity(total_objs);
    for rz in 0..side {
        for cx in 0..side {
            let idx = rz * side + cx;
            let b_id = batches[idx & 3];
            let wx = (cx as f32 - 250.0) * 14.0;
            let wz = (rz as f32 - 250.0) * 14.0;
            let bone_flag = if (idx & 3) == 2 { 1u32 << 16 } else { 0u32 };
            instances.push((b_id, Mat4::from_translation(Vec3::new(wx, 0.0, wz)), bone_flag));
        }
    }
    engine.upload_persistent_opaque_instances(&ctx, &instances, Vec3::ZERO);

    // 3. Upload procedural Alpine `TerrainWorld` + `6` toroidal clipmap rings
    let mut terrain = TerrainWorld::new(2026);
    terrain.insert_tile(TerrainCellTile::new_procedural_alpine([0, 0], 2026, 8.0));
    engine.upload_terrain_world(&ctx, &terrain);
    let clipmap_rings = build_clipmap_rings([0.0, 28.0], 6, 2.0, 24);

    // 4. Build `1,024` dynamic lights (`1,000` point + `24` spot) for `16x9x24` 3D Froxel Light Culling!
    let mut point_lights = Vec::with_capacity(1000);
    for i in 0..1000u32 {
        let px = ((i % 40) as f32 - 20.0) * 12.0;
        let pz = ((i / 40) as f32 - 12.0) * 12.0;
        point_lights.push(PointLightInput {
            position: [px, 4.5, pz],
            radius: 16.0,
            color: [1.0, 0.80, 0.52],
            intensity: 4.0,
        });
    }
    let mut spot_lights = Vec::with_capacity(24);
    for s in 0..24u32 {
        spot_lights.push(SpotLightInput {
            position: [(s as f32 - 12.0) * 8.0, 9.0, -18.0],
            radius: 26.0,
            direction: [0.0, -0.75, -0.66],
            color: [0.85, 0.92, 1.0],
            intensity: 10.0,
            inner_cone_deg: 16.0,
            outer_cone_deg: 30.0,
        });
    }

    // 5. VFX + Post-Tonemap Oriented Volume & 3D Gizmo + `sag-ui` Runtime HUD
    let mut vfx = VfxSystem::with_capacity(512, 42);
    vfx.spawn_burst(
        &VfxEmitterSpec::from_preset(VfxPreset::EmbersAndTorches),
        Vec3::new(0.0, 3.0, -10.0),
        Vec3::Y,
    );
    vfx.step(1.0 / 60.0, Vec3::new(0.6, 0.0, 0.2));

    let cam = CameraUniformData {
        position: Vec3::new(0.0, 12.0, 28.0),
        target: Vec3::new(0.0, 4.0, -60.0),
        up: Vec3::Y,
        mode: CameraMode::Perspective3D {
            fov_y_deg: 65.0,
            near: 0.25,
            far: 1600.0,
        },
    };
    let hud_prims = build_hud_primitives(
        &HudLayoutManifest::preset_combat_and_exploration_hud(),
        &HudTelemetryState::default(),
        1280.0,
        720.0,
        1.0,
        cam.view_proj(16.0 / 9.0),
    );
    let mut vol_yaws = BTreeMap::new();
    vol_yaws.insert("vol/alpine_keep".to_string(), 25.0);
    let post_lines = build_post_tonemap_gizmo_and_volume_lines(
        cam.position,
        &[VolumeOverlayBox {
            volume_id: "vol/alpine_keep".into(),
            center: Vec3::new(0.0, 4.0, -24.0),
            half_extents: Vec3::new(12.0, 4.0, 12.0),
            color: [0.20, 0.85, 0.58, 0.9],
            selected: true,
        }],
        &vol_yaws,
        Some(&GizmoDrawSpec {
            origin: Vec3::new(0.0, 2.0, -14.0),
            rotation: Quat::IDENTITY,
            world_scale: 1.5,
            mode: GizmoModeKind::Move,
            active_axis: GizmoAxisId::Y,
        }),
    );

    let bones = [
        GpuBoneMat3x4::IDENTITY,
        GpuBoneMat3x4::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.15, 0.0))),
    ];

    let scene_in = Phase3SceneInput {
        camera: cam,
        sun: DirectionalLightInput::default(),
        point_lights: &point_lights,
        spot_lights: &spot_lights,
        opaque_instances: &[], // Uses GPU-resident 250,000 persistent GpuObjectRecords!
        bone_palettes_3x4: &bones,
        terrain_clipmap_rings: &clipmap_rings,
        vnanite_trees: &[],
        horizon_vista_cells: &[],
        voxel_distance_cfg: VoxelDistanceConfig::default(),
        vfx_particles: vfx.gpu_particles(),
        post_tonemap_lines: &post_lines,
        hud_primitives: &hud_prims,
        time_sec: 1.0,
        wind_dir_xz: [0.7, 0.7],
        wind_speed: 1.0,
        fog_color: [0.35, 0.45, 0.58],
        fog_density: 0.0008,
        bloom_intensity: 0.20,
        exposure: 1.05,
    };

    // Warmup 4 frames (populates Hi-Z Pyramid and steady-state transient heap)
    let mut last_tel = engine.render_frame_phase3(&ctx, &scene_in, None);
    for _ in 0..3 {
        last_tel = engine.render_frame_phase3(&ctx, &scene_in, None);
    }
    ctx.device.poll(wgpu::Maintain::Wait);

    let lod_counts = engine.readback_opaque_lod_counts(&ctx);
    let surviving_objs: u32 = lod_counts.into_iter().sum();
    assert_eq!(last_tel.submitted_pbr_instances, 250_000);
    assert_eq!(last_tel.submitted_dynamic_lights, 1024);
    assert!(
        surviving_objs > 0 && surviving_objs < 60_000,
        "2-Phase GPU Frustum + Hi-Z Culling must reject frustum-outside & occluded instances out of 250,000, got {surviving_objs} surviving"
    );
    assert!(
        lod_counts[0] > 0 && (lod_counts[1] + lod_counts[2] + lod_counts[3]) > 0,
        "GPU culler must dynamically select distant meshopt LOD1..LOD3 alongside near LOD0, got {:?}",
        lod_counts
    );

    let timed_frames = 16u32;
    let bench_start = Instant::now();
    for _ in 0..timed_frames {
        let _ = engine.render_frame_phase3(&ctx, &scene_in, None);
    }
    ctx.device.poll(wgpu::Maintain::Wait);
    let avg_gpu_ms = (bench_start.elapsed().as_secs_f64() * 1000.0) / (timed_frames as f64);

    println!(
        "[Phase 3 250k PBR + 1,024 Lights + 4-CSM + Terrain + PostFX + HUD @ 1280x720] Surviving={}/250,000 (LODs={:?}) | IndirectDraws={} | Synced GPU Frame Time = {:.3} ms/frame ({:.1} FPS)",
        surviving_objs,
        lod_counts,
        last_tel.indirect_draw_calls_issued,
        avg_gpu_ms,
        1000.0 / avg_gpu_ms.max(0.001)
    );

    let budget_ms = if is_cpu_adapter {
        120.0
    } else if cfg!(debug_assertions) {
        18.0
    } else {
        6.50
    };
    assert!(
        avg_gpu_ms <= budget_ms,
        "250k PBR + 1,024 lights GPU frame time {:.3} ms exceeded {:.2} ms budget on adapter '{}'",
        avg_gpu_ms,
        budget_ms,
        ctx.adapter_info.name
    );
}

#[test]
fn adversarial_band2_horizon_vista_isolation_and_whip_pan_disocclusion() {
    let _gpu_guard = GPU_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = match SharedGpuContext::new_headless(None) {
        Ok(c) => c,
        Err(RenderError::NoAdapter) => return,
        Err(e) => panic!("SharedGpuContext::new_headless failed: {e}"),
    };
    let mut engine =
        ClusteredPhase3Engine::new(&ctx, 640, 360, wgpu::TextureFormat::Rgba8UnormSrgb);

    let spruce_dag =
        cook_botanical_tree_dag(BotanicalTreePreset::AlpineSpruce, 18.0, 9001).expect("spruce");
    engine.upload_voxel_nanite_dag(&ctx, &spruce_dag);

    // Part A: Band-2 Horizon Vista Cells (`dist ~= 1,800m > horizon_hlod_start_m = 1,500m`) in strict isolation!
    let vista_cam = CameraUniformData {
        position: Vec3::new(0.0, 28.0, 40.0),
        target: Vec3::new(0.0, 20.0, -1800.0),
        up: Vec3::Y,
        mode: CameraMode::Perspective3D {
            fov_y_deg: 65.0,
            near: 0.25,
            far: 3000.0,
        },
    };
    let vistas = [
        HorizonVistaCellInput {
            cell_xz: [-1, -7],
            base_elevation_m: 12.0,
            canopy_density: 1.25,
        },
        HorizonVistaCellInput {
            cell_xz: [0, -7],
            base_elevation_m: 14.0,
            canopy_density: 1.35,
        },
        HorizonVistaCellInput {
            cell_xz: [1, -7],
            base_elevation_m: 12.0,
            canopy_density: 1.15,
        },
    ];
    let vista_in = Phase3SceneInput {
        camera: vista_cam,
        sun: DirectionalLightInput::default(),
        point_lights: &[],
        spot_lights: &[],
        opaque_instances: &[],
        bone_palettes_3x4: &[GpuBoneMat3x4::IDENTITY],
        terrain_clipmap_rings: &[],
        vnanite_trees: &[],
        horizon_vista_cells: &vistas,
        voxel_distance_cfg: VoxelDistanceConfig::from_preset(VoxelScalabilityPreset::High),
        vfx_particles: &[],
        post_tonemap_lines: &[],
        hud_primitives: &[],
        time_sec: 0.5,
        wind_dir_xz: [1.0, 0.0],
        wind_speed: 0.8,
        fog_color: [0.35, 0.45, 0.58],
        fog_density: 0.0002,
        bloom_intensity: 0.15,
        exposure: 1.05,
    };
    let _ = engine.render_frame_phase3(&ctx, &vista_in, None);
    let (v_band0, v_bricks) = engine.readback_vnanite_cull_counts(&ctx);
    assert_eq!(v_band0, 0, "Band-2 horizon vistas must never emit Band-0 hero meshes");
    assert_eq!(
        v_bricks, 48,
        "3 Band-2 WorldCell horizon vistas (>1500m) must emit 3 * 16 = 48 horizon canopy bricks, got {v_bricks}"
    );

    // Part B: Wall Occlusion -> Immediate Camera Whip-Pan Disocclusion (0 1-Frame Pop/Vanish!)
    let wall_cooked = make_cooked_slot_mesh(
        ProxyRecipe::ChamferedBox {
            bevel: 0.02,
            grid_scale_m: 1.0,
        },
        Aabb::new([-36.0, -4.0, -2.0], [36.0, 32.0, 2.0]),
        SemanticRole::Environment,
    );
    let pillar_cooked = make_cooked_slot_mesh(
        ProxyRecipe::Cylinder { segments: 12 },
        Aabb::new([-0.8, 0.0, -0.8], [0.8, 4.0, 0.8]),
        SemanticRole::Cover,
    );
    let wall_b = engine
        .register_cooked_mesh(&ctx, &wall_cooked, [0.4, 0.4, 0.4, 1.0], 0.05, 0.8)
        .unwrap();
    let pil_b = engine
        .register_cooked_mesh(&ctx, &pillar_cooked, [0.85, 0.3, 0.25, 1.0], 0.1, 0.5)
        .unwrap();

    let mut objs = vec![(wall_b, Mat4::from_translation(Vec3::new(0.0, 0.0, -12.0)), 0u32)];
    for i in 0..8 {
        let x = (i as f32 - 3.5) * 3.0;
        objs.push((pil_b, Mat4::from_translation(Vec3::new(x, 0.0, -36.0)), 0u32));
    }
    engine.upload_persistent_opaque_instances(&ctx, &objs, Vec3::ZERO);

    let mut hidden_trees = Vec::with_capacity(8);
    for i in 0..8 {
        let x = (i as f32 - 3.5) * 3.5;
        hidden_trees.push(ScatteredFoliageInstanceGpu {
            pos_scale: [x, 0.0, -48.0, 0.85],
            rot_quat: [0.0, 0.0, 0.0, 1.0],
            meta_u32: [0, 0, i as u32, 0],
        });
    }
    engine.upload_persistent_vnanite_trees(&ctx, &hidden_trees);

    let occluded_cam = CameraUniformData {
        position: Vec3::new(0.0, 4.0, 0.0),
        target: Vec3::new(0.0, 4.0, -40.0),
        up: Vec3::Y,
        mode: CameraMode::Perspective3D {
            fov_y_deg: 60.0,
            near: 0.25,
            far: 800.0,
        },
    };
    let mk_disocc_in = |cam: CameraUniformData, t: f32| Phase3SceneInput {
        camera: cam,
        sun: DirectionalLightInput::default(),
        point_lights: &[],
        spot_lights: &[],
        opaque_instances: &[],
        bone_palettes_3x4: &[GpuBoneMat3x4::IDENTITY],
        terrain_clipmap_rings: &[],
        vnanite_trees: &[],
        horizon_vista_cells: &[],
        voxel_distance_cfg: VoxelDistanceConfig::default(),
        vfx_particles: &[],
        post_tonemap_lines: &[],
        hud_primitives: &[],
        time_sec: t,
        wind_dir_xz: [1.0, 0.0],
        wind_speed: 0.0,
        fog_color: [0.3, 0.4, 0.5],
        fog_density: 0.0005,
        bloom_intensity: 0.1,
        exposure: 1.0,
    };

    // Frame 1 & Frame 2 behind the giant wall: all 8 pillars & 8 trees behind the wall are Hi-Z occluded!
    let _ = engine.render_frame_phase3(&ctx, &mk_disocc_in(occluded_cam, 1.0), None);
    let _ = engine.render_frame_phase3(&ctx, &mk_disocc_in(occluded_cam, 1.1), None);
    let surv_occluded = engine.readback_opaque_indirect_counts(&ctx);
    let (trees_b0_occ, trees_b1_occ) = engine.readback_vnanite_cull_counts(&ctx);
    assert_eq!(
        surv_occluded, 1,
        "Giant foreground wall must Hi-Z-occlude all 8 hidden pillars behind it (got {surv_occluded})"
    );
    assert_eq!(
        trees_b0_occ + trees_b1_occ,
        0,
        "Giant foreground wall must Hi-Z-occlude all 8 hidden trees behind it"
    );

    // Frame 3: Instant whip-pan / side-step to `(52, 8, -36)` looking straight down the row of 8 pillars & 8 trees!
    let exposed_cam = CameraUniformData {
        position: Vec3::new(52.0, 8.0, -36.0),
        target: Vec3::new(0.0, 2.0, -40.0),
        up: Vec3::Y,
        mode: CameraMode::Perspective3D {
            fov_y_deg: 70.0,
            near: 0.25,
            far: 800.0,
        },
    };
    let _ = engine.render_frame_phase3(&ctx, &mk_disocc_in(exposed_cam, 1.2), None);
    let surv_exposed = engine.readback_opaque_indirect_counts(&ctx);
    let (trees_b0_exp, trees_b1_exp) = engine.readback_vnanite_cull_counts(&ctx);
    assert!(
        surv_exposed >= 8,
        "2-Phase disocclusion must immediately recover all 8 newly exposed pillars on the whip-pan frame (got {surv_exposed})"
    );
    assert!(
        trees_b0_exp + trees_b1_exp > 0,
        "Current-frame Hi-Z VNanite culler must immediately render newly exposed trees on the whip-pan frame"
    );
}

#[test]
fn adversarial_brick_cap_overflow_bc7_streaming_and_multi_backend_warp_vulkan_portable() {
    let _gpu_guard = GPU_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // 1. Multi-Backend & Portable-Tier Verification: Vulkan + DX12 Hardware + DX12 Software WARP + Forced Portable Tier!
    let backend_matrix = [
        ("Vulkan-Hardware", wgpu::Backends::VULKAN, false, false),
        ("DX12-Hardware", wgpu::Backends::DX12, false, false),
        ("DX12-WARP-Fallback", wgpu::Backends::DX12, true, true),
        ("Forced-Portable-ArrayTier", wgpu::Backends::all(), false, true),
    ];
    let pillar_cooked = make_cooked_slot_mesh(
        ProxyRecipe::ChamferedBox {
            bevel: 0.06,
            grid_scale_m: 1.0,
        },
        Aabb::new([-1.0, 0.0, -1.0], [1.0, 3.0, 1.0]),
        SemanticRole::Cover,
    );
    let pine_dag =
        cook_botanical_tree_dag(BotanicalTreePreset::HighlandPine, 17.0, 404).expect("pine dag");

    let mut tested_adapters = 0usize;
    for (label, backends, force_fallback, force_portable) in backend_matrix {
        let ctx = match SharedGpuContext::new_headless_with_options(
            backends,
            force_fallback,
            force_portable,
            None,
        ) {
            Ok(c) => c,
            Err(RenderError::NoAdapter) => {
                println!("[Multi-Backend] Skipping '{label}' (adapter not present on host)");
                continue;
            }
            Err(e) => panic!("[Multi-Backend] '{label}' failed device init: {e}"),
        };
        if force_portable {
            assert_eq!(
                ctx.capability_tier,
                sag_render::GpuCapabilityTier::PortableArrayIndirect
            );
        }
        let mut eng =
            ClusteredPhase3Engine::new(&ctx, 256, 144, wgpu::TextureFormat::Rgba8UnormSrgb);
        eng.upload_voxel_nanite_dag(&ctx, &pine_dag);
        let b_id = eng
            .register_cooked_mesh(&ctx, &pillar_cooked, [0.85, 0.78, 0.70, 1.0], 0.1, 0.55)
            .unwrap();
        let custom_rgba = vec![210u8; 16 * 16 * 4];
        let slot = eng
            .register_rgba8_material_texture(&ctx, 16, 16, &custom_rgba, true)
            .expect("register rgba8 mat tex");
        eng.set_mesh_material_textures(&ctx, b_id, slot, 1, 2, 1.5);

        let mut vfx = VfxSystem::with_capacity(64, 7);
        vfx.spawn_burst(
            &VfxEmitterSpec::from_preset(VfxPreset::MorningMist),
            Vec3::new(0.0, 1.5, -8.0),
            Vec3::Y,
        );
        vfx.step(1.0 / 60.0, Vec3::ZERO);

        let cam = CameraUniformData {
            position: Vec3::new(0.0, 6.0, 18.0),
            target: Vec3::new(0.0, 3.0, -20.0),
            up: Vec3::Y,
            mode: CameraMode::Perspective3D {
                fov_y_deg: 60.0,
                near: 0.2,
                far: 1200.0,
            },
        };
        let hud = build_hud_primitives(
            &HudLayoutManifest::preset_combat_and_exploration_hud(),
            &HudTelemetryState::default(),
            256.0,
            144.0,
            1.0,
            cam.view_proj(16.0 / 9.0),
        );
        let trees = [ScatteredFoliageInstanceGpu {
            pos_scale: [4.0, 0.0, -32.0, 1.0],
            rot_quat: [0.0, 0.0, 0.0, 1.0],
            meta_u32: [0, 0, 1, 0],
        }];
        let objs = [(b_id, Mat4::from_translation(Vec3::new(-2.5, 0.0, 4.0)), 0u32)];
        let pl = [PointLightInput {
            position: [0.0, 4.0, 6.0],
            radius: 14.0,
            color: [1.0, 0.85, 0.6],
            intensity: 5.0,
        }];
        let inp = Phase3SceneInput {
            camera: cam,
            sun: DirectionalLightInput::default(),
            point_lights: &pl,
            spot_lights: &[],
            opaque_instances: &objs,
            bone_palettes_3x4: &[GpuBoneMat3x4::IDENTITY],
            terrain_clipmap_rings: &[],
            vnanite_trees: &trees,
            horizon_vista_cells: &[],
            voxel_distance_cfg: VoxelDistanceConfig::default(),
            vfx_particles: vfx.gpu_particles(),
            post_tonemap_lines: &[],
            hud_primitives: &hud,
            time_sec: 0.4,
            wind_dir_xz: [1.0, 0.0],
            wind_speed: 0.8,
            fog_color: [0.32, 0.42, 0.54],
            fog_density: 0.001,
            bloom_intensity: 0.2,
            exposure: 1.05,
        };
        let _ = eng.render_frame_phase3(&ctx, &inp, None);
        let tel = eng.render_frame_phase3(&ctx, &inp, None);
        ctx.device.poll(wgpu::Maintain::Wait);
        println!(
            "[Multi-Backend PASS] label='{}' adapter='{}' backend={:?} tier={:?} ms={:.2}",
            label, ctx.adapter_info.name, ctx.adapter_info.backend, tel.capability_tier, tel.encode_and_submit_ms
        );
        tested_adapters += 1;
    }
    assert!(tested_adapters >= 1);

    // 2. Visible Brick Cap Overflow Stress (`> 524,288` candidate bricks clamped safely without OOB!)
    //    & Hardware `BC7` Block-Compressed Mip Streaming!
    let ctx = SharedGpuContext::new_headless(None).expect("default gpu ctx");
    let mut eng =
        ClusteredPhase3Engine::new(&ctx, 320, 180, wgpu::TextureFormat::Rgba8UnormSrgb);
    let oak_dag =
        cook_botanical_tree_dag(BotanicalTreePreset::BroadleafOak, 16.0, 707).expect("oak dag");
    eng.upload_voxel_nanite_dag(&ctx, &pine_dag);
    eng.upload_voxel_nanite_dag(&ctx, &oak_dag);

    // Pack 40,000 fine-band multi-species trees directly inside camera view (`40,000 * ~24 = ~960,000` bricks > 262,144 / 524,288 cap!)
    let mut dense_pack = Vec::with_capacity(40_000);
    for i in 0..40_000u32 {
        let gx = ((i % 200) as f32 - 100.0) * 1.1;
        let gz = -((i / 200) as f32) * 1.1 - 32.0;
        dense_pack.push(ScatteredFoliageInstanceGpu {
            pos_scale: [gx, 0.0, gz, 1.0],
            rot_quat: [0.0, 0.0, 0.0, 1.0],
            meta_u32: [i & 1, 0, i, 0],
        });
    }
    eng.upload_persistent_vnanite_trees(&ctx, &dense_pack);
    let cap = eng.visible_bricks_capacity() as u32;
    let high_cam = CameraUniformData {
        position: Vec3::new(0.0, 85.0, 24.0),
        target: Vec3::new(0.0, 0.0, -140.0),
        up: Vec3::Y,
        mode: CameraMode::Perspective3D {
            fov_y_deg: 95.0,
            near: 0.5,
            far: 1500.0,
        },
    };
    let mut wide_fine_cfg = VoxelDistanceConfig::from_preset(VoxelScalabilityPreset::Ultra);
    wide_fine_cfg.transition_start_m = 4.0;
    wide_fine_cfg.near_mesh_end_m = 8.0;
    wide_fine_cfg.coarse_brick_start_m = 900.0;
    let overflow_in = Phase3SceneInput {
        camera: high_cam,
        sun: DirectionalLightInput::default(),
        point_lights: &[],
        spot_lights: &[],
        opaque_instances: &[],
        bone_palettes_3x4: &[GpuBoneMat3x4::IDENTITY],
        terrain_clipmap_rings: &[],
        vnanite_trees: &[],
        horizon_vista_cells: &[],
        voxel_distance_cfg: wide_fine_cfg,
        vfx_particles: &[],
        post_tonemap_lines: &[],
        hud_primitives: &[],
        time_sec: 0.0,
        wind_dir_xz: [1.0, 0.0],
        wind_speed: 0.0,
        fog_color: [0.3, 0.4, 0.5],
        fog_density: 0.0002,
        bloom_intensity: 0.1,
        exposure: 1.0,
    };
    let _ = eng.render_frame_phase3(&ctx, &overflow_in, None);
    ctx.device.poll(wgpu::Maintain::Wait);
    let (_b0, clamped_bricks) = eng.readback_vnanite_cull_counts(&ctx);
    assert_eq!(
        clamped_bricks, cap,
        "Overflowing visible_bricks must clamp cleanly at exact capacity ({cap}), got {clamped_bricks}"
    );

    // 3. Hardware `BC7` KTX2 / `.sagtex` Mip-Streaming Test
    if ctx
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        let bc7_tex = sag_assets::CookedTexture {
            asset_id: sag_assets::AssetId::from_bytes(b"test_bc7_albedo_stream"),
            format: sag_assets::TexPixelFormat::Bc7Srgb,
            width: 16,
            height: 16,
            pinned_tail_start_mip: 2,
            mips: vec![
                sag_assets::CookedMipLevel {
                    width: 16,
                    height: 16,
                    bytes: vec![0xAA; 16 * 16], // 4x4 blocks * 16B = 256B
                },
                sag_assets::CookedMipLevel {
                    width: 8,
                    height: 8,
                    bytes: vec![0xAA; 4 * 16], // 2x2 blocks * 16B = 64B
                },
                sag_assets::CookedMipLevel {
                    width: 4,
                    height: 4,
                    bytes: vec![0xAA; 16], // 1x1 block * 16B = 16B
                },
            ],
        };
        let tid = bc7_tex.asset_id;
        let mut catalog = BTreeMap::new();
        catalog.insert(tid, std::sync::Arc::new(bc7_tex));
        let mut streamer = sag_render::GpuTextureMipStreamer::new(64 * 1024);
        streamer.request_mip(tid, 0, 500.0);
        let bc7_bytes = streamer.pump_frame_uploads(&ctx.device, &ctx.queue, &catalog);
        assert!(bc7_bytes >= 256 + 64 + 16);
        assert_eq!(streamer.finest_resident_mip(tid), Some(0));
    }
}
