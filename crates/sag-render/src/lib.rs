//! `sag-render` — Clean Stylized PBR Forward+ Renderer (`wgpu 23`), Platform-Agnostic
//! [`RenderBackend`] RHI Trait, GPU Entity Picking, and Multi-Pass Agent Vision Renderer.

pub mod backend;
pub mod clustered_pbr;
pub mod phase3_shaders;
pub mod render_graph;
pub mod shaders;
pub mod shared_context;
pub mod types;
pub mod wgpu_renderer;

pub use backend::RenderBackend;
pub use clustered_pbr::{
    build_post_tonemap_gizmo_and_volume_lines, compute_infinite_reverse_z_proj,
    compute_stabilized_csm_cascades, extract_frustum_planes, ClusteredPhase3Engine,
    DrawIndexedIndirectPod, DrawIndirectPod, GpuMaterialRecord, GpuObjectRecord,
    HorizonVistaCellInput, Phase3FrameTelemetry, Phase3SceneInput, PostTonemapLineVertex,
    SpotLightInput, FROXEL_COUNT, MAT_TEXTURE_SLOTS, MAX_CLUSTERED_LIGHTS,
    OBJ_FLAG_NO_SHADOW_CAST, SHADOW_ATLAS_DIM, SHADOW_CASCADE_DIM,
};
pub use phase3_shaders::{
    build_clustered_pbr_bindless_wgsl, build_clustered_pbr_portable_wgsl, FROXEL_LIGHT_CULL_WGSL,
    GPU_CULL_HIZ_WGSL, GTAO_PHASE3_WGSL, HIZ_DOWNSAMPLE_WGSL, HIZ_SEED_FROM_DEPTH_WGSL,
    POST_TONEMAP_LINE_PHASE3_WGSL, SHADOW_CSM_PHASE3_WGSL, SKY_AND_POST_PHASE3_WGSL,
    TAA_RESOLVE_PHASE3_WGSL, TERRAIN_CLIPMAP_PHASE3_WGSL, VFX_PARTICLE_PHASE3_WGSL,
    VNANITE_BAND0_HERO_WGSL, VNANITE_BRICK_WGSL, VNANITE_CULL_WGSL,
};
pub use render_graph::{
    build_phase3_viewport_render_graph, CompiledRenderGraph, Phase3ViewportGraphHandles,
    RenderGraph, RgPassDecl, RgTextureDesc, RgTextureHandle, TransientTextureHeap,
};
pub use shaders::{
    DEPTH_VISION_WGSL, ID_PICK_WGSL, PBR_FORWARD_PLUS_WGSL, SHADOW_WGSL, SPRITE_2D_WGSL,
    WIREFRAME_WGSL,
};
pub use shared_context::{
    compute_pie_internal_resolution, select_pie_present_mode, with_cached_headless_renderer,
    GpuCapabilityTier, GpuTextureMipStreamer, ManagedSurface, SharedGpuContext, SurfaceId,
    MIP_STREAM_BUDGET_BYTES_PER_FRAME,
};
pub use types::{
    entity_id_to_rgb, rgb_to_hex, CameraMode, CameraUniformData, DirectionalLightInput,
    GizmoAxisId, GizmoDrawSpec, GizmoModeKind, MeshInstanceInput, PointLightInput, RenderError,
    RenderFrameInput, RenderStats, SemanticLegendEntry, SpriteInstance2D, ViewportRect,
    VisionCaptureRequest, VisionCaptureResult, VisionPassKind, VolumeOverlayBox,
    HIGHLIGHT_HUMAN_LOCKED, HIGHLIGHT_NONE, HIGHLIGHT_SELECTED, HIGHLIGHT_UNREVIEWED_ADDED,
    HIGHLIGHT_UNREVIEWED_MODIFIED, MAX_POINT_LIGHTS,
};
pub use wgpu_renderer::WgpuRenderer;

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, Vec3, Vec4};
    use sag_assets::{
        Aabb, AssetKind, AssetRegistry, AssetSlot, AssetSlotManifest, ColliderSpec, MeshBudget,
        OverridePolicy, PivotKind, ProxyRecipe, ProxyVertex, SemanticRole,
    };
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "sag_render_test_{}_{}_{}",
                label,
                std::process::id(),
                seq
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self { path: dir }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn project_point(vp: Mat4, p: Vec3) -> Vec3 {
        let clip = vp * Vec4::new(p.x, p.y, p.z, 1.0);
        clip.truncate() / clip.w
    }

    #[test]
    fn camera_perspective_3d_matrices_are_wgpu_ndc_valid() {
        let cam = CameraUniformData {
            position: Vec3::new(0.0, 2.0, 10.0),
            target: Vec3::new(0.0, 2.0, 0.0),
            up: Vec3::Y,
            mode: CameraMode::Perspective3D {
                fov_y_deg: 60.0,
                near: 0.5,
                far: 100.0,
            },
        };

        let vp = cam.view_proj(16.0 / 9.0);
        assert!(vp.is_finite());

        // Target center maps to NDC (0, 0) with depth strictly inside (0, 1)
        let ndc_target = project_point(vp, cam.target);
        assert!(ndc_target.x.abs() < 1e-5, "ndc x={}", ndc_target.x);
        assert!(ndc_target.y.abs() < 1e-5, "ndc y={}", ndc_target.y);
        assert!(
            ndc_target.z > 0.0 && ndc_target.z < 1.0,
            "ndc z={} not in (0, 1)",
            ndc_target.z
        );

        // Near plane point maps to z ~= 0.0; far plane point maps to z ~= 1.0
        let ndc_near = project_point(vp, Vec3::new(0.0, 2.0, 9.5));
        let ndc_far = project_point(vp, Vec3::new(0.0, 2.0, -90.0));
        assert!(ndc_near.z.abs() < 1e-4, "near z={}", ndc_near.z);
        assert!((ndc_far.z - 1.0).abs() < 1e-4, "far z={}", ndc_far.z);

        // Point to the right (+X) maps to positive NDC X; point above (+Y) maps to positive NDC Y
        let ndc_right = project_point(vp, Vec3::new(2.0, 2.0, 0.0));
        let ndc_up = project_point(vp, Vec3::new(0.0, 4.0, 0.0));
        assert!(ndc_right.x > 0.0);
        assert!(ndc_up.y > 0.0);
    }

    #[test]
    fn camera_orthographic_2d_and_degenerate_guards() {
        let cam = CameraUniformData {
            position: Vec3::new(0.0, 0.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            mode: CameraMode::Orthographic2D {
                half_height: 5.0,
                near: 0.1,
                far: 50.0,
            },
        };
        assert!(cam.is_orthographic());

        let vp = cam.view_proj(2.0); // half_width = 10.0, half_height = 5.0
        let top_right = project_point(vp, Vec3::new(10.0, 5.0, 0.0));
        assert!((top_right.x - 1.0).abs() < 1e-5);
        assert!((top_right.y - 1.0).abs() < 1e-5);
        assert!(top_right.z > 0.0 && top_right.z < 1.0);

        // Degenerate position == target and zero up vector still produces finite matrix
        let degen = CameraUniformData {
            position: Vec3::new(3.0, 3.0, 3.0),
            target: Vec3::new(3.0, 3.0, 3.0),
            up: Vec3::ZERO,
            mode: CameraMode::default(),
        };
        assert!(degen.view_proj(0.0).is_finite());
    }

    #[test]
    fn frame_input_deterministic_batching_and_layouts() {
        assert_eq!(std::mem::size_of::<ProxyVertex>(), 48);
        assert_eq!(std::mem::size_of::<SpriteInstance2D>(), 48);

        let frame = RenderFrameInput {
            instances: vec![
                MeshInstanceInput {
                    entity_id: 10,
                    slot_id: "slot://env/pillar".into(),
                    model: Mat4::IDENTITY,
                    highlight_mode: HIGHLIGHT_NONE,
                },
                MeshInstanceInput {
                    entity_id: 20,
                    slot_id: "slot://char/grunt".into(),
                    model: Mat4::from_translation(Vec3::X),
                    highlight_mode: HIGHLIGHT_SELECTED,
                },
                MeshInstanceInput {
                    entity_id: 30,
                    slot_id: "slot://env/pillar".into(),
                    model: Mat4::from_translation(Vec3::Z * 4.0),
                    highlight_mode: HIGHLIGHT_UNREVIEWED_ADDED,
                },
            ],
            sprites_2d: vec![
                SpriteInstance2D::new([0.0, 0.0, 1.0, 1.0], [1.0; 4], 5.0),
                SpriteInstance2D::new([1.0, 0.0, 1.0, 1.0], [1.0; 4], -2.0),
                SpriteInstance2D::new([2.0, 0.0, 1.0, 1.0], [1.0; 4], 0.5),
            ],
            ..Default::default()
        };

        let batches = frame.batch_instances_by_slot();
        let keys: Vec<&str> = batches.keys().copied().collect();
        // BTreeMap guarantees deterministic lexicographic ordering
        assert_eq!(keys, vec!["slot://char/grunt", "slot://env/pillar"]);
        assert_eq!(batches["slot://char/grunt"].len(), 1);
        assert_eq!(batches["slot://env/pillar"].len(), 2);
        assert_eq!(batches["slot://env/pillar"][0].entity_id, 10);
        assert_eq!(batches["slot://env/pillar"][1].entity_id, 30);

        let sorted_sprites = frame.sorted_sprites_2d();
        assert_eq!(sorted_sprites[0].z_layer, -2.0);
        assert_eq!(sorted_sprites[1].z_layer, 0.5);
        assert_eq!(sorted_sprites[2].z_layer, 5.0);
    }

    #[test]
    fn semantic_entity_rgb_is_deterministic_and_non_black() {
        for id in [0u64, 1, 42, 9999, u64::MAX] {
            let rgb_a = entity_id_to_rgb(id, 0);
            let rgb_b = entity_id_to_rgb(id, 0);
            assert_eq!(rgb_a, rgb_b);
            assert!(rgb_a[0] >= 36 && rgb_a[1] >= 36 && rgb_a[2] >= 36);
            let hex = rgb_to_hex(rgb_a);
            assert_eq!(hex.len(), 7);
            assert!(hex.starts_with('#'));
        }
        assert_ne!(entity_id_to_rgb(1, 0), entity_id_to_rgb(2, 0));
    }

    #[test]
    fn headless_wgpu_shaders_pick_hotswap_and_vision_passes() {
        let mut renderer = match WgpuRenderer::new_headless(256, 144) {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                // Gracefully skip GPU execution if host lacks both hardware and software adapters.
                return;
            }
            Err(err) => panic!("unexpected WgpuRenderer::new_headless error: {err}"),
        };

        assert!(renderer.is_headless());
        assert_eq!(renderer.width(), 256);
        assert_eq!(renderer.height(), 144);

        let tmp = TempDirGuard::new("headless_vision");

        let mut manifest = AssetSlotManifest::new();
        manifest.slots.insert(
            "slot://env/pillar".to_string(),
            AssetSlot {
                kind: AssetKind::Mesh3D,
                semantic_role: SemanticRole::Cover,
                bounds_local: Aabb::new([-1.0, 0.0, -1.0], [1.0, 2.0, 1.0]),
                pivot: PivotKind::BottomCenter,
                collider: ColliderSpec::Box {
                    half_extents: [1.0, 1.0, 1.0],
                },
                proxy_recipe: ProxyRecipe::ChamferedBox {
                    bevel: 0.08,
                    grid_scale_m: 1.0,
                },
                sockets: Vec::new(),
                budgets: MeshBudget::default(),
                override_policy: OverridePolicy::AllowHumanAndAi,
            },
        );
        manifest.slots.insert(
            "slot://env/floor".to_string(),
            AssetSlot {
                kind: AssetKind::Mesh3D,
                semantic_role: SemanticRole::Environment,
                bounds_local: Aabb::new([-8.0, 0.0, -8.0], [8.0, 0.0, 8.0]),
                pivot: PivotKind::BottomCenter,
                collider: ColliderSpec::None,
                proxy_recipe: ProxyRecipe::Plane,
                sockets: Vec::new(),
                budgets: MeshBudget::default(),
                override_policy: OverridePolicy::AllowHumanAndAi,
            },
        );

        let mut registry = AssetRegistry::from_manifest(&tmp.path, manifest);
        let original_pillar_hash = registry
            .get_mesh("slot://env/pillar")
            .expect("pillar proxy mesh")
            .content_hash();

        let frame = RenderFrameInput {
            camera: CameraUniformData {
                position: Vec3::new(0.0, 1.2, 5.0),
                target: Vec3::new(0.0, 1.0, 0.0),
                up: Vec3::Y,
                mode: CameraMode::Perspective3D {
                    fov_y_deg: 55.0,
                    near: 0.1,
                    far: 100.0,
                },
            },
            sun: DirectionalLightInput::default(),
            point_lights: vec![PointLightInput {
                position: [2.5, 2.5, 2.0],
                radius: 8.0,
                color: [1.0, 0.75, 0.45],
                intensity: 6.0,
            }],
            instances: vec![
                MeshInstanceInput {
                    entity_id: 101,
                    slot_id: "slot://env/pillar".to_string(),
                    model: Mat4::IDENTITY,
                    highlight_mode: HIGHLIGHT_SELECTED,
                },
                MeshInstanceInput {
                    entity_id: 202,
                    slot_id: "slot://env/floor".to_string(),
                    model: Mat4::IDENTITY,
                    highlight_mode: HIGHLIGHT_NONE,
                },
            ],
            sprites_2d: vec![SpriteInstance2D::new(
                [0.0, 2.6, 0.4, 0.4],
                [0.2, 0.9, 1.0, 0.85],
                0.0,
            )],
            volumes: vec![VolumeOverlayBox {
                volume_id: "vol_arena".to_string(),
                center: Vec3::new(0.0, 1.5, 0.0),
                half_extents: Vec3::new(3.0, 1.5, 3.0),
                color: [0.16, 0.85, 0.52, 0.6],
                selected: true,
            }],
            show_wireframes: false,
            fog_color: [0.12, 0.16, 0.22],
            fog_density: 0.01,
        };

        renderer
            .render_frame(&frame, &registry)
            .expect("render headless frame");

        let stats = renderer.stats();
        assert!(stats.draw_calls >= 4);
        assert_eq!(stats.instance_count, 2);
        assert!(stats.triangle_count > 0);
        assert_eq!(stats.gpu_mesh_count, 2);
        assert!(renderer.has_cached_mesh("slot://env/pillar", original_pillar_hash));

        // Center pixel should hit the pillar (entity_id = 101)
        let center_pick = renderer.pick_entity_at(128, 72);
        assert_eq!(center_pick, Some(101));
        // Top-left sky corner should hit background (None)
        assert_eq!(renderer.pick_entity_at(2, 2), None);
        // Out-of-bounds returns None safely
        assert_eq!(renderer.pick_entity_at(9999, 9999), None);

        // Hot-swap pillar slot recipe -> content_hash changes -> automatic GPU cache re-upload
        registry.insert_slot(
            "slot://env/pillar",
            AssetSlot {
                kind: AssetKind::Mesh3D,
                semantic_role: SemanticRole::Hazard,
                bounds_local: Aabb::new([-1.0, 0.0, -1.0], [1.0, 2.0, 1.0]),
                pivot: PivotKind::BottomCenter,
                collider: ColliderSpec::Cylinder {
                    radius: 1.0,
                    half_height: 1.0,
                },
                proxy_recipe: ProxyRecipe::Cylinder { segments: 12 },
                sockets: Vec::new(),
                budgets: MeshBudget::default(),
                override_policy: OverridePolicy::AllowHumanAndAi,
            },
        );
        let new_pillar_hash = registry
            .get_mesh("slot://env/pillar")
            .expect("updated pillar mesh")
            .content_hash();
        assert_ne!(original_pillar_hash, new_pillar_hash);

        renderer
            .render_frame(&frame, &registry)
            .expect("render frame after mesh hot-swap");
        assert!(renderer.has_cached_mesh("slot://env/pillar", new_pillar_hash));
        assert!(!renderer.has_cached_mesh("slot://env/pillar", original_pillar_hash));
        assert_eq!(renderer.stats().gpu_mesh_count, 2);

        // Multi-pass Agent Vision capture
        let out_dir = tmp.path.join("vision_out");
        let req = VisionCaptureRequest {
            width: 160,
            height: 90,
            passes: vec![
                VisionPassKind::Rgb,
                VisionPassKind::Depth,
                VisionPassKind::SemanticId,
                VisionPassKind::NavmeshWireframe,
            ],
        };
        let capture = renderer
            .capture_vision_passes(&req, &frame, &registry, &out_dir)
            .expect("capture vision passes");

        for key in ["rgb", "depth", "semantic_id", "navmesh_wireframe", "semantic_legend"] {
            let p = capture
                .files
                .get(key)
                .unwrap_or_else(|| panic!("missing capture output key '{key}'"));
            let meta = std::fs::metadata(p).expect("output file exists");
            assert!(meta.len() > 0, "output file '{key}' should be non-empty");
        }
        assert!(
            capture.semantic_legend.values().any(|&id| id == 101),
            "semantic legend should contain entity 101: {:?}",
            capture.semantic_legend
        );

        // v2.0 Studio viewport scissor, rotated volume, 3D gizmo pass, and dirty-only ObjectEditorPreview!
        renderer.set_viewport_rect(Some(ViewportRect {
            x: 16,
            y: 12,
            width: 200,
            height: 110,
        }));
        let mut yaws = std::collections::BTreeMap::new();
        yaws.insert("vol_arena".to_string(), 35.0);
        renderer.set_volume_yaws(yaws);
        renderer.set_gizmo_overlay(Some(GizmoDrawSpec {
            origin: Vec3::new(0.0, 1.0, 0.0),
            rotation: glam::Quat::IDENTITY,
            world_scale: 1.0,
            mode: GizmoModeKind::Move,
            active_axis: GizmoAxisId::X,
        }));
        renderer
            .render_frame(&frame, &registry)
            .expect("render frame with scissor + gizmo + rotated volume");

        // Dirty-only ObjectEditorPreview: first call renders (`true`), second identical call skips (`false` -> 0.0ms)!
        let (_, rendered_first) = renderer
            .render_object_preview_if_dirty("slot://env/pillar", 0.5, 0.35, 4.0, 256, false, &registry)
            .expect("object preview first");
        assert!(rendered_first, "first preview call must render");
        let (_, rendered_second) = renderer
            .render_object_preview_if_dirty("slot://env/pillar", 0.5, 0.35, 4.0, 256, false, &registry)
            .expect("object preview second");
        assert!(!rendered_second, "clean preview call must skip GPU pass (0.0ms)");
        let (_, rendered_orbited) = renderer
            .render_object_preview_if_dirty("slot://env/pillar", 0.85, 0.35, 4.0, 256, false, &registry)
            .expect("object preview orbited");
        assert!(rendered_orbited, "orbit yaw change must mark preview dirty");
    }

    #[test]
    fn render_graph_dead_pass_culling_aliasing_and_pie_present_modes() {
        // 1. Multi-PIE PresentMode selection: focused -> Fifo, unfocused -> Mailbox / AutoNoVsync
        let modes = [
            wgpu::PresentMode::Fifo,
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::Immediate,
        ];
        assert_eq!(select_pie_present_mode(&modes, true), wgpu::PresentMode::Fifo);
        assert_eq!(select_pie_present_mode(&modes, false), wgpu::PresentMode::Mailbox);

        // 2. RenderGraph dead-pass culling & transient physical texture aliasing
        let (rg_no_pick, handles) = build_phase3_viewport_render_graph(
            1920,
            1080,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            false,
        );
        let comp_no_pick = rg_no_pick.compile();
        assert!(
            comp_no_pick
                .culled_pass_names
                .contains(&"8_on_demand_cropped_8x8_r32uint_pick"),
            "IdPick pass MUST be dead-culled when pick_requested == false"
        );
        assert!(
            comp_no_pick.aliased_physical_bytes < comp_no_pick.unaliased_transient_bytes,
            "TransientTextureHeap must alias non-overlapping passes ({} < {})",
            comp_no_pick.aliased_physical_bytes,
            comp_no_pick.unaliased_transient_bytes
        );
        let slot_gtao = comp_no_pick.transient_physical_slot[handles.gtao_ao.0 as usize];
        let slot_down = comp_no_pick.transient_physical_slot[handles.bloom_down_a.0 as usize];
        let slot_up = comp_no_pick.transient_physical_slot[handles.bloom_up_half.0 as usize];
        assert!(slot_gtao.is_some());
        assert_eq!(slot_gtao, slot_down);
        assert_eq!(slot_gtao, slot_up);

        let (rg_pick, _) = build_phase3_viewport_render_graph(
            1920,
            1080,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            true,
        );
        let comp_pick = rg_pick.compile();
        assert!(comp_pick.culled_pass_names.is_empty());
    }

    #[test]
    fn phase3_clustered_pbr_vnanite_sggx_1024_lights_and_mip_streamer_gpu() {
        let tmp = TempDirGuard::new("phase3_gpu");
        let ctx = match SharedGpuContext::new_headless(Some(&tmp.path)) {
            Ok(c) => c,
            Err(RenderError::NoAdapter) => return,
            Err(e) => panic!("SharedGpuContext::new_headless failed: {e}"),
        };

        let mut engine =
            ClusteredPhase3Engine::new(&ctx, 320, 180, wgpu::TextureFormat::Rgba8UnormSrgb);

        // Cook & upload multi-species botanical Voxel-Nanite DAGs (`AlpineSpruce` + `BroadleafOak`) + chamfered pillar cooked mesh
        let spruce_dag = sag_assets::cook_botanical_tree_dag(
            sag_assets::BotanicalTreePreset::AlpineSpruce,
            20.0,
            2026,
        )
        .expect("cook spruce DAG");
        let oak_dag = sag_assets::cook_botanical_tree_dag(
            sag_assets::BotanicalTreePreset::BroadleafOak,
            16.0,
            2027,
        )
        .expect("cook oak DAG");
        engine.upload_voxel_nanite_dag(&ctx, &spruce_dag);
        engine.upload_voxel_nanite_dag(&ctx, &oak_dag);

        let pillar_mesh = sag_assets::generate_proxy_mesh(&AssetSlot {
            kind: AssetKind::Mesh3D,
            semantic_role: SemanticRole::Cover,
            bounds_local: Aabb::new([-1.0, 0.0, -1.0], [1.0, 3.0, 1.0]),
            pivot: PivotKind::BottomCenter,
            collider: ColliderSpec::Box {
                half_extents: [1.0, 1.5, 1.0],
            },
            proxy_recipe: ProxyRecipe::ChamferedBox {
                bevel: 0.08,
                grid_scale_m: 1.0,
            },
            sockets: Vec::new(),
            budgets: MeshBudget::default(),
            override_policy: OverridePolicy::AllowHumanAndAi,
        });
        let cooked_pillar = sag_assets::cook_mesh_data(&pillar_mesh).expect("cook pillar");
        let pillar_batch = engine
            .register_cooked_mesh(&ctx, &cooked_pillar, [0.78, 0.74, 0.68, 1.0], 0.1, 0.55)
            .expect("register mega mesh");
        let checker_rgba = vec![235u8; 16 * 16 * 4];
        let tex_slot = engine
            .register_rgba8_material_texture(&ctx, 16, 16, &checker_rgba, true)
            .expect("register custom PBR texture");
        engine.set_mesh_material_textures(&ctx, pillar_batch, tex_slot, 1, 2, 2.0);

        // Scatter Voxel-Nanite forest trees on a procedural alpine TerrainWorld + upload GPU clipmaps!
        let mut terrain = sag_terrain::TerrainWorld::new(77);
        terrain.insert_tile(sag_terrain::TerrainCellTile::new_procedural_alpine([0, 0], 77, 12.0));
        engine.upload_terrain_world(&ctx, &terrain);
        let clipmap_rings = sag_terrain::build_clipmap_rings([0.0, 48.0], 4, 2.0, 32);
        let trees = terrain.scatter_foliage_for_cell([0, 0]).to_vec();
        assert!(!trees.is_empty());

        // Build 1,024 dynamic point lights + spot lights
        let mut point_lights = Vec::with_capacity(1024);
        for i in 0..1024u32 {
            let fx = ((i % 32) as f32 - 16.0) * 6.0;
            let fz = ((i / 32) as f32 - 16.0) * 6.0;
            point_lights.push(PointLightInput {
                position: [fx, 3.5, fz],
                radius: 14.0,
                color: [1.0, 0.82, 0.55],
                intensity: 3.5,
            });
        }

        // Step VFX spores + build post-tonemap sRGB HUD primitives
        let mut vfx = sag_vfx::VfxSystem::with_capacity(512, 99);
        vfx.spawn_burst(
            &sag_vfx::VfxEmitterSpec::from_preset(sag_vfx::VfxPreset::WeaponMuzzleFlash),
            Vec3::new(0.0, 2.0, -4.0),
            Vec3::NEG_Z,
        );
        vfx.step(1.0 / 60.0, Vec3::new(1.0, 0.0, 0.0));

        let hud_manifest = sag_ui::HudLayoutManifest::preset_combat_and_exploration_hud();
        let hud_state = sag_ui::HudTelemetryState::default();
        let cam = CameraUniformData {
            position: Vec3::new(0.0, 14.0, 48.0),
            target: Vec3::new(0.0, 8.0, 0.0),
            up: Vec3::Y,
            mode: CameraMode::Perspective3D {
                fov_y_deg: 60.0,
                near: 0.2,
                far: 1800.0,
            },
        };
        let hud_prims = sag_ui::build_hud_primitives(
            &hud_manifest,
            &hud_state,
            320.0,
            180.0,
            1.0,
            cam.view_proj(16.0 / 9.0),
        );

        let instances = vec![
            (pillar_batch, Mat4::from_translation(Vec3::new(-3.0, 0.0, 12.0)), 0u32),
            // Skinned instance referencing bone_palette slot 1 (`(1 << 16) | 0`)
            (pillar_batch, Mat4::from_translation(Vec3::new(3.0, 0.0, 12.0)), 1u32 << 16),
            // Behind-camera instance (must be frustum-culled by GPU cs_cull_objects!)
            (pillar_batch, Mat4::from_translation(Vec3::new(0.0, 0.0, 220.0)), 0u32),
        ];

        let mut vol_yaws = std::collections::BTreeMap::new();
        vol_yaws.insert("vol/kovir_outpost".to_string(), 32.5f32);
        let post_lines = build_post_tonemap_gizmo_and_volume_lines(
            cam.position,
            &[VolumeOverlayBox {
                volume_id: "vol/kovir_outpost".into(),
                center: Vec3::new(0.0, 3.0, 0.0),
                half_extents: Vec3::new(8.0, 3.0, 8.0),
                color: [0.22, 0.85, 0.65, 0.9],
                selected: true,
            }],
            &vol_yaws,
            Some(&GizmoDrawSpec {
                origin: Vec3::new(0.0, 2.0, 12.0),
                rotation: glam::Quat::IDENTITY,
                world_scale: 1.5,
                mode: GizmoModeKind::Move,
                active_axis: GizmoAxisId::X,
            }),
        );

        let scene_in = Phase3SceneInput {
            camera: cam,
            sun: DirectionalLightInput::default(),
            point_lights: &point_lights,
            spot_lights: &[SpotLightInput {
                position: [0.0, 8.0, 16.0],
                radius: 28.0,
                direction: [0.0, -0.6, -0.8],
                color: [0.9, 0.95, 1.0],
                intensity: 12.0,
                inner_cone_deg: 18.0,
                outer_cone_deg: 32.0,
            }],
            opaque_instances: &instances,
            bone_palettes_3x4: &[
                sag_anim::GpuBoneMat3x4::IDENTITY,
                sag_anim::GpuBoneMat3x4::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.4, 0.0))),
            ],
            terrain_clipmap_rings: &clipmap_rings,
            vnanite_trees: &trees,
            horizon_vista_cells: &[HorizonVistaCellInput {
                cell_xz: [0, -3],
                base_elevation_m: 18.0,
                canopy_density: 1.0,
            }],
            voxel_distance_cfg: sag_assets::VoxelDistanceConfig::default(),
            vfx_particles: vfx.gpu_particles(),
            post_tonemap_lines: &post_lines,
            hud_primitives: &hud_prims,
            time_sec: 1.25,
            wind_dir_xz: [0.85, 0.52],
            wind_speed: 1.2,
            fog_color: [0.34, 0.44, 0.56],
            fog_density: 0.0025,
            bloom_intensity: 0.22,
            exposure: 1.05,
        };

        // Frame 1 seeds Hi-Z; Frame 2 exercises full 2-phase Hi-Z occlusion culling!
        let _tel1 = engine.render_frame_phase3(&ctx, &scene_in, None);
        let tel2 = engine.render_frame_phase3(&ctx, &scene_in, None);
        assert_eq!(tel2.submitted_dynamic_lights, 1025);
        assert_eq!(tel2.culled_dead_passes, 1);
        assert!(tel2.aliased_transient_bytes < tel2.unaliased_transient_bytes);

        // Read back output sRGB texture to prove real GPU shading produced non-black lit sky, trees & HUD!
        let bpr = (320u32 * 4).div_ceil(256) * 256;
        let read_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_test_readback"),
            size: (bpr * 180) as u64,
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
                    rows_per_image: Some(180),
                },
            },
            wgpu::Extent3d {
                width: 320,
                height: 180,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue.submit(std::iter::once(enc.finish()));
        let slice = read_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.device.poll(wgpu::Maintain::Wait);
        let data = slice.get_mapped_range();
        let non_black_pixels = data
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
            .count();
        drop(data);
        read_buf.unmap();
        assert!(
            non_black_pixels > 10_000,
            "expected lit Phase 3 GPU image, got only {non_black_pixels} non-black pixels"
        );

        // Verify 8 MB/frame KTX2/.sagtex priority mip-streamer budget enforcement!
        let mut streamer = GpuTextureMipStreamer::new(256 * 1024); // 256 KiB test cap
        let mut tex_catalog = std::collections::BTreeMap::new();
        let rgba_512 = vec![200u8; 512 * 512 * 4]; // 1 MiB mip 0!
        let cooked_tex = sag_assets::cook_rgba8_to_mips(512, 512, rgba_512, true).expect("cook tex");
        let tid = cooked_tex.asset_id;
        tex_catalog.insert(tid, std::sync::Arc::new(cooked_tex));
        streamer.request_mip(tid, 0, 100.0);
        let uploaded_f1 = streamer.pump_frame_uploads(&ctx.device, &ctx.queue, &tex_catalog);
        // Frame 1 uploads pinned tail + 128x128 (mip 2) within 256 KiB cap; Frame 2 uploads 256x256 (mip 1); Frame 3 uploads 512x512 (mip 0)!
        assert!(uploaded_f1 <= 256 * 1024 + 64 * 1024);
        assert_eq!(streamer.finest_resident_mip(tid), Some(2));
        let uploaded_f2 = streamer.pump_frame_uploads(&ctx.device, &ctx.queue, &tex_catalog);
        assert_eq!(uploaded_f2, 256 * 1024);
        assert_eq!(streamer.finest_resident_mip(tid), Some(1));
        let _uploaded_f3 = streamer.pump_frame_uploads(&ctx.device, &ctx.queue, &tex_catalog);
        assert_eq!(streamer.finest_resident_mip(tid), Some(0));

        // Verify cached headless capture renderer reuses GPU state across invocations!
        with_cached_headless_renderer(160, 90, |r| {
            assert_eq!(r.width(), 160);
            Ok(())
        })
        .expect("cached headless call 1");
        with_cached_headless_renderer(200, 100, |r| {
            assert_eq!(r.width(), 200);
            Ok(())
        })
        .expect("cached headless call 2");
    }
}
