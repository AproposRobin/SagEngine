//! `sag-render` — Clean Stylized PBR Forward+ Renderer (`wgpu 23`), Platform-Agnostic
//! [`RenderBackend`] RHI Trait, GPU Entity Picking, and Multi-Pass Agent Vision Renderer.

pub mod backend;
pub mod shaders;
pub mod types;
pub mod wgpu_renderer;

pub use backend::RenderBackend;
pub use shaders::{
    DEPTH_VISION_WGSL, ID_PICK_WGSL, PBR_FORWARD_PLUS_WGSL, SHADOW_WGSL, SPRITE_2D_WGSL,
    WIREFRAME_WGSL,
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
}
