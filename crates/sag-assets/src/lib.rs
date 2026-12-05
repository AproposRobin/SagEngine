//! `sag-assets` — Typed Asset Slot Contracts, Parametric Semantic Proxies,
//! Human Art Override Contract Validation, and Live Hot-Swap Registry.

pub mod cas;
pub mod cooker;
pub mod error;
pub mod foliage_dag;
pub mod mesh;
pub mod object_bundle;
pub mod proxy_gen;
pub mod registry;
pub mod slots;
pub mod validator;

pub use cas::{AssetHandle, AssetId, CasKind, CasStats, CasStore, SagPakArchive, SagPakTocEntry};
pub use cooker::{
    cook_audio_file, cook_ktx2_bytes, cook_mesh_data, cook_rgba8_to_mips, cook_texture_file,
    decode_oct_snorm16x2, encode_oct_snorm16x2, import_glb_bundle, BackgroundAssetCooker,
    CookedAssetReady, CookedAudio, CookedMesh, CookedMipLevel, CookedTexture, ImportedGltfBundle,
    LodSlice, PositionUvVertex, ShadingAttrVertex, TexPixelFormat,
};
pub use error::AssetError;
pub use foliage_dag::{
    cook_botanical_tree_dag, cook_mesh_to_voxel_nanite_dag, synthesize_horizon_vista_cell_bricks,
    trace_brick_u64_dda, BotanicalTreePreset, BrickDdaHit, CrownSubAssembly, SelectedFoliageBand,
    SggxMicroflake6B, SparseVoxelBrick4x4x4, VoxelDistanceConfig, VoxelNaniteClusterDag,
    VoxelScalabilityPreset,
};
pub use mesh::{MeshData, ProxyVertex};
pub use object_bundle::{
    is_valid_archetype_slug, load_object_bundles_from_dir, AlphaMode, AudioFallbackSynth,
    AudioSlot, AutoFitMode, MaterialSlot, MeshSlot, ObjectBundleManifest, ObjectSocketDef,
    OwnedAssetSlots, PbrFactors, SocketTransform, VfxSlot,
};
pub use proxy_gen::generate_proxy_mesh;
pub use registry::{slot_id_to_rel_path, AssetOverrideWatcher, AssetRegistry};
pub use slots::{
    Aabb, AssetKind, AssetSlot, AssetSlotManifest, AssetSource, ColliderSpec, MeshBudget,
    OverridePolicy, PivotKind, ProxyRecipe, SemanticRole, SlotId, SocketDef,
};
pub use validator::{
    auto_fit_mesh_to_slot, auto_fit_mesh_uniform, auto_fit_mesh_with_mode, load_glb_override,
    validate_override, validate_override_for_slot, validate_textures_for_slot, IssueSeverity,
    ValidationIssue, ValidationReport,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "sag_assets_test_{}_{}_{}",
                label,
                std::process::id(),
                seq
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp test dir");
            Self { path: dir }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_slot(recipe: ProxyRecipe, role: SemanticRole, bounds: Aabb) -> AssetSlot {
        AssetSlot {
            kind: AssetKind::Mesh3D,
            semantic_role: role,
            bounds_local: bounds,
            pivot: PivotKind::BottomCenter,
            collider: ColliderSpec::Box {
                half_extents: bounds.half_extents(),
            },
            proxy_recipe: recipe,
            sockets: vec![SocketDef {
                name: "top_torch".to_string(),
                local_pos: [0.0, bounds.max[1], 0.0],
                local_rot_deg: [0.0, 0.0, 0.0],
            }],
            budgets: MeshBudget::default(),
            override_policy: OverridePolicy::AllowHumanAndAi,
        }
    }

    fn assert_aabb_close(actual: Aabb, expected: Aabb, eps: f32) {
        for i in 0..3 {
            assert!(
                (actual.min[i] - expected.min[i]).abs() <= eps,
                "min[{i}] mismatch: actual={}, expected={}",
                actual.min[i],
                expected.min[i]
            );
            assert!(
                (actual.max[i] - expected.max[i]).abs() <= eps,
                "max[{i}] mismatch: actual={}, expected={}",
                actual.max[i],
                expected.max[i]
            );
        }
    }

    fn assert_valid_outward_mesh(mesh: &MeshData, expected_color: [f32; 4]) {
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);

        for v in &mesh.vertices {
            let n = Vec3::from(v.normal);
            assert!(
                (n.length() - 1.0).abs() < 1e-3,
                "vertex normal not unit length: {:?}",
                v.normal
            );
            assert_eq!(v.color, expected_color);
        }

        for tri in mesh.indices.as_chunks::<3>().0 {
            let v0 = &mesh.vertices[tri[0] as usize];
            let v1 = &mesh.vertices[tri[1] as usize];
            let v2 = &mesh.vertices[tri[2] as usize];
            let p0 = Vec3::from(v0.position);
            let p1 = Vec3::from(v1.position);
            let p2 = Vec3::from(v2.position);
            let face_n = (p1 - p0).cross(p2 - p0);
            assert!(
                face_n.length_squared() > 1e-10,
                "degenerate triangle found"
            );
            let avg_n = Vec3::from(v0.normal) + Vec3::from(v1.normal) + Vec3::from(v2.normal);
            assert!(
                face_n.dot(avg_n) > 0.0,
                "triangle winding opposes vertex normals: face_n={face_n:?}, avg_n={avg_n:?}"
            );
        }
    }

    fn write_box_glb(path: &Path, bounds: Aabb, socket_pos: Option<(&str, [f32; 3])>) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let [x0, y0, z0] = bounds.min;
        let [x1, y1, z1] = bounds.max;
        let positions: [[f32; 3]; 8] = [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        #[rustfmt::skip]
        let indices: [u32; 36] = [
            0, 2, 1, 0, 3, 2, // -Z
            4, 5, 6, 4, 6, 7, // +Z
            0, 4, 7, 0, 7, 3, // -X
            1, 2, 6, 1, 6, 5, // +X
            3, 7, 6, 3, 6, 2, // +Y
            0, 1, 5, 0, 5, 4, // -Y
        ];

        let mut bin = Vec::new();
        for p in &positions {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let pos_byte_len = bin.len();
        for idx in &indices {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        let idx_byte_len = bin.len() - pos_byte_len;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let mut nodes = vec![serde_json::json!({ "name": "body", "mesh": 0 })];
        let mut scene_nodes = vec![0usize];
        if let Some((sock_name, sock_p)) = socket_pos {
            nodes.push(serde_json::json!({
                "name": sock_name,
                "translation": sock_p,
            }));
            scene_nodes.push(1);
        }

        let json_val = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": scene_nodes }],
            "nodes": nodes,
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0 },
                    "indices": 1
                }]
            }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": pos_byte_len },
                { "buffer": 0, "byteOffset": pos_byte_len, "byteLength": idx_byte_len }
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 8,
                    "type": "VEC3",
                    "min": bounds.min,
                    "max": bounds.max
                },
                {
                    "bufferView": 1,
                    "componentType": 5125,
                    "count": 36,
                    "type": "SCALAR"
                }
            ]
        });

        let mut json_bytes = serde_json::to_vec(&json_val).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());

        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);

        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        std::fs::write(path, glb).unwrap();
    }

    #[test]
    fn semantic_role_colors_are_distinct() {
        let roles = [
            SemanticRole::Cover,
            SemanticRole::Hazard,
            SemanticRole::Interactive,
            SemanticRole::Spawn,
            SemanticRole::Character,
            SemanticRole::Environment,
        ];
        for (i, a) in roles.iter().enumerate() {
            assert_eq!(a.proxy_rgba()[3], 1.0);
            for b in roles.iter().skip(i + 1) {
                assert_ne!(a.proxy_rgba(), b.proxy_rgba());
            }
        }
    }

    #[test]
    fn proxy_generation_all_recipes_bounds_and_normals() {
        let bounds = Aabb::new([-0.6, 0.0, -0.6], [0.6, 4.2, 0.6]);
        let recipes = [
            (
                ProxyRecipe::ChamferedBox {
                    bevel: 0.08,
                    grid_scale_m: 1.0,
                },
                SemanticRole::Cover,
            ),
            (ProxyRecipe::Cylinder { segments: 12 }, SemanticRole::Hazard),
            (
                ProxyRecipe::Capsule { segments: 16 },
                SemanticRole::Character,
            ),
            (
                ProxyRecipe::StairRamp { steps: 6 },
                SemanticRole::Environment,
            ),
            (
                ProxyRecipe::Archway { thickness: 0.25 },
                SemanticRole::Interactive,
            ),
            (ProxyRecipe::Plane, SemanticRole::Spawn),
        ];

        for (recipe, role) in recipes {
            let slot = make_slot(recipe, role, bounds);
            let mesh_a = generate_proxy_mesh(&slot);
            let mesh_b = generate_proxy_mesh(&slot);

            // Determinism check
            assert_eq!(mesh_a.content_hash(), mesh_b.content_hash());
            assert_eq!(mesh_a.source, AssetSource::ProceduralProxy);
            assert_eq!(mesh_a.sockets.get("top_torch"), Some(&[0.0, 4.2, 0.0]));

            // Geometry validity + bounds precision
            assert_valid_outward_mesh(&mesh_a, role.proxy_rgba());
            assert_aabb_close(mesh_a.bounds, bounds, 1e-4);

            // Procedural proxy always passes contract validator
            let report = validate_override(&slot, &mesh_a);
            assert!(report.valid, "proxy failed validation: {:?}", report.issues);
            assert!(report.bounds_deviation_pct < 0.05);
        }

        // Also test flat horizontal Plane bounds
        let flat_bounds = Aabb::new([-5.0, 0.0, -5.0], [5.0, 0.0, 5.0]);
        let flat_slot = make_slot(ProxyRecipe::Plane, SemanticRole::Environment, flat_bounds);
        let flat_mesh = generate_proxy_mesh(&flat_slot);
        assert_eq!(flat_mesh.triangle_count(), 2);
        assert_aabb_close(flat_mesh.bounds, flat_bounds, 1e-5);
    }

    #[test]
    fn validator_flags_bounds_sockets_budget_and_autofit_fixes() {
        let slot = make_slot(
            ProxyRecipe::ChamferedBox {
                bevel: 0.08,
                grid_scale_m: 1.0,
            },
            SemanticRole::Cover,
            Aabb::new([-0.6, 0.0, -0.6], [0.6, 4.2, 0.6]),
        );

        // Create a badly scaled & off-pivot box missing required socket and exceeding triangle budget
        let bad_slot = make_slot(
            ProxyRecipe::ChamferedBox {
                bevel: 0.0,
                grid_scale_m: 1.0,
            },
            SemanticRole::Cover,
            Aabb::new([-1.5, -2.0, -1.5], [1.5, 2.0, 1.5]),
        );
        let mut bad_mesh = generate_proxy_mesh(&bad_slot);
        bad_mesh.sockets.clear();
        // Force a triangle budget overrun check with a tight slot budget
        let mut tight_slot = slot.clone();
        tight_slot.budgets.max_triangles_pc = 10;

        let report = validate_override(&tight_slot, &bad_mesh);
        assert!(!report.valid);
        assert!(report.bounds_deviation_pct > 15.0);
        assert_eq!(report.missing_sockets, vec!["top_torch".to_string()]);
        assert!(report
            .issues
            .iter()
            .any(|i| i.code == "BOUNDS_DEVIATION" && i.severity == IssueSeverity::Warning));
        assert!(report
            .issues
            .iter()
            .any(|i| i.code == "MISSING_SOCKETS" && i.severity == IssueSeverity::Warning));
        assert!(report
            .issues
            .iter()
            .any(|i| i.code == "TRIANGLE_BUDGET_EXCEEDED" && i.severity == IssueSeverity::Warning));

        // Now auto-fit the oversized off-pivot mesh against the standard slot
        bad_mesh
            .sockets
            .insert("top_torch".to_string(), [0.0, 2.0, 0.0]);
        auto_fit_mesh_to_slot(&slot, &mut bad_mesh);
        assert_aabb_close(bad_mesh.bounds, slot.bounds_local, 1e-4);

        let fixed_report = validate_override(&slot, &bad_mesh);
        assert!(
            fixed_report.valid,
            "expected valid after auto_fit: {:?}",
            fixed_report.issues
        );
        assert!(fixed_report.bounds_deviation_pct < 0.05);
        assert!(fixed_report.missing_sockets.is_empty());
    }

    #[test]
    fn ron_manifest_round_trip_and_tdd_schema() {
        let tdd_ron = r#"
AssetSlotManifest(
  schema_version: 1,
  slots: {
    "slot://env/courtyard_pillar": AssetSlot(
      kind: Mesh3D,
      semantic_role: Cover,
      bounds_local: Aabb(min: (-0.6, 0.0, -0.6), max: (0.6, 4.2, 0.6)),
      pivot: BottomCenter,
      collider: Box(half_extents: (0.6, 2.1, 0.6)),
      proxy_recipe: ChamferedBox(bevel: 0.08, grid_scale_m: 1.0),
      sockets: [
        SocketDef(name: "top_torch", local_pos: (0.0, 4.2, 0.0), local_rot_deg: (0.0, 0.0, 0.0)),
      ],
      budgets: MeshBudget(max_triangles_pc: 4000, max_triangles_mobile: 1200, max_tex_dim: 1024),
      override_policy: AllowHumanAndAi,
    ),
  },
)
"#;
        let parsed = AssetSlotManifest::from_ron_str(tdd_ron).expect("parse TDD-005 RON");
        assert_eq!(parsed.schema_version, 1);
        assert!(parsed.slots.contains_key("slot://env/courtyard_pillar"));

        let tmp = TempDirGuard::new("ron_roundtrip");
        let ron_path = tmp.path.join("assets").join("slots.ron");
        parsed.save_to_file(&ron_path).expect("save RON");
        let reloaded = AssetSlotManifest::load_from_file(&ron_path).expect("load RON");
        assert_eq!(parsed, reloaded);

        // Deterministic output
        assert_eq!(
            parsed.to_ron_string().unwrap(),
            reloaded.to_ron_string().unwrap()
        );
    }

    #[test]
    fn registry_priority_and_corrupt_override_fallback() {
        let tmp = TempDirGuard::new("registry_priority");
        let slot_id = "slot://env/courtyard_pillar";
        let bounds = Aabb::new([-0.6, 0.0, -0.6], [0.6, 4.2, 0.6]);

        let mut manifest = AssetSlotManifest::new();
        manifest.slots.insert(
            slot_id.to_string(),
            make_slot(
                ProxyRecipe::ChamferedBox {
                    bevel: 0.08,
                    grid_scale_m: 1.0,
                },
                SemanticRole::Cover,
                bounds,
            ),
        );
        manifest
            .save_to_file(&tmp.path.join("assets").join("slots.ron"))
            .unwrap();

        let mut reg = AssetRegistry::new(&tmp.path);
        reg.load_all().unwrap();
        assert_eq!(
            reg.get_mesh(slot_id).unwrap().source,
            AssetSource::ProceduralProxy
        );

        // Drop AI placeholder -> resolves AiPlaceholder
        let ai_glb = tmp
            .path
            .join(".sag_cache")
            .join("ai_art")
            .join("env")
            .join("courtyard_pillar.glb");
        write_box_glb(&ai_glb, bounds, Some(("top_torch", [0.0, 4.2, 0.0])));
        reg.scan_overrides();
        assert_eq!(
            reg.get_mesh(slot_id).unwrap().source,
            AssetSource::AiPlaceholder(ai_glb.clone())
        );
        assert!(reg.get_report(slot_id).unwrap().valid);

        // Drop Human override -> HumanOverride wins over AiPlaceholder
        let human_glb = tmp
            .path
            .join("assets")
            .join("overrides")
            .join("env")
            .join("courtyard_pillar.glb");
        write_box_glb(&human_glb, bounds, Some(("top_torch", [0.0, 4.2, 0.0])));
        reg.scan_overrides();
        assert_eq!(
            reg.get_mesh(slot_id).unwrap().source,
            AssetSource::HumanOverride(human_glb.clone())
        );
        assert!(reg.get_report(slot_id).unwrap().valid);

        // Corrupt human override -> falls back safely to AiPlaceholder while flagging error
        std::fs::write(&human_glb, b"not a valid glb").unwrap();
        reg.scan_overrides();
        assert_eq!(
            reg.get_mesh(slot_id).unwrap().source,
            AssetSource::AiPlaceholder(ai_glb)
        );
        let err_report = reg.get_report(slot_id).unwrap();
        assert!(!err_report.valid);
        assert!(err_report
            .issues
            .iter()
            .any(|i| i.code == "OVERRIDE_LOAD_FAILED"));

        // Verify deterministic SlotId hashing
        let mut map = BTreeMap::new();
        map.insert(SlotId::from_slot_path(slot_id), slot_id);
        assert_eq!(
            SlotId::from_slot_path(slot_id),
            SlotId::from_slot_path(slot_id)
        );
    }

    #[test]
    fn cooked_sagmesh_28b_vertex_mikktspace_4_lods_and_cas_dedup_sagpak() {
        let tmp = TempDirGuard::new("cas_sagmesh_sagpak");
        let slot = make_slot(
            ProxyRecipe::Cylinder { segments: 32 },
            SemanticRole::Cover,
            Aabb::new([-0.6, 0.0, -0.6], [0.6, 4.2, 0.6]),
        );
        let mesh = generate_proxy_mesh(&slot);
        let cooked = cook_mesh_data(&mesh).expect("cook_mesh_data");

        assert_eq!(
            std::mem::size_of::<PositionUvVertex>() + std::mem::size_of::<ShadingAttrVertex>(),
            28
        );
        assert_eq!(cooked.pos_uv_stream.len(), mesh.vertices.len());
        assert_eq!(cooked.shading_stream.len(), mesh.vertices.len());
        assert_eq!(cooked.lods[0].index_count, mesh.indices.len() as u32);
        assert!(cooked.lods[1].index_count <= cooked.lods[0].index_count);
        assert!(cooked.lods[2].index_count <= cooked.lods[1].index_count);
        assert!(cooked.lods[3].index_count <= cooked.lods[2].index_count);
        assert!(cooked.sockets.contains_key("top_torch"));

        // Binary .sagmesh roundtrip
        let bytes = cooked.to_sagmesh_bytes();
        let decoded = CookedMesh::from_sagmesh_bytes(&bytes).expect("decode .sagmesh");
        assert_eq!(decoded, cooked);

        // CAS deduplication across multiple puts + .sagpak mmap archive
        let cas = CasStore::for_project(&tmp.path);
        let h1 = cas.put_mesh(cooked.clone(), true).unwrap();
        let h2 = cas.put_mesh(cooked, true).unwrap();
        assert_eq!(h1.id(), h2.id());
        assert_eq!(h1.ref_count(), 3); // CasStore map + h1 + h2
        assert_eq!(cas.stats().unique_blobs, 1);
        assert!(cas.stats().dedup_hits >= 1);

        let tex = cook_rgba8_to_mips(128, 128, vec![200u8; 128 * 128 * 4], true).unwrap();
        assert_eq!(tex.mips.len(), 8); // 128, 64, 32, 16, 8, 4, 2, 1
        assert_eq!(tex.pinned_tail_start_mip, 1); // 64x64 and smaller pinned!
        let th = cas.put_texture(tex, true).unwrap();

        let pak_path = tmp.path.join("dist").join("game.sagpak");
        let packed_count = cas.pack_sagpak(&pak_path).unwrap();
        assert_eq!(packed_count, 2);

        let archive = SagPakArchive::open(&pak_path).unwrap();
        assert_eq!(archive.len(), 2);
        let m_slice = archive.get_verified_slice(h1.id()).expect("verified mesh slice");
        let m_from_pak = CookedMesh::from_sagmesh_bytes(m_slice).unwrap();
        assert_eq!(m_from_pak.asset_id, h1.id());
        let t_slice = archive.get_verified_slice(th.id()).expect("verified tex slice");
        let t_from_pak = CookedTexture::from_sagtex_bytes(t_slice).unwrap();
        assert_eq!(t_from_pak.width, 128);
    }

    #[test]
    fn object_bundle_manifest_parses_tdd_005_ron_and_uniform_autofit_preserves_aspect() {
        let tdd_ron = r#"
ObjectArchetypeManifest(
  schema_version: 2,
  archetype_id: "courtyard_pillar",
  display_name: "Courtyard Pillar",
  semantic_role: Cover,
  config_refs: ["destructible_stone"],
  bounds_local: Aabb(min: (-0.6, 0.0, -0.6), max: (0.6, 4.2, 0.6)),
  pivot: BottomCenter,
  collider: Box(half_extents: (0.6, 2.1, 0.6)),
  components: { "Health": (max: 500.0, current: 500.0) },
  assets: OwnedAssetSlots(
    mesh: MeshSlot(
      proxy_recipe: ChamferedBox(bevel: 0.08, grid_scale_m: 1.0),
      override_file: Some("overrides/mesh.glb"),
      auto_fit_mode: UniformPreserveAspect,
      budgets: MeshBudget(max_triangles_pc: 8000, max_triangles_mobile: 2000, max_tex_dim: 2048),
    ),
    materials: {
      "stone_main": MaterialSlot(
        base_color_tex: Some("overrides/albedo.ktx2"),
        normal_tex: Some("overrides/normal.ktx2"),
        orm_tex: Some("overrides/orm.ktx2"),
        emissive_tex: None,
        factors: PbrFactors(base_color: (1.0, 1.0, 1.0, 1.0), metallic: 0.05, roughness: 0.72, emissive: 0.0),
        alpha_mode: Opaque,
      ),
    },
    audio: { "impact": AudioSlot(fallback_synth: StoneThud, override_file: Some("overrides/impact.wav")) },
    vfx: { "crumble": VfxSlot(emitter_path: Some("overrides/crumble.vfx.ron")) },
  ),
  sockets: [
    SocketDef(name: "top_torch", translation: (0.0, 4.2, 0.0), rotation_quat: (0.0, 0.70710677, 0.0, 0.70710677), scale: (1.0, 1.0, 1.0)),
  ],
)
"#;
        let bundle = ObjectBundleManifest::from_ron_str(tdd_ron).expect("parse TDD-005 RON");
        assert_eq!(bundle.archetype_id, "courtyard_pillar");
        assert_eq!(bundle.components["Health"]["max"], serde_json::json!(500.0));
        assert_eq!(bundle.components["Health"]["current"], serde_json::json!(500.0));
        assert_eq!(bundle.sockets.len(), 1);
        let sxf = bundle.sockets[0].to_socket_transform();
        assert!((sxf.rotation.y - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);

        // Verify JSON & RON map syntax also round-trip cleanly and path traversal is rejected!
        let json_rt = serde_json::to_string(&bundle).expect("serialize JSON");
        let from_json: ObjectBundleManifest =
            serde_json::from_str(&json_rt).expect("deserialize JSON");
        assert_eq!(from_json.components, bundle.components);
        let ron_rt = bundle.to_ron_string().expect("serialize RON");
        let from_ron = ObjectBundleManifest::from_ron_str(&ron_rt).expect("roundtrip RON");
        assert_eq!(from_ron.components, bundle.components);

        let mut evil = bundle.clone();
        evil.archetype_id = "../escape".to_string();
        let tmp = TempDirGuard::new("object_bundles");
        assert!(matches!(
            evil.save_to_objects_dir(&tmp.path.join("objects")),
            Err(AssetError::InvalidArchetypeId(_))
        ));
        bundle
            .save_to_objects_dir(&tmp.path.join("objects"))
            .expect("save bundle");

        let mut reg = AssetRegistry::new(&tmp.path);
        reg.load_all().expect("load_all with objects/ only");
        assert!(reg.get_mesh("courtyard_pillar").is_some());
        assert!(reg.get_cooked_mesh("courtyard_pillar").is_some());

        // Verify uniform Auto-Fit preserves aspect ratio rather than squashing!
        let slot = bundle.to_asset_slot(); // slot extents = (1.2, 4.2, 1.2)
        let mut wide_mesh = generate_proxy_mesh(&make_slot(
            ProxyRecipe::ChamferedBox {
                bevel: 0.02,
                grid_scale_m: 1.0,
            },
            SemanticRole::Cover,
            Aabb::new([-1.0, 0.0, -0.5], [1.0, 2.0, 0.5]), // extents = (2.0, 2.0, 1.0) -> 1:1 X:Y
        ));
        auto_fit_mesh_uniform(&slot, &mut wide_mesh);
        let fitted_ext = wide_mesh.bounds.extents();
        // Uniform factor = min(1.2/2.0=0.6, 4.2/2.0=2.1, 1.2/1.0=1.2) = 0.6 -> X:Y stays 1:1!
        assert!((fitted_ext[0] - 1.2).abs() < 1e-3);
        assert!((fitted_ext[1] - 1.2).abs() < 1e-3);
        assert!((fitted_ext[2] - 0.6).abs() < 1e-3);
    }

    #[test]
    fn background_asset_cooker_debounces_and_delivers_ready_tickets() {
        let tmp = TempDirGuard::new("bg_cooker");
        let overrides = tmp.path.join("objects").join("pillar").join("overrides");
        std::fs::create_dir_all(&overrides).unwrap();
        let cas = std::sync::Arc::new(CasStore::for_project(&tmp.path));
        let cooker = BackgroundAssetCooker::start(
            std::slice::from_ref(&overrides),
            std::sync::Arc::clone(&cas),
            std::time::Duration::from_millis(60),
        )
        .expect("start bg cooker");

        let glb_path = overrides.join("mesh.glb");
        write_box_glb(
            &glb_path,
            Aabb::new([-0.5, 0.0, -0.5], [0.5, 2.0, 0.5]),
            Some(("muzzle", [0.0, 1.5, -0.5])),
        );
        cooker.enqueue_path(&glb_path);

        let mut received = Vec::new();
        let start = std::time::Instant::now();
        while start.elapsed() < std::time::Duration::from_secs(2) {
            received.extend(cooker.drain_ready());
            if !received.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(
            received
                .iter()
                .any(|t| matches!(t, CookedAssetReady::Mesh { .. })),
            "expected CookedAssetReady::Mesh ticket from debounced worker"
        );
    }

    #[test]
    fn voxel_nanite_botanical_dag_monotonicity_sggx_and_u64_dda() {
        for preset in [
            BotanicalTreePreset::AlpineSpruce,
            BotanicalTreePreset::HighlandPine,
            BotanicalTreePreset::BroadleafOak,
        ] {
            let dag = cook_botanical_tree_dag(preset, 22.0, 777).expect("cook botanical DAG");
            assert!(!dag.crown_assemblies.is_empty());
            assert!(!dag.fine_bricks.is_empty());
            assert!(!dag.coarse_bricks.is_empty());
            assert!(dag.cooked_hero_mesh.lod0_triangle_count() >= 60);

            // Verify every brick has non-zero u64 occupancy and strictly monotonic error bounds
            for fb in &dag.fine_bricks {
                assert_ne!(fb.occupancy_u64(), 0);
                assert!(fb.occupied_count() >= 1 && fb.occupied_count() <= 64);
                assert!(fb.errors_wind_level[0] < fb.errors_wind_level[1]);
            }
            let fine_parent = dag.fine_bricks[0].errors_wind_level[1];
            for cb in &dag.coarse_bricks {
                assert_ne!(cb.occupancy_u64(), 0);
                assert!(
                    (cb.errors_wind_level[0] - fine_parent).abs() < 1e-5,
                    "Coarse brick self_error must equal fine brick parent_error for crack-free monotonic cut"
                );
                assert!(cb.errors_wind_level[0] < cb.errors_wind_level[1]);
            }

            // Verify 4-band distance tiering across Low & High scalability profiles
            let high_cfg = VoxelDistanceConfig::from_preset(VoxelScalabilityPreset::High);
            let low_cfg = VoxelDistanceConfig::from_preset(VoxelScalabilityPreset::Low);
            assert_eq!(
                dag.evaluate_band_cut(8.0, 1080.0, 60.0_f32.to_radians(), 0.5, &high_cfg),
                SelectedFoliageBand::HeroOpaqueMesh { lod_index: 0 }
            );
            assert_eq!(
                dag.evaluate_band_cut(25.0, 1080.0, 60.0_f32.to_radians(), 0.5, &low_cfg),
                SelectedFoliageBand::FineCrownBricks,
                "Low preset for older GPUs must switch to u64 Voxel Bricks by 25m!"
            );
            assert_eq!(
                dag.evaluate_band_cut(600.0, 1080.0, 60.0_f32.to_radians(), 0.5, &high_cfg),
                SelectedFoliageBand::CoarseMacroBricks
            );
            assert_eq!(
                dag.evaluate_band_cut(1800.0, 1080.0, 60.0_f32.to_radians(), 0.5, &high_cfg),
                SelectedFoliageBand::HorizonCellHlod
            );
        }

        // Verify anisotropic SGGX fitting (horizontal leaf disc has larger +Y projected area than +X)
        let sggx = SggxMicroflake6B::fit_from_normals_weighted(&[
            (Vec3::new(0.05, 0.99, 0.02), 2.0),
            (Vec3::new(-0.04, 0.99, -0.03), 2.0),
        ]);
        assert!(
            sggx.projected_area(Vec3::Y) > sggx.projected_area(Vec3::X) * 1.8,
            "horizontal foliage microflakes must have higher vertical projected area than grazing horizontal"
        );

        // Verify branchless u64-bitmask 4x4x4 DDA hits occupied sub-voxel in <= 10 steps and misses empty space
        let mask = SparseVoxelBrick4x4x4::voxel_bit(2, 1, 3);
        let brick = SparseVoxelBrick4x4x4 {
            local_center_ext: [0.0, 0.0, 0.0, 2.0], // [-2..+2]^3, voxel size = 1.0m -> cell (2,1,3) is x:[0..1], y:[-1..0], z:[1..2]
            occupancy_u64_lo_hi: [mask as u32, (mask >> 32) as u32],
            sggx_and_optics: sggx.pack_gpu_words(200, 180),
            albedo_sunlit_rgba8: 0xFF33AA44,
            albedo_shaded_rgba8: 0xFF114422,
            principal_frame_meta: [0, 1],
            errors_wind_level: [0.1, 0.4, 0.5, 1.0],
        };
        let hit = trace_brick_u64_dda(
            &brick,
            Vec3::new(0.5, -0.5, -5.0),
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("ray aimed through sub-voxel (2,1,3) must hit");
        assert_eq!(hit.cell_xyz, [2, 1, 3]);
        assert!(hit.steps_taken <= 10);
        assert!(
            trace_brick_u64_dda(
                &brick,
                Vec3::new(-1.5, -1.5, -5.0),
                Vec3::new(0.0, 0.0, 1.0),
            )
            .is_none(),
            "ray through unoccupied sub-voxels must miss cleanly"
        );
    }
}
