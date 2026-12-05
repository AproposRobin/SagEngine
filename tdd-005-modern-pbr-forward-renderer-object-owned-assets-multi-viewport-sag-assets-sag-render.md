# [TDD-005] Modern PBR Forward+ Renderer, Object-Owned Assets & Multi-Viewport (sag-assets & sag-render)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-005` |
| **Status** | Approved |
| **Version** | v2.1 |
| **Author** | Anthony Travis |
| **Project / Module** | Sagittarius Engine / sag-assets & sag-render |
| **Last Updated** | Dec 5, 2026 |

## Table of Contents
1. [Executive Summary & Pillars](#1-executive-summary-pillars)
2. [System Architecture & Ownership](#2-system-architecture-ownership)
3. [Data Structures & Memory Budget](#3-data-structures-memory-budget)
4. [Networking & Replication](#4-networking-replication)
5. [Performance & Profiling Targets](#5-performance-profiling-targets)
6. [Tooling & Pipeline Integration](#6-tooling-pipeline-integration)
7. [Edge Cases & Risks](#7-edge-cases-risks)

## 1. Executive Summary & Pillars

**`sag-assets`** and **`sag-render`** deliver **Sagittarius Engine v2.0**'s **GPU-Driven Clustered 3D Froxel Forward+ PBR Renderer**, its **Two-Layer Object-Owned Content-Addressed Asset Pipeline (Zero Content Browser)**, and its **Multi-Viewport & Multi-Window Rendering Architecture** unified over a single `winit`-free `SharedGpuContext`.

Legacy engines drown creators in sprawling Content Browsers while prototype CPU-bound draw loops collapse past a few thousand objects. Sagittarius v2.0 preserves **100% Zero-Content-Browser `objects/<archetype_id>/` simplicity** for creators and CLI agents while driving **`250,000+` varied PBR instances, `1,024–4,096` dynamic lights, multi-kilometer `256m` cell worlds, and 4 simultaneous Multi-Window PIE surfaces at `60–120+ FPS`**:

1. **Two-Layer Object-Owned CAS Asset Architecture (`sag-assets`):** Every game object owns its logical asset slots at `objects/<archetype_id>/` (`ObjectArchetypeId(u64)`) + `overrides/` for drop-in `.glb`, `.ktx2`/`.png`, and `.wav`/`.ogg` art. Physically, background cookers (`100 ms` write-settle debounce) hash every cooked payload by **`BLAKE3` (`AssetId(u128)`)** into `.sag_cache/cooked/cas/` (and shipping `.sagpak`)—deduplicating 100% of shared meshes, KTX2 `BC7`/`BC5`/`ASTC` PBR mip streams, skeletons, and audio across disk and `SharedGpuContext` VRAM.
2. **GPU-Driven Scene Culling, Voxel-Nanite SGGX Foliage & Bindless Clustered Forward+ (`sag-render`):** Persistent quantized GPU MegaBuffers (`28 B/vtx` de-interleaved `PositionUv` + MikkTSpace `OctNormalTangentColor`, 4 `meshopt` LODs) feed **Two-Phase GPU Frustum & Hi-Z Occlusion Culling** emitting indirect draw batches with **Bindless `TEXTURE_BINDING_ARRAY`** where adapter capabilities allow and an **automatic portable `Texture2DArray`/batched indirect fallback** so every Windows `DX12`, `Vulkan`, `WARP`, Mobile, and headless CI adapter passes 100% cleanly. Dense forests & vistas use a **UE5.6 Witcher-4-inspired Voxel-Nanite Foliage & Distant Tree Cluster Pipeline**: near-field 3D geometric branches/leaves (`LOD0..LOD2`) crossfade via stochastic phase-jitter into hierarchical **`4x4x4` (`u64` occupancy bitmask) & `8x8x8` volumetric micro-voxel bricks (`VoxelBrickCluster`)** shaded with **6-Byte SGGX symmetric microflake projected-area distributions** (preserving directional canopy opacity, internal multiple scattering, wind sway, and volumetric self-shadowing with zero alpha-card quad overdraw or flat billboard pop-in), unified with **Camera-Relative (`RTE`)** `f32`, **Infinite Reverse-Z** (`Depth32Float`), **`16x9x24` 3D Froxel Forward+** (`1,024+` dynamic point/spot lights), texel-stabilized **`4096^2` 4-Cascade Shadow Atlas**, **Hillaire Sky/Atmosphere + Volumetric Fog + IBL**, priority **`8 MB/frame` KTX2 mip-streamer**, and linear HDR **`GTAO -> TAA -> Dual-Kawase Bloom -> AgX Tonemap`**.
3. **Four First-Class Viewports on One `SharedGpuContext` (Zero VSync Serialization):**
   - **Main Level Viewport:** Rendered zero-blit into `egui_dock`'s `ViewportRect` scissor hole, followed by post-tonemap `sag-ui` HUD (`TDD-007`), depth-cleared **3D Transform Gizmos**, oriented `yaw_deg` Informative Volumes, and cropped async `8x8` `R32Uint` picking (`0.00 ms` `Maintain::Wait` stalls).
   - **Object Editor Preview Viewport:** Studio 3-point + neutral cubemap lit single-archetype stage (`768x768` nominal, `1024x1024` max, dirty-only, `0.0 ms` when idle).
   - **Multi-Window PIE Surfaces:** Logical `1280x720` secondary windows (`0.75x` `960x540` internal 3D + spatial/TAAU upscale when `Players >= 3`), using `PresentMode::Fifo` **only on the OS-focused window** and `PresentMode::Mailbox` / `AutoNoVsync` on unfocused PIE surfaces to eliminate `15 FPS` multi-window VBlank serialization.
   - **Multi-Pass Agent Vision (`sag capture`):** Cached headless/shared `SharedGpuContext` capture renderer reusing compiled pipelines and uploaded CAS meshes across RPC calls (never recreating `wgpu::Device` per call), producing `rgb,depth,semantic_id,navmesh` passes + full `SemanticLegendEntry`.
4. **Two-Layer `RenderGraph` + `RhiDevice` Scalability:** Declarative `RenderGraph` (transient texture aliasing ~45% VRAM savings + automatic dead-pass culling) sits cleanly above `pub trait RhiDevice` (`wgpu 23` `DX12`/`Vulkan`/`Metal` today; Phase 4 Console backends **PS5 `AGC`, Xbox `GDK/DX12`, Nintendo Switch `NVN`**).

## 2. System Architecture & Ownership

### GPU-Driven RenderGraph & Content-Addressed Asset Streaming Pipeline

```mermaid
flowchart TD
  subgraph SimExtract["Stage 8 Parallel RenderAndAudioExtract (<1.0ms)"]
    ECS["sag-world Dirty Chunks (256m WorldPos, Prev + Curr Tick + Net VisualSmoothing)"]
    Scatter["Camera-Relative f32 Delta Scatter (lerp/slerp alpha) -> Double-Buffered RenderWorld"]
    CasCook["sag-assets Background Cooker (100ms Debounce -> BLAKE3 CAS .sagmesh / .sagtex + 8MB/f Mip Streamer)"]
  end

  subgraph SharedGPU["SharedGpuContext (winit-Free SurfaceId u64 + Persisted PipelineCache)"]
    Mega["Persistent GPU MegaBuffers: 16B PositionUv + 12B MikkTSpace ShadingAttr + Bindless Material/Texture Table"]
    Shadows["Shared 4k-8k Depth32Float Shadow Atlas (Texel-Snapped 4-Cascade CSM / Multi-PIE Quadrants / VSM)"]
  end

  subgraph Graph["Declarative Per-View RenderGraph (Aliased Transient Texture Heap)"]
    Phase1["1. GPU Cull Phase 1 (Frustum + LOD0..3/HLOD + Reprojected Hi-Z) -> Reverse-Z Depth Prepass"]
    Phase2["2. SPD Hi-Z Pyramid Build + Phase 2 Disocclusion + Terrain/Foliage/VFX Cull + 16x9x24 Froxel Cull"]
    Color["3. Clustered Forward+ HDR Pass (Rgba16Float, multi_draw_indexed_indirect, Hillaire Sky & Dynamic IBL)"]
    Post["4. Linear HDR Post Chain: GTAO -> TAA Resolve -> Dual-Kawase Bloom -> AgX Tonemap"]
    PostUI["5. Post-Tonemap sRGB: sag-ui HUD + Depth-Cleared 3D Gizmos, Oriented Volumes & Async 8x8 Pick"]
  end

  ECS --> Scatter
  Scatter -->|"Dirty GpuObjectRecord Deltas"| Mega
  CasCook -->|"Staging Ring + 3-Frame Epoch GC"| Mega
  Mega --> Phase1
  Phase1 --> Phase2
  Shadows --> Color
  Phase2 --> Color
  Color --> Post
  Post --> PostUI
```

### Detailed Subsystem Specifications

1. **Camera-Relative Coordinates (`RTE`) & Infinite Reverse-Z:**
   - World positions (`WorldPos { cell: IVec3, local: Vec3 }`) convert during `RenderAndAudioExtract` to camera-relative `f32` (`(entity_cell - cam_cell) * 256.0 + (entity_local - cam_local)`), keeping GPU vertex transforms sub-millimeter accurate at `100+ km` from origin.
   - All perspective passes bind `Depth32Float` with **Infinite Reverse-Z** (`near -> 1.0`, `far -> 0.0`, `CompareFunction::GreaterEqual`, clear `0.0`), eliminating far-field Z-fighting.
2. **Two-Phase GPU Hi-Z Culling, Bindless PBR & `TDD-007` Pass Integration:**
   - Phase 1 tests bounding spheres against 6 frustum planes and last frame's `HiZPyramid`, selecting `meshopt` `LOD0..LOD3` (or `> 512m` cell `HLOD`) and populating the Reverse-Z Depth Prepass alongside `sag-terrain` clipmaps (`TDD-007`).
   - Phase 2 builds the current `HiZPyramid` via single-pass downsample compute, disoccludes newly visible meshes and `sag-terrain` foliage blades with zero 1-frame popping, bins up to `4,096` lights + OBB decals into `16 x 9 x 24 = 3,456` exponential-Z froxels, and executes `multi_draw_indexed_indirect` (`DepthCompare::Equal`, zero opaque overdraw) + `sag-anim` `3x4` bone skinning + `sag-vfx` froxel-lit particles.
   - **Post-Tonemap Semantic Fidelity:** 3D Transform Gizmos, oriented `yaw_deg` `InformativeVolume` wireframes, semantic `Change-Ledger` outlines, and `sag-ui` runtime HUD render *after* `AgX` tonemapping so exact UI/semantic colors never hue-shift.
3. **Non-Blocking Multi-Window PIE & Dedicated Observer Surfaces:**
   - `sag-render` stays 100% `winit`-free via `SurfaceId(u64)`. Only the OS-focused surface uses `PresentMode::Fifo`; unfocused PIE surfaces use `PresentMode::Mailbox` (`AutoNoVsync` fallback) and submit in one batched `queue.submit` per frame.
   - In `DedicatedServer + 1..4 Clients`, `PieServer` allocates `0` swapchains while `MainViewport` remains on `EditorAuthored` (with optional server authority wireframe overlay).

4. **Distance-Tiered Voxel-Nanite Foliage, `u64` Bitmask DDA & SGGX Canopy Shading (UE 5.5/5.6 Witcher-4 Kovir + Older-GPU Compatibility):**
   - **100% Standard `wgpu` Shaders (Zero Mesh Shaders, Zero RT Cores, Zero 3D Textures):** Runs on every `DX12`, `Vulkan`, `Metal`, and `WARP` GPU via configurable **`VoxelDistanceConfig`** (`Low / Medium / High / Ultra` scalability profiles that pull the voxel band closer on older GPUs to eliminate sub-pixel triangle helper-lane quad overdraw):
     - **Band 0 — Near Hero 3D Geometry (`0 .. near_mesh_end_m`, e.g. `0–38 m` High / `0–16 m` Low):** Opaque `meshopt` 3D bark, branches, and needle/leaf assemblies (`draw_indexed_indirect`, `0` `discard` alpha cards).
     - **Transition Zone (`transition_start_m .. near_mesh_end_m`, e.g. `30–38 m`):** Complementary **Interleaved Gradient Noise (`IGN`)** screen-door dither crossfade (`Band 0` draws `ign >= t`, `Band 1` draws `ign < t` — `0` alpha-blending, `0` double-shading, `0` pop-in).
     - **Band 1 — Mid/Far Volumetric `4x4x4` `u64` Voxel Bricks (`~30 m .. 1,500 m+`):** Monotonic-error Cluster-DAG (`FineCrownBricks` -> `CoarseMacroBricks`) culled via 2-phase GPU Frustum + Reverse-Z `Hi-Z` into `1` `draw_indirect` call of tight screen-aligned bounding quads. Fragments step a **branchless `4x4x4` `u64`-bitmask Amanatides-Woo DDA (`<= 10` integer ALU ops)** in Depth Prepass (`@builtin(frag_depth)`) and shade **`1x` per visible pixel** (`DepthCompare::GreaterEqual`) in Forward+ HDR.
     - **Band 2 — Extreme Horizon Cell HLOD (`> 1,500 m`):** Merged `256m` `WorldCell` horizon HLOD vista (`1` draw per unloaded distant cell).
   - **Analytic 6-Byte SGGX Microflake Shading & Shimmer-Free Wind (`Heitz et al. SIGGRAPH 2015`):** Each `64 B` `SparseVoxelBrick4x4x4` stores its `u64` occupancy bitmask, **6-Byte SGGX symmetric positive-definite projected-area matrix $S$** (`sigma_xyz: [u8; 3]`, `corr_xy_xz_yz: [i8; 3]`), sunlit/shaded dual-albedo, canopy cone-AO, and warm back-lit sun subsurface transmittance—while smoothly attenuating high-frequency needle/leaf flutter below `~2 px` footprint (preserving coherent trunk/bough sway) so TAA stays razor-sharp.

## 3. Data Structures & Memory Budget

### Unified `ObjectArchetypeManifest` (`sag-world` + `sag-assets`) & PBR `MaterialSlot`

`sag-assets` owns pure asset/material/socket contracts embedded inside `sag-world::ObjectArchetypeManifest` (`objects/<id>/archetype.ron`), preserving full `Quat` socket orientations and glTF Metallic-Roughness PBR textures:

```ron
// objects/courtyard_pillar/archetype.ron
ObjectArchetypeManifest(
  schema_version: 2,
  archetype_id: "courtyard_pillar",            // Hashed to ObjectArchetypeId(u64) & ArchetypeNetIndex(u32)
  display_name: "Courtyard Pillar",
  semantic_role: Cover,
  config_refs: ["destructible_stone"],         // Baked to ConfigHandle(u16) on release
  bounds_local: Aabb(min: (-0.6, 0.0, -0.6), max: (0.6, 4.2, 0.6)),
  pivot: BottomCenter,
  collider: Box(half_extents: (0.6, 2.1, 0.6)),
  components: { "Health": (max: 500.0, current: 500.0) },
  assets: OwnedAssetSlots(
    mesh: MeshSlot(
      proxy_recipe: ChamferedBox(bevel: 0.08, grid_scale_m: 1.0),
      override_file: Some("overrides/mesh.glb"),
      auto_fit_mode: UniformPreserveAspect,    // Default: never squashes mesh aspect ratio
      budgets: MeshBudget(max_triangles_pc: 8000, max_triangles_mobile: 2000, max_tex_dim: 2048),
    ),
    materials: {
      "stone_main": MaterialSlot(
        base_color_tex: Some("overrides/albedo.ktx2"),       // BC7 (PC/Console) / ASTC (Mobile) sRGB
        normal_tex: Some("overrides/normal.ktx2"),           // BC5 / ASTC 2-ch Linear + MikkTSpace tangents
        orm_tex: Some("overrides/orm.ktx2"),                 // Packed R=AO, G=Roughness, B=Metallic Linear
        emissive_tex: None,
        factors: PbrFactors(base_color: (1.0, 1.0, 1.0, 1.0), metallic: 0.05, roughness: 0.72, emissive: 0.0),
        alpha_mode: Opaque,
      ),
    },
    audio: { "impact": AudioSlot(fallback_synth: StoneThud, override_file: Some("overrides/impact.wav")) },
    vfx: { "crumble": VfxSlot(emitter_path: Some("overrides/crumble.vfx.ron")) },
  ),
  sockets: [
    SocketDef(name: "top_torch", translation: (0.0, 4.2, 0.0), rotation_quat: (0.0, 0.0, 0.0, 1.0), scale: (1.0, 1.0, 1.0)),
  ],
)
```

### Quantized De-Interleaved `.sagmesh` (`28 Bytes/Vertex`) & `SharedGpuContext`
- **`PositionUvVertex` (`16 B`):** `pos_unorm16x4: [u16; 4]` (AABB-normalized) + `uv_f16x2: [u16; 2]` — bound alone during Depth Prepass, Shadow Cascades, and `R32Uint` Pick (66% bandwidth reduction vs. 48B `f32` vertices).
- **`ShadingAttrVertex` (`12 B`):** Octahedral `snorm16x2` normal + octahedral `snorm16x2` **MikkTSpace tangent** (+ sign bit) + `unorm8x4` vertex color.
- **`SparseVoxelBrick4x4x4` (`64 B` WGSL-Aligned GPU Pod) & `SggxMicroflake6B` (`6 B`):**
  - `occupancy_u64_lo_hi: [u32; 2]` (`64` micro-voxels/brick, `1` bit/voxel stepped in `<= 10` integer DDA ops; Level-2 coarse macro-bricks aggregate `2x2x2` child `4x4x4` bricks with monotonic `self_error_m < parent_error_m`).
  - `sggx_and_optics: [u32; 2]` (`sigma_xyz: [u8; 3]`, `corr_xy_xz_yz: [i8; 3]`, `cone_ao_u8`, `subsurface_transmittance_u8`) + `albedo_sunlit_rgba8: u32` + `albedo_shaded_rgba8: u32` + `errors_wind_level: [f32; 4]` — fitting inside `sag-terrain`'s existing `256 / 224 / 512 / 64 MB` VRAM pool.

### Reconciled 6-Column GPU & Asset VRAM Budget (`TDD-005` + `TDD-007` + `TDD-003` Dev Targets)

Matches `TDD-001`'s Master Table (`2,304 / 1,536 / 4,096 / 512 / 0 / 0 MB`) with zero uncounted pools:

| GPU / Asset VRAM Pool | PC Dev (ObjEd + 4-PIE) | PC Shipping (8 GB Min) | Consoles (Unified) | Mobile (Unified) | 250p Standard Server | 1,000p Mesh Node |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static & Skinned MegaBuffers + Bone Palettes (`005/007`)** | `320 MB` | `224 MB` | `640 MB` | `80 MB` | `0 MB` | `0 MB` |
| **CAS Texture Mip-Streaming Pool (`BC7`/`BC5`/`ASTC`)** | `896 MB` | `672 MB` | `2,048 MB` | `224 MB` | `0 MB` | `0 MB` |
| **Clipmap Terrain Pyramids & Indirect Foliage (`sag-terrain`)** | `256 MB` | `224 MB` | `512 MB` | `64 MB` | `0 MB` | `0 MB` |
| **Shadow Atlas (`4k–8k`), `RenderGraph` Transient HDR & Froxels** | `320 MB` | `256 MB` | `640 MB` | `96 MB` | `0 MB` | `0 MB` |
| **GPU Compute VFX Pools (`sag-vfx`) & HUD Atlases (`sag-ui`)** | `128 MB` | `128 MB` | `224 MB` | `32 MB` | `0 MB` | `0 MB` |
| **Parametric Proxy Reserve & `8 MB/f` Async Upload Ring** | `44 MB` | `32 MB` | `32 MB` | `16 MB` | `0 MB` | `0 MB` |
| **Dev-Only Targets (`ObjEd 24` + `Thumbs 128` + `Pick/Gizmo 28` + `4-PIE 112` + `Vision 48`)** | `340 MB` | `0 MB` | `0 MB` | `0 MB` | `0 MB` | `0 MB` |
| **Total Shared GPU / Unified Memory Ceiling** | **`2,304 MB`** | **`1,536 MB`** | **`4,096 MB`** | **`512 MB`** | **`0 MB`** | **`0 MB`** |

## 4. Networking & Replication

Rendering and CAS GPU residency are 100% client-local (`0 MB` VRAM on `sag-server` and `sag-gateway` nodes):

- **4-Byte `ArchetypeNetIndex(u32)` Wire Binding:** Replicated spawn packets transmit dense `ArchetypeNetIndex(u32)` handles resolved locally to `ObjectArchetypeId(u64)` -> deduplicated `AssetHandle<Mesh>` / `AssetHandle<Material>` in O(1).
- **Sub-Frame Visual Interpolation & `sag-net` Error Decay:** `RenderAndAudioExtract` combines `FixedClock::alpha()` (`lerp/slerp` between `PrevGlobalTransform` and `GlobalTransform`), Cubic Hermite remote proxy splines, and `sag-net`'s exponential `VisualSmoothingTable` (`30 ms` tau decay, `4.0 m` snap threshold) without ever mutating deterministic simulation components.
- **Headless Server Fast-Boot:** Dedicated servers (`sag-server`) parse only `bounds_local`, `collider`, and `sockets` (`SocketTransform` `Quat`) from `objects/*/archetype.ron` + `.sagskel` hitbox metadata, skipping all GPU buffers, textures, and shaders (`< 50 ms` boot).

## 5. Performance & Profiling Targets

| Render Pass / Benchmark | PC High (`120 FPS` / `8.33 ms`) | PC Base & Console (`60 FPS`) | Mobile (`60 / 30 FPS`) | Notes & Scale Envelope |
| :--- | :---: | :---: | :---: | :--- |
| **Total GPU Frame (`250k` PBR Objects + `1,024` Lights)** | `<= 6.50 ms` (`>= 120 FPS`) | `<= 13.50 ms` (`>= 60 FPS`) | `<= 14.00 ms` | Includes Terrain, Foliage, Skinning, VFX & HUD |
| **`100,000+` Voxel-Nanite Forest Trees (`u64` DDA + SGGX + 4-CSM)** | `<= 6.50 ms` (`>= 120 FPS`) | `<= 11.50 ms` (`>= 60 FPS`) | `<= 13.00 ms` | `1` indirect brick draw + `Hi-Z` cull + `VoxelDistanceConfig` (`Low..Ultra`) |
| **2-Phase GPU Hi-Z Cull + Depth Prepass + Hi-Z Build** | `<= 0.65 ms` | `<= 1.20 ms` | `<= 1.40 ms` | `PositionUv` 16B stream only; `multi_draw_indexed_indirect` |
| **Shadow Atlas CSM / VSM Pass (`4k–8k`)** | `<= 1.10 ms` | `<= 2.10 ms` | `<= 2.20 ms` | GPU-culled casters + texel-grid stabilization |
| **`16x9x24` 3D Froxel Light & Decal Cull (`4,096` Lights)** | `<= 0.30 ms` | `<= 0.55 ms` | `<= 0.80 ms` | Zero depth-reduction barrier |
| **Clustered Forward+ PBR + Sky/IBL + Terrain/VFX (`005/007`)** | `<= 3.10 ms` | `<= 6.80 ms` | `<= 7.20 ms` | `DepthCompare::Equal` zero opaque overdraw; Bindless |
| **Linear HDR Post (`GTAO -> TAA -> Bloom -> AgX`) + HUD** | `<= 1.10 ms` | `<= 2.10 ms` | `<= 1.80 ms` | Aliased transient heap |
| **Object Editor Preview (`768x768` Nominal, `1024x1024` Max)** | `<= 0.80 ms` | `<= 1.20 ms` | N/A *(Dev)* | **`0.00 ms`** when tab closed or turntable/asset clean |
| **4-Window Multi-PIE (`1280x720` Logical, `0.75x` `960x540` 3D)** | `<= 11.00 ms` (`>= 90 FPS`) | `<= 15.00 ms` (`>= 60 FPS`) | N/A *(Dev)* | `Fifo` focused + `Mailbox` unfocused; shared Shadow Atlas |
| **Background CAS Override Cook & Live Bindless Swap** | `< 50 ms` | `< 50 ms` | Cooked offline | `100 ms` debounce + `8 MB/f` staging ring (`0` frame stall) |

## 6. Tooling & Pipeline Integration

1. **Zero-Content-Browser Drop-In Over `BLAKE3` CAS:** Dropping `mesh.glb` or `albedo.ktx2` into `objects/<id>/overrides/` (or onto the Object Editor Preview) runs a `100 ms`-debounced worker job: extracts glTF PBR materials, preserves full `Quat` `SocketTransform`s, generates MikkTSpace tangents + 4 `meshopt` LODs, encodes KTX2 `BC7`/`BC5` mips, stores deduplicated blobs in `.sag_cache/cooked/cas/<blake3>`, swaps the bindless table slot at Stage 1, and retires old GPU buffers via a 3-frame epoch queue.
2. **Aspect-Preserving Auto-Fit & Contract Validator:** Checks 15% bounds/pivot tolerances, required `SocketDef` nodes, `max_triangles`, and `max_tex_dim`. One-click **Auto-Fit** defaults to **uniform aspect-preserving scale** (`min(slot_ext / mesh_ext)`) so characters and props never squash non-uniformly.
3. **Persisted PSO Cache & Shipping `.sagpak` Cooker (`sag build`):** Persists `wgpu::PipelineCache` to `.sag_cache/pso_cache_<adapter>.bin` for stutter-free boot, pre-compiles `naga` shader binaries for Phase 4 Console `RhiDevice` backends (`AGC`, `GDK/DX12`, `NVN`), and packs deduplicated CAS assets into memory-mapped `.sagpak` archives (supporting `--strict-no-proxies` in CI).

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Multi-Window PIE Swapchain Reconfigure (`SurfaceError::Lost` / `SurfaceError::Outdated`)** | **High** | Each `SurfaceId(u64)` handles `SurfaceError::Lost` and `SurfaceError::Outdated` independently on its own `wgpu::Surface` without resetting `SharedGpuContext` or interrupting sibling PIE windows; minimized windows skip `RenderGraph` execution cleanly. |
| **2** | **Multi-Window PIE `15 FPS` VBlank Serialization Trap (`PresentMode::Fifo` x 4)** | **Critical** | `SharedGpuContext` binds `PresentMode::Fifo` strictly to the OS-focused window and configures all unfocused PIE surfaces with `PresentMode::Mailbox` / `AutoNoVsync`, encoding all viewports into one batched `queue.submit`. |
| **3** | **Per-Frame Full-Scene `R32Uint` Pass & `Maintain::Wait` Stalls** | **High** | Unconditional `R32Uint` passes are prohibited: `RenderGraph` culls `IdPickPass` unless a click/vision request is queued, renders an `8x8` cursor-cropped scissor, and reads back asynchronously via a 2-slot `MAP_READ` ring (`Maintain::Poll`). |
| **4** | **100 Archetypes Sharing Trim Sheets Duplicating Disk & VRAM** | **High** | Two-layer CAS design keeps `objects/<id>/` authoring pure while keying `.sag_cache/cooked/cas/` and `GpuTexturePool` / `GpuMeshPool` by `BLAKE3` `AssetId(u128)` with atomic ref-counts (`0` duplicate bytes). |
| **5** | **Shadow Shimmering or Multi-PIE Shadow VRAM Explosion** | **Medium** | Single shared `4096x4096–8192x8192` `Depth32Float` Shadow Atlas snaps cascade ortho projections to exact world-space texel increments and dynamically subdivides quadrants when `2..4` PIE windows are open. |
| **6** | **Tonemapper Shifting 3D Gizmo, Volume, or Runtime HUD Colors** | **Medium** | `AgX` tonemapping resolves HDR `Rgba16Float` to sRGB *before* compositing `sag-ui` Runtime HUD, depth-cleared 3D Gizmos, oriented `yaw_deg` Volumes, and `Change-Ledger` outlines. |
| **7** | **`sag capture` Recreating GPU Devices or Faking NavMesh Grids** | **Medium** | Vision captures execute as an async subgraph on the existing `SharedGpuContext` (`<= 2/sec` cap during human play) and render genuine baked `NavMesh` + `rapier3d` collider wireframes. |
| **8** | **Dense Forest Alpha-Card Quad Overdraw & Flat Billboard Pop-In** | **High** | Replaces distant alpha-tested cards with **Voxel-Nanite `4x4x4`/`8x8x8` Micro-Voxel Cluster-DAGs** shaded via **6-Byte SGGX symmetric microflake distributions**, stochastic phase-jittered crossfades, and volumetric canopy self-shadowing. |
| **9** | **DX12 / Vulkan / WARP / Headless CI Bindless Capability Variance** | **High** | `SharedGpuContext` probes `TEXTURE_BINDING_ARRAY` + `MULTI_DRAW_INDIRECT` at adapter init and transparently selects `BindlessIndirect` on Tier-1 GPUs or portable `BatchedArrayIndirect` (`Texture2DArray` + storage-pulled instances) on software WARP/CI/Mobile with 100% identical WGSL shading outputs. |
