# [TDD-005] Modern PBR Forward+ Renderer, Object-Owned Assets & Multi-Viewport (sag-assets & sag-render)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-005` |
| **Status** | Draft |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | AIGameEngine / sag-assets & sag-render |
| **Last Updated** | Dec 1, 2026 |

## Table of Contents
1. [Executive Summary & Pillars](#1-executive-summary-pillars)
2. [System Architecture & Ownership](#2-system-architecture-ownership)
3. [Data Structures & Memory Budget](#3-data-structures-memory-budget)
4. [Networking & Replication](#4-networking-replication)
5. [Performance & Profiling Targets](#5-performance-profiling-targets)
6. [Tooling & Pipeline Integration](#6-tooling-pipeline-integration)
7. [Edge Cases & Risks](#7-edge-cases-risks)

## 1. Executive Summary & Pillars

**`sag-assets`** and **`sag-render`** deliver Sagittarius Engine v2.0's **Modern Stylized PBR Forward+ Renderer**, its **Object-Owned Asset Model (Zero Content Browser)**, and its **Multi-Viewport & Multi-Window Rendering Pipeline** unified over a single shared `wgpu::Device`.

Legacy engines drown creators in massive Content Browsers, broken folder hierarchies, and tangled prefab-to-asset paths—forcing humans to play librarian before they can test an idea. Sagittarius v2.0 eliminates the Content Browser completely and organizes all visual/audio data directly around the game objects themselves:

1. **Object-Owned Asset Model (Zero Content Browser):** Every object archetype owns its own self-contained bundle at `objects/<archetype_id>/` holding its typed mesh, material/texture, and audio slots plus an `overrides/` drop-in folder for human `.glb`/`.ktx2`/`.wav` replacements validated automatically against bounds, pivot, sockets, and platform budgets.
2. **Semantic Parametric Proxies From Frame One:** Before any custom human or AI art exists, `sag-assets` procedurally generates crisp, accurately proportioned geometry with **triplanar grid PBR materials color-coded by gameplay role** (cover = slate, hazard = amber, interactive = cyan, spawn/objective = emerald, character/vehicle = indigo) alongside exact collision hulls and attachment sockets.
3. **Four First-Class Render Viewports on One Shared `wgpu::Device`:**
   - **Main Level Viewport:** Modern stylized PBR Forward+ (`wgpu 23`), cascaded shadows, clustered/tiled lights, triplanar proxy shading, interactive **3D Transform Gizmo** pass (X/Y/Z translate arrows, rotation rings, scale handles with ray-axis picking), Informative Volume overlays, and hybrid `R32Uint` + ray-vs-volume OBB picking.
   - **Object Editor Preview Viewport:** Isolated offscreen/docked 3D preview target with **studio 3-point key/fill/rim lighting**, turntable orbit camera, ground reference grid, and collider & socket gizmos rendering **ONLY** the currently edited `ObjectArchetype`.
   - **Multi-Window PIE Surfaces:** Multiple independent `winit 0.30` OS windows (`wgpu::Surface`s) sharing one `wgpu::Device`, shader pipeline cache, and GPU mesh/texture residency pool so creators can visually run `1 Server + 2–4 Clients` simultaneously on one PC without duplicating VRAM.
   - **Multi-Pass Agent Vision:** On-demand asynchronous offscreen passes (`RGB`, `Linear Depth`, `Semantic Entity-ID`, `Navmesh/Collision`) powering Dual-Mode Perception for connected CLI agents.
4. **Cross-Platform `RenderBackend` Trait:** Built on `wgpu 23` (DX12, Vulkan, Metal) for PC and Mobile, behind a clean `RenderBackend` trait so Phase 3 Console backends (GNM/AGC/NVN) plug in without touching shaders or gameplay.

## 2. System Architecture & Ownership

### Object-Owned Asset Resolution & Shared-Device Multi-Viewport Pipeline

```mermaid
flowchart LR
  subgraph ObjAssets["Object-Owned Asset Bundle (objects/{archetype_id}/)"]
    HumanArt["1. Human Override (overrides/*.glb, *.ktx2, *.wav)"]
    AiArt["2. Optional AI Placeholder (.sag_cache/ai_art/)"]
    Proxy["3. Parametric Proxy Generator (Guaranteed Fallback)"]
  end

  subgraph AssetPipe["sag-assets (Per-Object Contract & GPU Cache)"]
    Manifest["ObjectArchetype Asset Slots (archetype.ron)"]
    Valid["Contract Validator (Bounds, Pivot, Sockets, Budgets)"]
    GpuPool["Shared GPU Mesh, Texture & Material Cache (Shared wgpu::Device)"]
  end

  subgraph RenderGraph["sag-render (Single Shared wgpu::Device)"]
    MainVP["1. Main Level Viewport (Forward+ PBR, 3D Gizmo, Volumes, R32Uint Pick)"]
    ObjVP["2. Object Editor Preview Viewport (Studio 3-Point Rig, Grid, Sockets)"]
    PieWins["3. Multi-Window PIE Surfaces (winit 0.30 Surfaces 1..N)"]
    VisionVP["4. Multi-Pass Agent Vision (RGB, Depth, Semantic-ID, Navmesh)"]
  end

  HumanArt --> Valid
  AiArt --> Valid
  Proxy --> Manifest
  Valid -->|"Valid or Auto-Fit"| Manifest
  Valid -.->|"Budget / Bounds Warning"| MainVP
  Manifest --> GpuPool
  GpuPool --> MainVP
  GpuPool --> ObjVP
  GpuPool --> PieWins
  GpuPool --> VisionVP
```

### Detailed Multi-Viewport & Multi-Window Architecture

#### 1. Main Level Viewport (`wgpu 23` Forward+ + Interactive 3D Transform Gizmo)
- **Scene Pass:** Cascaded Shadow Maps (2–3 cascades) → Forward+ Tile/Cluster Light Culling Compute → Stylized PBR Forward+ Main Pass (3D + 2D orthographic sprite batcher) → AgX/ACES Tonemap, Bloom & Atmospheric Fog.
- **Interactive 3D Transform Gizmo Pass (Explicit Transform Mode Only):** Rendered cleanly on top of the scene when the creator enters Transform Mode (`Move` / `Rotate` / `Scale`):
  - **Handles:** Color-coded X (red), Y (green), Z (blue) translation arrows + planar quads, gimbal rotation rings, and uniform/per-axis scale cubes.
  - **Screen-Constant Scale:** Gizmo matrix scales proportionally to camera distance so handles remain effortless to grab whether zoomed into a prop or framing an entire courtyard.
  - **Analytical Ray-Axis Picking:** Pointer rays intersect gizmo handle primitives (cylinders/cones for arrows, tori for rotation rings, OBBs for scale handles) *before* falling through to scene picking, guaranteeing crisp drag manipulation without accidental deselection.
- **Hybrid GPU + Raycast Picking (`Smart | Objects | Volumes`):** Uses an on-demand **`R32Uint` GPU Entity-ID target** for pixel-accurate mesh selection combined with analytical **ray-vs-volume OBB intersection** for translucent Informative Volumes.
- **Single-Pass Dockable UI Compositing:** `egui 0.30` (`egui-wgpu` + `egui_dock`) composites directly onto the main swapchain (`LoadOp::Load`) after post-processing—zero redundant blit overhead.

#### 2. Object Editor Preview Viewport (Isolated Studio Stage)
- Renders **ONLY** the target `ObjectArchetype` inside an isolated lightweight `PreviewScene` with zero bleed from the Main Level Viewport:
  - **Studio 3-Point Lighting Rig:** Warm key light (45° azimuth), cool soft fill light, and subtle silhouette rim light + neutral studio IBL so proportions, normals, and materials read clearly.
  - **Turntable Orbit Camera & Ground Grid:** Smooth left-drag orbit, scroll zoom, auto-framed from `bounds_local`, resting on a metric world-scale floor grid (`1 m` major / `0.25 m` minor lines).
  - **Live Engineering Overlays:** Toggleable `rapier3d` collider wireframes, attachment socket axes (`muzzle`, `hand_r`, `seat_driver`, `top_torch`), pivot marker, and AABB dimension callouts.
  - **Zero-Waste Dirty Rendering:** Renders into a dedicated offscreen `Rgba8UnormSrgb` texture registered with `egui-wgpu` for the dockable Object Editor panel, skipping re-renders when the turntable camera and archetype state are idle.

#### 3. Multi-Window PIE Surfaces (Simultaneous Visual Multiplayer on One PC)
- All PIE windows share a **single `wgpu::Device`**, `wgpu::Queue`, shader pipeline cache, and GPU mesh/texture residency pool—avoiding duplicated VRAM or PSO recompilation when launching `1 Server + 2–4 Clients`:
  - `winit 0.30`'s event loop manages `BTreeMap<WindowId, PieWindowSurface>`, where each surface pairs a `wgpu::Surface` + dedicated depth/HDR targets with its assigned `WorldInstanceId` (`PieStandalone`, `PieServer`, `PieClient(0..N)`) and `PlayerController` camera.
  - On **Stop PIE**, every secondary `winit` window and its per-window framebuffer textures are dropped immediately while the Main Level Viewport continues uninterrupted.

#### 4. Multi-Pass Agent Vision Offscreen Renderer
When a connected CLI agent issues `sag capture --camera <spec> --passes rgb,depth,semantic_id,navmesh`, `sag-render` schedules an asynchronous offscreen pass (`1024x576` default) without stalling interactive frames:
1. **RGB Pass:** Exact stylized PBR frame as the creator sees it.
2. **Linear Depth Pass:** 8-bit normalized depth map for spatial layout and occlusion verification.
3. **Semantic Entity-ID Pass:** Flat unique color per `EntityId` + JSON legend mapping `#RRGGBB → { entity_id, archetype_id, semantic_name, volume_id }`.
4. **Navmesh / Collision Overlay Pass:** Walkability polygons, `rapier3d` colliders, `PlayerStart` capsules, Informative Volume bounds, and Reviser pins.

## 3. Data Structures & Memory Budget

### Object-Owned Asset Bundle Layout (`objects/<archetype_id>/`)

No centralized asset library or folder tree is needed—each archetype directory is a self-contained unit:
```text
objects/
  courtyard_pillar/
    archetype.ron              # Components, owned asset slots, bounds, sockets, config_refs
    overrides/
      mesh.glb                 # Optional human mesh drop-in (automatically wins over proxy)
      albedo.ktx2              # Optional PBR texture override
      impact.wav               # Optional audio override
  scout_rover/
    archetype.ron              # Pawn(Vehicle) components, wheel/seat sockets, vehicle config_refs
    overrides/
      chassis.glb
```

```ron
ObjectArchetypeManifest(
  schema_version: 2,
  archetype_id: "courtyard_pillar",
  display_name: "Courtyard Pillar",
  semantic_role: Cover,                  // Slate triplanar proxy material
  config_refs: ["destructible_stone"],   // Baked to ConfigHandle(u16) on release
  bounds_local: Aabb(min: (-0.6, 0.0, -0.6), max: (0.6, 4.2, 0.6)),
  pivot: BottomCenter,
  collider: Box(half_extents: (0.6, 2.1, 0.6)),
  assets: OwnedAssetSlots(
    mesh: MeshSlot(
      proxy_recipe: ChamferedBox(bevel: 0.08, grid_scale_m: 1.0),
      override_file: Some("overrides/mesh.glb"),
      budgets: MeshBudget(max_triangles_pc: 4000, max_triangles_mobile: 1200, max_tex_dim: 1024),
    ),
    audio: {
      "impact": AudioSlot(fallback_synth: StoneThud, override_file: Some("overrides/impact.wav")),
    },
  ),
  sockets: [
    SocketDef(name: "top_torch", local_pos: (0.0, 4.2, 0.0), local_rot_deg: (0.0, 0.0, 0.0)),
  ],
)
```

### Shared GPU Context, Multi-Viewport Targets & Instancing
```rust
pub struct SharedGpuContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub pipelines: Arc<ForwardPlusPipelineCache>,
    pub meshes: Arc<RwLock<GpuMeshPool>>,       // Shared across Main, Object Preview & all PIE windows
    pub textures: Arc<RwLock<GpuTexturePool>>,  // Zero VRAM duplication across Multi-Window PIE
}

pub struct PieWindowSurface {
    pub window_id: WindowId,
    pub world_id: WorldInstanceId,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    pub hdr_target: wgpu::TextureView,
    pub depth_target: wgpu::TextureView,
}
```
- **SoA Render Proxy Buffer:** `RenderExtract` packs visible entities per viewport into contiguous GPU instance buffers grouped by `(MaterialPipelineId, MeshHandle)` so hundreds of identical pillars, cover blocks, or enemies submit in **1 instanced draw call** (`draw_indexed_indirect`).
- **2D Orthographic Mode:** Shares the identical `wgpu` backend using a dedicated instanced quad/sprite batcher (`SpriteInstance`: 48 bytes — `transform_2d`, `uv_rect`, `tint`, `z_layer`, `tex_slot`).

### GPU & Asset Memory Ceilings

| Resource Pool | v2 PC Dev (incl. Preview + 4 PIE Wins) | PC Shipping (Min-Spec) | Console | Mobile |
| :--- | :--- | :--- | :--- | :--- |
| **Shared Static & Dynamic Mesh Buffers** | 384 MB *(shared across all windows)* | 256 MB | 768 MB | 96 MB |
| **Shared Texture Streaming Pool (PBR Maps)** | 1,024 MB *(shared across all windows)* | 768 MB | 2,304 MB | 256 MB |
| **Main + Shadow Maps + Framebuffers (HDR/Depth)** | 256 MB | 192 MB | 512 MB | 64 MB |
| **Object Preview & Multi-Window PIE Surfaces (1–4)** | 192 MB *(capped 0.75x secondary scale)* | 0 MB | 0 MB | 0 MB |
| **Forward+ Light Clusters & Uniform Rings** | 64 MB | 64 MB | 128 MB | 32 MB |
| **Parametric Proxy Reserve (Always Resident)** | 32 MB | 16 MB | 16 MB | 16 MB |
| **Offscreen Agent Vision Buffers (Dev Only)** | 64 MB | 0 MB | 0 MB | 0 MB |
| **Total GPU / Asset Ceiling** | **2,016 MB** | **1,296 MB** | **3,728 MB** | **464 MB** |

## 4. Networking & Replication

Rendering is 100% client-local and never replicates pixels or GPU handles over `sag-net`.

- **Compact Archetype & Asset Slot Replication:** Replicated entities transmit only their `ArchetypeId(u32)` hash (4 bytes) rather than file path strings, allowing clients to resolve owned meshes, textures, audio, and sockets instantaneously from local object bundles.
- **Multi-Window PIE Isolation on Shared VRAM:** In Multi-Window PIE (`1 Server + N Clients`), every PIE window renders strictly from its own replicated `PieClient(i)` `WorldInstance` camera and entity visibility list—letting creators visually verify client prediction, lag smoothing, and interest management side-by-side while paying zero duplicated mesh/texture VRAM.
- **Headless Server Strip:** Dedicated servers (`--headless` or `feature = "render"` disabled) parse **only** `bounds_local`, `collider`, and `sockets` from `objects/<archetype_id>/archetype.ron`—skipping all GPU buffers, textures, and shaders (`0 MB` VRAM, boots in `< 50 ms`).

## 5. Performance & Profiling Targets

| Metric | PC High (120 FPS) | PC Base / Console (60 FPS) | Mobile (60 / 30 FPS) |
| :--- | :--- | :--- | :--- |
| **Total GPU Frame Time (Single Viewport)** | `<= 7.0 ms` | `<= 13.5 ms` | `<= 14.0 ms` |
| **Cascaded Shadow Pass** | `<= 1.2 ms` (3 cascades, 2048px) | `<= 2.2 ms` (2–3 cascades) | `<= 2.5 ms` (1–2 cascades, 1024px) |
| **Forward+ Light Cull Compute** | `<= 0.4 ms` (256 lights) | `<= 0.7 ms` (128 lights) | `<= 1.0 ms` (32 lights) |
| **Main PBR Forward+ Pass** | `<= 3.8 ms` | `<= 7.5 ms` | `<= 8.0 ms` |
| **3D Transform Gizmo + Ray-Axis Pick Pass** | `<= 0.25 ms` | `<= 0.45 ms` | N/A (Dev only) |
| **Object Editor Preview Pass (`768x768`, dirty-only)** | `<= 0.8 ms` | `<= 1.5 ms` | N/A (Dev only) |
| **Multi-Window PIE (4 Windows @ `960x540` Shared Device)** | `<= 11.0 ms` (`>= 90 FPS`) | `<= 15.0 ms` (`>= 60 FPS`) | N/A (Dev only) |
| **Post (AgX Tonemap + Bloom + Fog)** | `<= 1.0 ms` | `<= 1.8 ms` | `<= 1.5 ms` |
| **Draw Call Budget (Instanced)** | `<= 3,000` | `<= 2,500` | `<= 400` |
| **Human Art Override Live Hot-Swap** | `< 50 ms` | `< 50 ms` | Cooked offline |
| **GPU Timestamp Telemetry (`sag-prof`)** | Per-pass timing emitted to CLI agent | Same | Same |

## 6. Tooling & Pipeline Integration

### Zero-Content-Browser Human Art Drop-In Workflow

1. **Archetype & Proxy Created First:** When an AI agent builds a level from a Game/Level Direction Prompt or Informative Volume, it creates self-contained object archetypes under `objects/<archetype_id>/archetype.ron` (bounds, role, collider, sockets). Both the Main Level Viewport and Object Editor immediately display crisp **triplanar greybox proxies**.
2. **Direct Object-Level Art Replacement:** The creator selects any object in the Main Level Viewport → clicks **Open Object Editor** → drags or picks a replacement `.glb`, `.ktx2`, or `.wav` directly onto the object's owned asset slot (or drops it straight into `objects/<archetype_id>/overrides/`). No folder hunting, no Content Browser, no code edits.
3. **Automated Contract Validation:** `sag-assets` watches `objects/*/overrides/`, imports on a background thread, and validates:
   - **Bounding Box Deviation:** Warns if imported AABB diverges `> 15%` from `bounds_local`.
   - **Pivot Alignment:** Checks `BottomCenter` / `Center` convention.
   - **Required Sockets:** Verifies glTF empty nodes match every required `SocketDef` (`top_torch`, `muzzle`, `seat_driver`, `hand_r`).
   - **Triangle & Texture Budgets:** Flags meshes or textures exceeding target platform ceilings.
4. **Live Swap Across Preview & World:** Valid overrides hot-swap into the **Object Editor Preview Viewport** and every matching instance in the **Main Level Viewport** in `< 50 ms`. If a warning fires, the Object Editor displays three one-click choices: **Auto-Fit Scale to Archetype**, **Use Raw Bounds & Post Board Update (notifies connected CLI agent to re-bake colliders/navmesh)**, or **Revert to Proxy**.
5. **Standalone Distribution Bundling & Shipping Asset Cooker (`dist/Sagittarius/` & `sag build`):**
   - **Standalone Creator Bundle (`dist/Sagittarius/`):** Packages `Sagittarius.exe` (`windows_subsystem = "windows"`), `sag.exe`, bundled starter projects, and prebuilt `.wasm` plugins so creators launch and connect their CLI agent immediately with zero Rust toolchain setup.
   - **Shipping Asset Cooker (`sag build`):** Compiles winning sources per archetype (`HumanOverride > AiPlaceholder > ProceduralProxy`) into platform-optimal binary packs: **BC7** (PC/Console) or **ASTC** (Mobile) textures, **meshopt** vertex-cache/quantized meshes with auto-LODs, and **Opus** audio.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Multi-Window PIE Swapchain Lost / Resize / Minimize (`SurfaceError::Lost`)** | **High** | Each `PieWindowSurface` handles `Lost | Outdated` reconfiguration independently on its own `wgpu::Surface` without resetting the shared `wgpu::Device` or interrupting sibling PIE windows; minimized windows skip GPU submission cleanly. |
| **2** | **VRAM Pressure With 4 Simultaneous Multi-Window PIE Framebuffers** | **High** | Mesh and texture pools are 100% shared across all windows (`0` duplicate asset VRAM); secondary PIE client surfaces default to `960x540` (`0.75x` scale) and share a unified shadow-atlas pool to stay strictly within the `2 GB` dev ceiling. |
| **3** | **3D Transform Gizmo Obscured by Geometry or Unclickable at Distance** | **Medium** | Gizmo renders in a dedicated post-scene depth-cleared overlay pass (with subtle occluded silhouette alpha) and auto-scales inversely with camera distance; analytical ray-axis picking runs prior to scene `R32Uint` picking. |
| **4** | **Corrupt or Unsupported `.glb` Dropped Into `objects/<id>/overrides/`** | **Medium** | Import & parsing execute on isolated background worker threads; failures leave the active Parametric Proxy untouched and surface a clean diagnostic banner inside the Object Editor. |
| **5** | **Human Art Overrides Breaking Collision / NavMesh Silhouettes** | **High** | Gameplay collision remains locked to the archetype's canonical `collider` until approved; the Validator lets the creator post a one-click update to the Engine Message Board so the connected CLI agent re-bakes colliders/navmesh. |
| **6** | **Shader Stutter (PSO Compilation Hitching) on First Draw** | **High** | Stylized PBR Forward+ uses a bounded uber-shader permutation set (opaque, alpha-cutout, transparent, proxy-triplanar, gizmo, 2D-sprite) pre-warmed once on the shared `wgpu::Device` at boot. |
| **7** | **Missing Art Override in Shipping Build** | **Medium** | `sag build --release` supports `--strict-no-proxies` (fails CI if any shipping archetype still uses a greybox proxy) or allows intentional stylized proxies via per-archetype manifest flags. |
| **8** | **Agent Vision Captures Stalling Interactive Playtesting** | **Low** | Vision captures execute asynchronously on a low-priority offscreen command buffer capped at `<= 2 captures/sec` during active human playtesting. |
