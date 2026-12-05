# [TDD-001] Sagittarius Engine

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-001` |
| **Status** | Approved |
| **Version** | v2.1 |
| **Author** | Anthony Travis |
| **Project / Module** | Sagittarius Engine / Core |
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

**Project SA** (*Sagittarius A\**, where the engine name comes from) is an uncompromised, extreme-scale modern game engine designed so creators require **zero coding knowledge**—while keeping **100% real, clean, human-editable Rust code** underneath every system.

Traditional game engines (Unity, Unreal, Godot) retrofitted with external MCP wrappers still saddle both humans and AI agents with decades of legacy editor friction: multi-second domain reloads, sprawling Content Browsers, opaque binary prefabs, cluttered 50-field component inspectors, single-server scale bottlenecks, and non-deterministic play-in-editor loops. **Sagittarius Engine v2.0** removes that friction from the ground up while scaling cleanly from nimble single-arena prototypes to **`100,000–1,000,000+` entity open worlds and `1,000+` player seamless server-meshed universes**. A creator opens `Sagittarius.exe`, clicks **Open Engine for Connect**, attaches their preferred CLI coding agent (Antigravity, Claude Code, Codex, or a local CLI agent), directs the world through a clean modern viewport and shared **Engine Message Board**, refines object archetypes in an isolated **Object Editor Preview Viewport**, and playtests instantly in true isolated **Play-In-Editor (PIE)**—including multi-window multiplayer and multi-node server-mesh simulation.

### Core Design Pillars (v2.0)

1. **Zero Coding Required, 100% Real Rust Underneath** — Creators express game rules, level layouts, and component changes visually and in plain English; connected CLI coding agents author clean, idiomatic, git-friendly Rust plugins, declarative bytecode blueprints, and deterministic RON manifests that any human engineer can inspect or edit directly.
2. **Open Engine for Connect & Append-Only Shared Engine Message Board** — Zero brittle API-key chatboxes or cloud HTTP clients inside the engine. Creators click **Open Engine for Connect** in `Sagittarius.exe` to expose an authenticated loopback IPC session (`127.0.0.1:0` in `.sag_cache/daemon.json` with `90s` renewable CLI session leases and `.sag_cache/editor.lock` split-brain protection). Human intent and agent execution synchronize through the immutable append-only **Engine Message Board** (`.sag/board.jsonl` + live IPC stream + dockable panel).
3. **Viewport-First Workspace (`>= 75%` Clear Area) + Summonable Pro Docks (Zero Content Browser)** — `Sagittarius.exe` presents an unobstructed 3D viewport backed by `egui_dock` with **no traditional Content Browser or folder tree**. Clicking an object reveals brief, mild identity only; explicit **Transform Mode** (`W`/`E`/`R`, while fly-camera `W/A/S/D/E/Q` is gated behind `RMB`) activates an interactive **3D Viewport Gizmo** plus a transient `Location / Rotation / Scale` panel. Power users working at `100k–1M+` scale summon opt-in **Pro Docks** (`Ctrl+K` visual semantic palette, virtualized `show_rows` 1M-entity scene filter, `256m` World Cell streaming minimap, Server-Mesh zone visualizer, and terrain/foliage brushes).
4. **Isolated Object Editor Preview Viewport & Two-Layer CAS Assets** — Every game object owns its logical bundle under `objects/<archetype_id>/` (`ObjectArchetypeId(u64)`) and opens on a dedicated studio-lit 3D preview stage (`<= 1024x1024`, `768x768` nominal, dirty-only). Underneath, `sag-assets` deduplicates cooked meshes (`.sagmesh` `28 B/vtx` MikkTSpace + 4 `meshopt` LODs), KTX2 PBR textures (`.sagtex` `BC7`/`BC5`/`ASTC`), skeletons, and Opus audio in a content-addressed `BLAKE3` (`AssetId(u128)`) pool with zero duplicate disk or VRAM cost.
5. **Multi-Scale `256m` Cell-Relative Worlds & Pluggable Persistence** — Seamless open worlds scale beyond `16,000+ km` without 32-bit float jitter using **`256m` Cell-Relative Coordinates (`WorldPos { cell: IVec3, local: Vec3 }`)** paired with Camera-Relative (`RTE`) GPU rendering, asynchronous `WorldCell` + HLOD streaming, and a pluggable **`WorldPersistenceBackend`** (`.sag_state/` embedded cell-delta WAL + async MMO database adapter).
6. **True CoW PIE, Classic Gameplay Framework & Dual-Plugin Multiplayer** — Non-retained Copy-on-Write PIE world forks (`<= 0.5 ms` ECS/static-BVH fork, `< 15 ms` single-window PIE, `<= 150 ms` 4-window MP PIE) uphold first-class **`GameModeRules`**, **`PlayerStart`**, **`PlayerController`**, **`Pawn`**, and **`Possess`/`Unpossess`**. Core `sag-net` (`NetTopologyDriver`) powers two specialized server plugins: **`sag-net-standard`** (2–250p authoritative single-server & opt-in 2–8p deterministic lockstep) and **`sag-net-mesh`** (1,000+ player Star Citizen–style seamless dynamic server meshing via persistent `sag-gateway` edge sessions, `256m` cell clustering, `64m` hot-cell splitting, nested object-container authority, and `256m` boundary ghost halos).
7. **GPU-Driven Clustered Forward+ PBR, Voxel-Nanite Foliage & Esoterica-Grade Runtime Pillars** — `sag-render` runs **2-Phase GPU Hi-Z Occlusion Culling + `multi_draw_indexed_indirect`** (Bindless `TEXTURE_BINDING_ARRAY` with automatic portable `Texture2DArray`/batched fallback for WARP/CI/Mobile), **UE5.6 Witcher-4-inspired Voxel-Nanite Distant Foliage/Trees** (hierarchical `4x4x4`/`8x8x8` micro-voxel `VoxelBrickCluster` DAGs with **6-Byte SGGX symmetric microflake aggregate shading**, stochastic phase-jittered LOD crossfade, wind sway, and volumetric self-shadowing), Infinite Reverse-Z, **`16x9x24` 3D Froxel Forward+**, `4096x4096–8192x8192` Shadow Atlas CSM, Hillaire Sky/Atmosphere/Volumetric Fog/IBL, and `GTAO -> TAA -> Dual-Kawase Bloom -> AgX`, unified with **`TDD-007`**'s GPU Clipmap Terrain (`sag-terrain`), **Bobby Anguelov Esoterica-inspired** data-oriented `PoseTaskQueue` Skeletal Animation & procedural wildlife locomotion (`sag-anim`), `kira` 3D Spatial Audio (`sag-audio`), GPU Compute VFX (`sag-vfx`), and Shipping Runtime HUD (`sag-ui`).
8. **3-Tier Hybrid Gameplay Runtime & `ConfigHandle(u16)` Release Baking** — Combines Tier-1 flat bytecode RON Blueprints (`sag-blueprints`), Tier-2 `wasm32-unknown-unknown` sandboxes on **Wasmtime `>= 29`** with the zero-encode **`SagColumnView` 16 KiB Chunk Window ABI** (plus opt-in `NativeDylib`), and Tier-3 static-linked native Rust in shipping builds—backed by `.rodata` `BakedConfigTable` (`ConfigHandle(u16)`) tuning tables with `human_tuned` locks and opt-in PC mod overlays.

### Locked Architectural Decisions (v2.0)

| Decision Area | Locked v2.0 Specification | Deep-Dive TDD |
| :--- | :--- | :--- |
| **Product Distribution & Build Cooker** | Native GUI Studio (`Sagittarius.exe`, `windows_subsystem = "windows"`, `%APPDATA%/SagittariusEngine/recent_projects.json` & `dock_layout.ron`), headless `sag-server` / `sag-gateway`, and standalone `sag.exe` CLI with `sag build --release` external project AOT + `.sagpak` CAS cooker | `TDD-001`, `TDD-002`, `TDD-003` |
| **Agent Connection & Collaboration** | **Open Engine for Connect** (`BusRequest.auth` token, `90s` renewable CLI leases, `.sag_cache/editor.lock` split-brain guard) + immutable append-only `.sag/board.jsonl` (`BoardAck` & `VerificationReport`) + wait-free `ArcSwap<PublishedWorldView>` & `memmap2` SHM slab | `TDD-002` |
| **Viewport UX & Summonable Pro Docks** | `>= 75%` clear viewport default (`egui_dock`), zero Content Browser, mild identity chip, `RMB` fly-cam + `W/E/R/Q` 3D Gizmos (`EulerRot::YXZ` `[yaw, pitch, roll]` deg), 256-step `O(delta)` `UndoStack`, plus Summonable Pro Docks (`Ctrl+K` palette, virtualized 1M-entity filter, Cell Minimap, Mesh Zone Visualizer) | `TDD-003` |
| **Dynamic SoA ECS, Coordinates & Physics** | Immutable `EntityId(u64)`, up to `65,535` dynamic `Pod` components in 64B-aligned CoW `ChunkPage`s, `ObjectArchetypeId(u64)` vs `EcsTableId(u32)`, **`256m` Cell-Relative `WorldPos`**, `WorldPersistenceBackend`, and pure-Rust `rapier3d` behind **`PhysicsBackend`** (`SharedStaticPhysics` + incremental dynamic islands + swept KCC) | `TDD-004` |
| **3-Tier Scripting & Config Baking** | Flat bytecode `BlueprintVm` (v2 RON) + **`wasm32-unknown-unknown` on Wasmtime `>= 29`** (fuel + 50 ms epoch watchdog, zero-encode `SagColumnView` ABI) + Static Native AOT shipping + `.rodata` `ConfigHandle(u16)` `BakedConfigTable` | `TDD-004` |
| **GPU-Driven Renderer & CAS Assets** | Two-layer `objects/<id>/` UX over `BLAKE3` CAS pool (`.sagmesh` MikkTSpace/`meshopt` LODs, `.sagtex` KTX2 `BC7`/`BC5`/`ASTC` mip-streamer) + `SharedGpuContext` `RenderGraph` (`RhiDevice`, 2-phase Hi-Z + `multi_draw_indexed_indirect`, Bindless, `16x9x24` Froxel Forward+, Shadow Atlas CSM, Sky/IBL, `GTAO -> TAA -> Bloom -> AgX`) | `TDD-005` |
| **Dual-Plugin Multiplayer & Server Meshing** | Core `sag-net` Replication Layer (`NetEntityId(u64)`, 16B `PacketHeader`, QUIC RFC 9221 datagrams/streams, `PredictionIsland`, `HitboxHistoryRing`) + **`sag-net-standard`** (`2–250p` single-server & `2–8p` Lockstep) + **`sag-net-mesh`** (`1,000+p` dynamic server meshing via `sag-gateway`, `256m`/`64m` cell authority, `256m` Ghost Halo) | `TDD-006` |
| **Large-World Runtime Pillars** | GPU Clipmap Terrain & Voxel-Nanite SGGX Foliage (`sag-terrain`), Esoterica-inspired `PoseTaskQueue`/`SyncTrack` Skeletal Animation, Dual-Quat/`3x4` Skinning & Procedural Creature Gaits (`sag-anim`), `kira` 3D Spatial Audio (`sag-audio`), Deterministic GPU/Instanced VFX (`sag-vfx`), and Zero-Editor-Dep Shipping Runtime HUD (`sag-ui`) | `TDD-005`, `TDD-007` |

### v1 Prototype to v2.0 Large-Scale Realignment Delta Table

| Capability Area | v1 Prototype Baseline (14 Crates) | v2.0 Realignment Status | v2.0 Approved Target Architecture |
| :--- | :--- | :--- | :--- |
| **Kernel, Scheduler & Clock (`sag-kernel`)** | Single-threaded loop, `f32` clock, fixed panicking `FrameArena`, unexecuted `TickDag` | **Upgraded to Parallel Core** | Global `crossbeam-deque` `JobPool` shared across PIE worlds, `ComponentId(u16)` bitset DAG, deterministic `CommandBuffer` merge, `u64` ns `FixedClock` w/ `ppm_adjust`, `ChunkSlabAllocator`, paged `FrameArena`, `libm`, 256-tick `prof` histogram |
| **ECS, Coordinates & Physics (`sag-world`)** | Hardcoded 7+1 components, flat `f32` coords, full Rapier rebuild on spawn/despawn | **Rebuilt for 1M+ Scale** | `65,535` dynamic `Pod` components, write-only deferred CoW `ChunkColMut`, `PagedSparseSet`, `256m` `WorldPos` + `WorldCell` streaming, `WorldPersistenceBackend`, `PhysicsBackend` (`SharedStaticPhysics` + incremental dynamic islands + swept KCC) |
| **Hybrid Plugin & Blueprint Runtime** | Dash-hardcoded `EntityBatchRow`, Wasmtime 27 (`/GS` `0xc0000409` crash), AST-cloning Blueprints | **Hardened & Generalized** | Stateless `SagPlugin`, Wasmtime `>= 29` fuel + epoch watchdog, generic `SagColumnView` 16 KiB window ABI on `wasm32-unknown-unknown`, auto MSVC linker discovery, flat bytecode `BlueprintVm` v2 |
| **Control Bus & AI Surface (`sag-bus`, `sag-cli`)** | In-engine `ureq` HTTP LLM chat + 7 v1 CLI commands + coarse `RwLock` | **Purged & Rebuilt Lock-Free** | `ureq`/LLM chat deleted; Open-for-Connect token/`90s` leases, `.sag_cache/editor.lock`, immutable `.sag/board.jsonl`, `ArcSwap<PublishedWorldView>`, `memmap2` SHM slab, 22 `BusOp`s, 16 CLI verb families + `--instance` |
| **Viewport UX & Object Editing (`sag-director`)** | Floating windows, always-on sliders, `O(N)` UI scans, continuous sim in Designer mode | **Rebuilt for v2.0** | `egui_dock` (`>= 75%` viewport), mild identity chip, `RMB` fly-cam + `W/E/R/Q` 3D Gizmos, dirty-only Object Editor Preview, `Smart / Objects / Volumes` 3-tier async picker, `UndoStack`, Summonable Pro Docks |
| **Assets & Renderer (`sag-assets`, `sag-render`)** | v1 `assets/slots.ron`, geometry-only glTF, 32-light loop, per-frame `R32Uint` + `Maintain::Wait` | **Upgraded to GPU-Driven** | `objects/<id>/` over `BLAKE3` CAS (`.sagmesh` MikkTSpace/LODs, `.sagtex` KTX2 mip-stream), `SharedGpuContext` `RenderGraph`, 2-phase Hi-Z + `multi_draw_indexed_indirect`, Bindless, `16x9x24` Froxel Forward+, Shadow Atlas CSM, Sky/IBL, `GTAO -> TAA -> Bloom -> AgX` |
| **Large-World Runtime Pillars (`TDD-007`)** | Absent (`kira` unimplemented, no terrain, skinning, VFX, or shipping HUD) | **New First-Class Crates** | `sag-terrain` (clipmaps + GPU foliage), `sag-anim` (glTF skinning + state machines), `sag-audio` (`kira` 3D DSP + Multi-PIE focus mute), `sag-vfx` (GPU compute particles), `sag-ui` (shipping HUD) |
| **PIE & Multiplayer (`sag-net*`)** | In-place live world playtest toggle; zero networking crates | **New Dual-Plugin Net Stack** | CoW `WorldManager` PIE (`1..4` windows w/ `Mailbox` unfocused swapchains), `GameModeRules`/`PlayerStart`/`PlayerController`/`Pawn`/`Possess`, `sag-net` + `sag-net-standard` (`2–250p`) + `sag-net-mesh` (`1,000+p` dynamic server meshing) |

### Delivery Phases

| Phase | Target Scope | Key Deliverables |
| :--- | :--- | :--- |
| **Phase 1 (v1 Core — Baseline Committed)** | 14-Crate Prototype Baseline | Initial CoW SoA prototype, procedural proxies, loopback JSON-RPC scaffolding, standalone `Sagittarius.exe` + `sag.exe` committed to Git |
| **Phase 2 (Spec Sync, Dynamic ECS, Connect & Local PIE)** | PC • Foundation, Collaboration & True PIE | **Phase 2A:** Approved `TDD-001`..`TDD-007` (`0` drift). **Phase 2B:** `JobPool`, `u64` ns clock, `BakedConfigTable`, dynamic `ChunkPage`s, `PhysicsBackend` (`SharedStaticPhysics`), `WorldCell`, Wasmtime `>= 29` `SagColumnView`, bytecode `BlueprintVm`. **Phase 2C:** Connect gate + `.sag/board.jsonl`, `ArcSwap`, CAS `sag-assets`, `sag-audio`, CoW PIE + Gameplay Framework, `egui_dock` `sag-director` + Pro Docks |
| **Phase 3 (GPU-Driven Clustered PBR, Voxel-Nanite & Large-World Pillars)** | PC & Headless Linux/Win • Extreme Scale | `SharedGpuContext` `RenderGraph`, 2-phase GPU Hi-Z + indirect culling (Bindless + portable fallback), Voxel-Nanite `4x4x4`/`8x8x8` SGGX distant tree clusters, `16x9x24` Froxel Forward+, `4096^2` Shadow Atlas CSM, Hillaire Sky + Volumetric Fog + IBL, `GTAO -> TAA -> Bloom -> AgX`, `8 MB/f` KTX2 mip-streamer, `256m` `WorldCell` + HLOD vista handoff, and `TDD-007` (`sag-terrain`, Esoterica-style `sag-anim`, `sag-vfx`, `sag-ui`) |
| **Phase 4 (Multiplayer, Server Meshing, Mobile/Consoles & Cooker)** | PC, Dedicated Cluster, Mobile & Consoles | `sag-net` + `sag-net-standard` (`2–250p`) + `sag-net-mesh` (`1,000+p` + `sag-gateway` + `WorldPersistenceBackend`), 4-Window Multi-PIE, `SimNetBus` CI gate, Tier-2 Mobile (`iOS`/`Android`) & Console RHI/Socket backends (**PS5 `AGC`, Xbox `GDK/DX12`, Nintendo Switch `NVN`**), and standalone `sag build --release` AOT + `.sagpak` cooker |

## 2. System Architecture & Ownership

### Core Technical Stack

- **Core Language & Determinism:** Rust (`2021` edition, memory-safe, zero-cost abstractions, simulation crates restricted from `HashMap`/`SystemTime`/`thread_rng` via Clippy lints and standardized on pure-Rust `libm` transcendental math for bit-identical Windows/Linux/macOS/WASM simulation).
- **Distribution Binaries:**
  - `Sagittarius.exe` (`sag-app` GUI Studio, `windows_subsystem = "windows"`, Startup Project Launcher, user-local state in `%APPDATA%/SagittariusEngine/recent_projects.json` & `dock_layout.ron`) + `sag-app` CLI runner.
  - `sag.exe` (`sag-cli`, 16 verb families + `--instance` router + `sag build` standalone release cooker).
  - `sag-server` (stripped `< 64 MB` headless dedicated server hosting `sag-net-standard` or `sag-net-mesh` worker role) & `sag-gateway` (stateless QUIC client edge router + replication aggregator for `sag-net-mesh` clusters).
- **Engine Trait Boundaries:**
  - **`PhysicsBackend`** (`sag-world`): Wraps pure-Rust `rapier3d` (`enhanced-determinism`, zero-copy `Arc<SharedStaticPhysics>`, incremental dynamic islands, terrain heightfields, swept `KinematicCharacterController`) cleanly so alternative solvers can plug in without gameplay edits.
  - **`WorldPersistenceBackend`** (`sag-world`): Pluggable `.sag_state/` embedded cell-delta WAL (`EmbeddedWalPersistence`) and async distributed MMO database adapter (`AsyncClusterPersistence`).
  - **`RhiDevice` & `RenderGraph`** (`sag-render`): Wraps `wgpu 23` (`DX12`, `Vulkan`, `Metal` Bindless + Indirect on Tier-1 PC; `Texture2DArray` fallback on Mobile; Phase 4 Console backends **PS5 `AGC`, Xbox `GDK/DX12`, Switch `NVN`**).
  - **`AudioBackend`** (`sag-audio`): Wraps `kira` 3D spatial DSP (`KiraAudioBackend` for client/PIE, `NullAudioBackend` for headless servers).
  - **`NetTopologyDriver` & `NetTransport`** (`sag-net`): Decouples replication and Gameplay Framework authority across `sag-net-standard` and `sag-net-mesh` over QUIC (`quinn` RFC 9221 datagrams + streams), encrypted UDP (`ChaCha20-Poly1305`), Multi-PIE Loopback, and virtual-clock `SimNetBus`.

### Layered Workspace Crate Architecture

```mermaid
flowchart TD
  subgraph L0["Layer 0: Deterministic Kernel & Proc-Macros"]
    Kernel["sag-kernel (JobPool, ChunkSlab, FrameArena, FixedClock ns, libm, ChaCha8, prof)"]
    Macros["sag-sdk-macros (sag_component, sag_config, sag_system, sag_plugin, quantize)"]
  end

  subgraph L1["Layer 1: Configs, SDK ABI & CAS Asset Contracts"]
    Config["sag-config (ConfigStore, ConfigHandle u16 BakedConfigTable, Mod Layer)"]
    Sdk["sag-sdk (Pod Traits, SagColumnView 16KiB ABI, InputFrame, PawnInputState)"]
    Assets["sag-assets (OwnedAssetSlots, SocketTransform, BLAKE3 CAS, KTX2 and meshopt Cooker)"]
  end

  subgraph L2["Layer 2: Dynamic ECS, Physics, Scripting & Audio/Anim"]
    World["sag-world (Dynamic SoA ChunkPages, CoW WorldManager, Gameplay Framework, PhysicsBackend, WorldCell, Persistence)"]
    BP["sag-blueprints (Schema v2 Validator, Flat Bytecode VM)"]
    Plugins["sag-plugins (Wasmtime 29+ Epoch and Fuel, SagColumnView, NativeDylib, StaticNative)"]
    Anim["sag-anim (glTF Skeletons, Blend Trees, State Machines, Root Motion, Bone Sockets)"]
    Audio["sag-audio (AudioBackend Trait, Kira 3D Spatial DSP, Multi-PIE Focus Mute)"]
  end

  subgraph L3["Layer 3: GPU Renderer, World Pillars, Networking & Control Bus"]
    Render["sag-render (SharedGpuContext, RhiDevice, RenderGraph, Hi-Z Indirect, Bindless, Froxel Forward+, Post)"]
    Terrain["sag-terrain (GPU Geometry Clipmaps, Triplanar Splatting, GPU Indirect Foliage Scatter)"]
    Vfx["sag-vfx (GPU Compute Particle and Ribbon Pools, Froxel Lit, Depth Collisions)"]
    Ui["sag-ui (Zero-Editor-Dep Shipping HUD, Responsive Flex/Anchor, SDF Text, World Markers)"]
    Net["sag-net + sag-net-standard + sag-net-mesh (Replication Layer, 2-250p MP, 1000+p Server Meshing)"]
    Bus["sag-bus + sag-cli (Connect Lease Gate, .sag/board.jsonl, ArcSwap View, SHM Slab, 16 CLI Verbs)"]
  end

  subgraph L4["Layer 4: Studio Workspace & Shipping Binaries"]
    Director["sag-director (egui_dock, Mild Identity, 3D Gizmos, Object Preview, Pro Docks, UndoStack, PIE UI)"]
    App["sag-app (Sagittarius.exe Studio & Genre-Agnostic Shipping Client Host)"]
    Server["sag-server & sag-gateway (Headless Standard/Mesh Worker & Persistent QUIC Edge Gateway)"]
  end

  Macros --> Sdk
  Kernel --> Config
  Kernel --> Sdk
  Kernel --> Assets
  Config --> World
  Sdk --> World
  Assets --> World
  World --> BP
  World --> Plugins
  World --> Anim
  Assets --> Anim
  World --> Audio
  Assets --> Audio
  World --> Render
  Assets --> Render
  Anim --> Render
  Render --> Terrain
  World --> Terrain
  Render --> Vfx
  Render --> Ui
  World --> Ui
  World --> Net
  Anim --> Net
  World --> Bus
  BP --> Bus
  Plugins --> Bus
  Render --> Director
  Bus --> Director
  Terrain --> Director
  Director --> App
  Render --> App
  Terrain --> App
  Vfx --> App
  Ui --> App
  Audio --> App
  Net --> App
  World --> Server
  Net --> Server
  BP --> Server
  Plugins --> Server
```

### Complete Subsystem Ownership Matrix & TDD Map

| Crate / Binary | Primary Responsibility | Owned By Spec |
| :--- | :--- | :--- |
| `sag-kernel` *(incl. `sag-kernel::prof`)* | Global `crossbeam-deque` work-stealing `JobPool` (shared across all PIE worlds), `ComponentId(u16)` bitset DAG & deterministic `CommandBuffer` merge, 64B-aligned `ChunkSlabAllocator`, non-panicking paged `FrameArena`, `u64` ns `FixedClock` w/ `ppm_adjust`, `libm` math, `DeterministicRng`, and 256-tick rolling `p50/p95/p99` profiler + crash flight recorder | `TDD-001`, `TDD-004` |
| `sag-config` | Schema-validated `configs/*.ron` store, `human_tuned` lock guards, `250 ms` debounced atomic saves, `ConfigHandle(u16)` `BakedConfigTable` (`.rodata` release bake), and opt-in PC mod overlay | `TDD-001`, `TDD-004` |
| `sag-sdk` & `sag-sdk-macros` | `#[sag_component]`, `#[sag_config]`, `#[sag_system]`, `#[sag_plugin]`, `#[range]`, `#[quantize]`, `#[renamed_from]` proc-macros, `Pod` contracts, zero-encode `SagColumnView` ABI, 24B `InputFrame`, and `PawnInputState` | `TDD-004`, `TDD-006` |
| `sag-world` | Immutable `EntityId(u64)`, dynamic `ComponentId(u16)` CoW `ChunkPage`s, `PagedSparseSet`, `ObjectArchetypeId(u64)` vs `EcsTableId(u32)`, `WorldManager` CoW PIE isolation, Classic Gameplay Framework (`GameModeRules`, `PlayerStart`, `PlayerController`, `Pawn`, `Possess`), `256m` `WorldPos` & `WorldCell` streaming, `PhysicsBackend` (`rapier3d` + `SharedStaticPhysics` + KCC), tiled `NavMesh`, and `WorldPersistenceBackend` | `TDD-004` |
| `sag-blueprints` | Tier-1 `schema_version: 2` RON validator (auto-migrating v1) and flat `Vec<BpInstruction>` bytecode VM with ECS-backed `BpEntityRuntime` | `TDD-002`, `TDD-004` |
| `sag-plugins` | Stateless `SagPlugin` host, Wasmtime `>= 29` (`wasm32-unknown-unknown`, deterministic fuel + 50 ms cooperative epoch watchdog), `SagColumnView` 16 KiB window, MSVC `vswhere` linker discovery, `NativeDylib`, and `StaticNative` AOT link | `TDD-004` |
| `sag-bus` & `sag-cli` (`sag.exe`) | Authenticated Open-for-Connect gate (`90s` CLI leases), `.sag_cache/editor.lock`, immutable `.sag/board.jsonl` (`BoardAck`, `VerificationReport`), wait-free `ArcSwap<PublishedWorldView>`, `memmap2` SHM slab, 22 `BusOp`s, 16 CLI verb families (`--instance`), and `sag build` cooker | `TDD-002` |
| `sag-director` | `egui_dock` viewport-first workspace (`>= 75%` clear area), Open-for-Connect UI, Message Board dock, mild identity chip, `RMB` fly-cam + `W/E/R/Q` 3D Gizmos, dirty-only Object Editor Preview, 256-step `UndoStack`, 3-tier async picker, Multi-PIE toolbar, and Summonable Pro Docks | `TDD-003` |
| `sag-assets` & `sag-render` | Two-layer `objects/<id>/` UX over `BLAKE3` CAS pool (`.sagmesh`, `.sagtex` KTX2 mip-streaming), `SharedGpuContext`, `RhiDevice`, `RenderGraph` w/ transient aliasing, Camera-Relative Reverse-Z, 2-phase Hi-Z + `multi_draw_indexed_indirect`, Bindless, `16x9x24` Froxel Forward+, Shadow Atlas CSM/VSM, Sky/IBL, `GTAO -> TAA -> Bloom -> AgX`, `Mailbox` PIE swapchains | `TDD-005` |
| `sag-net`, `sag-net-standard` & `sag-net-mesh` | Core Replication Layer (`NetEntityId(u64)`, 16B `PacketHeader`, QUIC datagrams/streams, `CellRelativeTransform`, `PredictionIsland`, `HitboxHistoryRing`), `sag-net-standard` (`2–250p` single-server & `2–8p` Lockstep), and `sag-net-mesh` (`1,000+p` dynamic server meshing, `256m`/`64m` cell authority, `256m` Ghost Halo) | `TDD-006` |
| `sag-terrain`, `sag-anim`, `sag-audio`, `sag-vfx` & `sag-ui` | GPU Clipmap Terrain, 4–8 Layer Height-Blended Splatmaps & Voxel-Nanite Foliage Scatter (`sag-terrain`), Esoterica-style `PoseTaskQueue`/`PoseBuffer`/`SyncTrack` Skeletal Anim, 2-Bone/Look-At IK, Dual-Quat/`3x4` Skinning & Procedural Creature Locomotion (`sag-anim`), `kira` 3D Spatial Audio (`sag-audio`), GPU Compute/Instanced VFX (`sag-vfx`), and Zero-Editor-Dep Shipping Runtime HUD (`sag-ui`) | `TDD-007` |
| `sag-app`, `sag-server` & `sag-gateway` | Genre-agnostic `Sagittarius.exe` GUI Studio + `sag-app` client runner (sim paused in `ViewportBrowse`), stripped `< 64 MB` headless `sag-server` binary, and persistent QUIC edge `sag-gateway` binary | `TDD-001`, `TDD-006` |

### Pipelined Frame & Deterministic 8-Stage Parallel Tick DAG

CPU Simulation Tick `T+1` executes on `sag_kernel::JobPool` concurrently with Render Thread + GPU Frame `T`. In `EditorAuthored` browse mode, Stages `2..5` are paused so the authored scene never drifts:

| Order | Tick Group | Cadence | Ownership, Network Split & Parallelism |
| :--- | :--- | :--- | :--- |
| **1** | `BusAndNetIngest` | Per Frame / Pre-Tick | Drains pre-verified `sag-bus` `CommitTicket`s (`<= 0.25 ms`), async `WorldCell`/CAS ready tickets, and **`NetTransport` ingress**: Server buffers client `InputFrame`s + intra-mesh handoffs; Client applies reliable spawns/handoffs and runs scoped **`PredictionIsland` rollback/replay (`< 0.15 ms`)** *before* advancing Tick `T+1` |
| **2** | `FixedSimPre` | Fixed (`60 Hz`) | Advances `u64` nanosecond `FixedClock` (`16,666,667 ns` w/ `±2%` `ppm_adjust`), copies `GlobalTransform -> PrevGlobalTransform`, processes `GameModeRules` & deterministic `Possess`/`Unpossess` (`possession_seq += 1`), and routes validated 24B `InputFrame`s into per-pawn `PawnInputState` |
| **3** | `FixedSimBlueprints` | Fixed (`60 Hz`) | Executes Tier-1 flat `Vec<BpInstruction>` bytecode VM across parallel SoA chunks (`par_for_each_chunk`) into thread-local `DeferredCommandBuffer`s, merged deterministically |
| **4** | `FixedSimPlugins` | Fixed (`60 Hz`) | Executes Tier-2/3 systems (`StaticNative`, `NativeDylib`, or `wasm32-unknown-unknown` `SagColumnView` 16 KiB window) in parallel batches scheduled by `ComponentId(u16)` read/write bitsets; merges `CommandBuffer`s by `(system_idx, chunk_key, row_idx)` |
| **5** | `FixedSimPhysics` | Fixed (`60 Hz`) | Steps `PhysicsBackend` (`rapier3d` parallel dynamic islands + zero-copy `Arc<SharedStaticPhysics>` + `sag-terrain` heightfield tiles + swept `KinematicCharacterController`), updates 2-level `SpatialGrid` & `HitboxHistoryRing` |
| **6** | `HierarchyAndAnimSync` | Post-Sim | Dirty-driven parallel depth-bucketed `LocalTransform -> GlobalTransform` sweep (`Changed<LocalTransform>`), resolves `ParentSocket(SocketHash)` (`Quat`), and executes `sag-anim`'s Esoterica-style bytecode `AnimGraphDef` -> deferred `PoseTaskQueue` over `FrameArena` `PoseBuffer`s (`SyncTrack` stride sync, 2-bone/look-at IK, procedural wildlife gaits, and bone sockets) |
| **7** | `ReplicationAndObs` | Fixed / Post-Sim | Commits O(1) CoW `WorldSnapshot`, runs parallel per-client 4-ring AOI (`sag-net-standard`) or `MeshReplicationGraph` + `256m` Ghost Halo (`sag-net-mesh`) delta encode & packet flush, appends `WorldPersistenceBackend` cell-delta WAL, publishes wait-free `ArcSwap<PublishedWorldView>`, and records `sag-kernel::prof` |
| **8** | `RenderAndAudioExtract` | Uncapped (`< 1.0 ms`) | Scatters dirty instances in Camera-Relative (`RTE`) `f32` (`lerp/slerp(prev, curr, alpha)` + exponential `VisualSmoothingTable`) into double-buffered `RenderWorld` (`sag-render`, `sag-terrain`, `sag-vfx`, `sag-ui`) and submits 3D spatial voices to `sag-audio` (focused-window-only gain in Multi-PIE) |

### End-to-End Closed-Loop Iteration Flow

```mermaid
sequenceDiagram
  participant Creator as Creator (Sagittarius.exe)
  participant Viewport as sag-director Workspace
  participant Bus as sag-bus (Connect & Board)
  participant Agent as Connected CLI Coding Agent
  participant World as sag-world (Editor & CoW PIE)

  Creator->>Viewport: Click Open Engine for Connect
  Viewport->>Bus: Bind 127.0.0.1:0, write daemon.json & editor.lock
  Agent->>Bus: sag connect --agent cli_agent (90s renewable lease)
  Bus-->>Viewport: Show Connected badge
  Creator->>Viewport: Post LevelBlockoutPrompt or ObjectComponentRequest
  Viewport->>Bus: Append immutable line to .sag/board.jsonl & push watch event
  Bus-->>Agent: Wake via sag board watch
  Agent->>Bus: sag discover, sag schema, sag world query (0-lock ArcSwap view)
  Agent->>Bus: sag world tx --file patch.ron --verify 300
  Bus->>World: Off-thread CoW fork + 300-tick sim (Blueprints, WASM, Physics, GameMode)
  alt Verification Failed
    Bus-->>Agent: StructuredDiagnostic JSON & discard speculative fork
  else Verification Passed
    Bus->>World: Drain CommitTicket in <=0.25ms at BusAndNetIngest & atomic RON flush
    Bus->>Viewport: Append BatchCommitted to .sag/board.jsonl & set u8 highlight flags
    Creator->>Viewport: Launch Multi-Window or Mesh PIE (F5)
    Viewport->>World: Fork isolated PIE WorldInstance(s) + SharedStaticPhysics (<0.5ms)
    Creator->>Viewport: Playtest live and press Stop PIE (Shift+Esc)
    Viewport->>World: Drop PIE forks cleanly (EditorAuthored state_hash untouched)
  end
```

## 3. Data Structures & Memory Budget

### Core Large-Scale Data-Oriented Layouts

- **Immutable `EntityId(u64)` & Paged CoW `EntityMeta`:**
  - `EntityId(u64)` packs `[32-bit slot_index | 24-bit NonZero generation | 8-bit domain_partition]` (`0` = Editor static/authored, `1` = Server replicated dynamic, `2..254` = Streamed `WorldCell` / Mesh shard slots, `255` = Client-local VFX/UI). The handle bit-pattern is **100% immutable** across its lifetime.
  - All mutable flags (`FLAG_REPLICATED`, `FLAG_PERSISTENT`, `FLAG_TRANSFORM_LOCKED`, `FLAG_INSTANCE_LOCKED`, `FLAG_DORMANT`) live in `EntityMeta.flags: u16` inside 4,096-slot reference-counted `Arc<EntityMetaPage>` tables so CoW snapshots never clone a monolithic `Vec<EntityMeta>`.
  - **`ObjectArchetypeId(u64)` vs. `EcsTableId(u32)`:** Authored object bundles (`objects/<id>/`) are identified by deterministic `BLAKE3`-64 `ObjectArchetypeId(u64)` (mapped to dense `ArchetypeNetIndex(u32)` on the wire), cleanly separated from transient internal ECS SoA table indices (`EcsTableId(u32)`).
- **`256m` Cell-Relative Coordinates (`WorldPos`) & Camera-Relative Rendering:**
  - Every world-space entity stores `WorldPos { cell: IVec3, local: Vec3 }`, where each `WorldCell` spans **`256m x 256m x 256m`** and `local` stays strictly inside `[-128.0, 128.0) m` (`< 15 nm` worst-case `f32` ULP across planetary-scale maps; single-arena games sit effortlessly in `Cell (0, 0, 0)`).
  - Rotations standardize engine-wide (`sag-director`, `sag-bus`, RON manifests) on intrinsic **`EulerRot::YXZ` (`[yaw_deg, pitch_deg, roll_deg]`)** converted to unit `Quat` in SIMD columns.
  - During `RenderAndAudioExtract`, entity positions shift relative to the active viewport camera's cell (`(entity_cell - cam_cell) * 256.0 + (entity_local - cam_local)`), keeping all GPU `f32` vertex and matrix math centered around `(0, 0, 0)`.
- **64-Byte Aligned CoW `ChunkPage`s & Pluggable `WorldPersistenceBackend`:**
  - `ChunkHeader` metadata (`added_ticks`, `changed_ticks`, `row_dirty_mask`) is separated from `#[repr(C, align(64))] struct ChunkPage([u8; 16_384])` (`64 KiB` for wide rows), allocated from `sag_kernel::ChunkSlabAllocator` with write-only deferred `Arc::make_mut` (`ChunkColMut`).
  - `WorldPersistenceBackend` writes compact cell-granular entity/terrain deltas to `.sag_state/` (`EmbeddedWalPersistence`) or streams fenced mutations to an async MMO cluster store (`AsyncClusterPersistence`).
- **Canonical On-Disk Project Tree (100% Deterministic Text + Gitignored Caches):**

```text
%APPDATA%/SagittariusEngine/       # User-local (never in git): recent_projects.json (auto-migrates recent.json), dock_layout.ron

my_game/
  project.sag.ron                  # Engine version, default GameMode, NetTopology (Standard | Mesh), platform profiles
  .sag/
    board.jsonl                    # Immutable append-only Engine Message Board (prompts, revisers, BoardAck, VerificationReport)
    AGENT_QUICKSTART.md            # <400-token onboarding cheat sheet for any CLI coding agent
  objects/<archetype_id>/          # Object-Owned Archetypes (Zero Content Browser; backed by BLAKE3 CAS)
    archetype.ron                  # Component stack, sag_assets::OwnedAssetSlots, sockets, VFX/anim/audio refs, config_refs
    overrides/                     # Drop-in human .glb, .ktx2/.png, .wav/.ogg replacements
  volumes/<vol_id>/                # volume.ron (OrientedBox w/ yaw_deg, acoustic reverb, portal links), brief.md, refs/*.png
  world/
    levels/<id>.ron                # Level header, GameMode ref, single-file instances (<2k) or streaming WorldCell index
    levels/<id>/cells/             # Spatial 256m x 256m cell_<x>_<z>.ron manifests + terrain/cell_<x>_<z>.sagter
    revisers/<rev_id>.ron          # Persistent 3D/slot-anchored Reviser tickets
  blueprints/*.bp.ron              # Tier-1 schema_version: 2 logic blueprints (compiled to flat bytecode)
  configs/*.ron                    # Shared tuning configs with #[range] bounds & human_tuned locks
  ui/*.hud.ron                     # Declarative sag-ui shipping runtime HUD layouts
  plugins/<name>/                  # Tier-2 clean, stateless Rust gameplay crates (wasm32-unknown-unknown dev / StaticNative ship)
  .sag_state/                      # Runtime save-game & server WorldPersistenceBackend cell-delta WAL + checkpoints
  .sag_cache/                      # Gitignored: daemon.json, editor.lock, cooked/cas/, shm/, pso_cache_*.bin, ledger.jsonl, crash_last.json
```

### Reconciled 6-Column Master Resident Memory Budget

All seven TDD specifications enforce exact column-for-column parity against this master resident ceiling table:

| Subsystem Pool | TDD | PC Dev (Bridge + ObjEd + 4-PIE) | PC Shipping (8 GB Min) | Consoles (Current Gen) | Mobile (4 GB Mid) | 250p Standard Server | 1,000p Mesh Node |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ECS Worlds, CoW Reserve, Worker Arenas & Cell WAL** | `004` | `832 MB` | `320 MB` | `512 MB` | `128 MB` | `384 MB` | `512 MB` |
| **GPU Meshes, Textures, Terrain Clipmaps, Shadows, VFX, HUD & PIE** | `005/007` | `2,304 MB` *(VRAM)* | `1,536 MB` *(VRAM)* | `4,096 MB` *(Unified)* | `512 MB` *(Unified)* | `0 MB` | `0 MB` |
| **Physics (`SharedStaticPhysics` + Islands + Terrain) & NavMesh** | `004/007` | `320 MB` | `128 MB` | `192 MB` | `64 MB` | `192 MB` | `256 MB` |
| **Spatial Audio (`sag-audio`) & Skeletal Anim Pools (`sag-anim`)** | `007` | `192 MB` | `192 MB` | `256 MB` | `64 MB` | `16 MB` | `16 MB` |
| **WASM Sandboxes, Blueprint Bytecode & `BakedConfigTable`** | `004` | `272 MB` | `16 MB` *(Static)* | `16 MB` *(Static)* | `8 MB` *(Static)* | `16 MB` | `16 MB` |
| **Networking, Replication Layer, AOI & Mesh Halo (`sag-net*`)** | `006` | `96 MB` | `24 MB` *(0 if SP)* | `24 MB` *(0 if SP)* | `16 MB` *(0 if SP)* | `512 MB` | `768 MB` |
| **Control Bus, SHM Ring, `sag-director` CPU UI & `sag-prof`** | `002/003` | `184 MB` | `0 MB` *(Stripped)* | `0 MB` *(Stripped)* | `0 MB` *(Stripped)* | `8 MB` | `16 MB` |
| **Total Platform Resident Ceiling** | **All** | **`4,200 MB` (~4.20 GB)** | **`2,216 MB` (~2.22 GB)** | **`5,096 MB` (~5.10 GB)** | **`792 MB` (~0.79 GB)** | **`1,128 MB` (~1.13 GB)** | **`1,584 MB` (~1.58 GB)** |

## 4. Networking & Replication

Networking is architected as a modular core Replication Layer (**`sag-net`**) plus **two specialized server topology plugins** (**`sag-net-standard`** and **`sag-net-mesh`**, detailed in **TDD-006**), writing zero single-player overhead when `feature = "net"` is disabled:

- **Core `sag-net` Replication Layer & `NetTopologyDriver`:**
  - Gameplay code, `GameModeRules`, `PlayerController`, `Pawn`, and `Possess`/`Unpossess` (`1-RTT` `possession_seq` handoffs) program against a single topology-agnostic contract: `NetEntityId(u64)` swizzled via O(1) `NetIdMap`, `#[sag_component(replicate = None | ServerOnly | OwnerOnly | OwnerPredicted | ServerAuthoritative)]` + `#[quantize]` bit-packers, `256m` `CellRelativeTransform` (`0.976 mm` precision across `16,000+ km` maps, `35-bit` fast delta), scoped client **`PredictionIsland`** (`< 0.15 ms` replay in Stage 1) + exponential visual smoothing + Cubic Hermite remote proxy interpolation, and sub-tick **`HitboxHistoryRing`** (`250 ms` buffer retention / `<= 200 ms` authoritative rewind clamp).
  - Runs identically over `QuicNetTransport` (RFC 9221 Unreliable Datagrams on Channel `0` + streams on Channels `1..3`), `UdpNetTransport` (`ChaCha20-Poly1305`), `LoopbackNetTransport` (Multi-Window PIE), and virtual-clock `SimNetBus` (`sag net verify`).
- **Plugin 1 — `sag-net-standard` (2–250p Single-Server Authoritative MP & Opt-In Lockstep):**
  - Zero-hop direct client-to-server connection (`ListenServer` or single headless `sag-server`) with `NetDormancy` + 4-Ring Spatial/Portal AOI Priority Accumulator (`2–250` concurrent players), plus opt-in `DeterministicLockstep` (`2–8` players) using full-world CoW `WorldSnapshot` rollback.
- **Plugin 2 — `sag-net-mesh` (1,000+ Player Star Citizen–Style Seamless Dynamic Server Meshing):**
  - Clients maintain **one persistent QUIC connection** to an edge **`sag-gateway`** node (`0` reconnects or loading screens across server borders) backed by a decoupled **Replication Layer** (`MeshReplicationGraph`).
  - Dynamic spatial authority partitions the world along **`256m` `WorldCell` clusters** across `sag-server --mesh-worker` nodes, sub-splitting hot crowded cells down to **`64m` octants** (and isolating nested multi-crew vehicles/interiors as child object containers).
  - Neighboring nodes synchronize a **`256m` Boundary Ghost Halo** (`60 Hz` cross-border sightlines, colliders, projectiles, and lag-comp hitboxes) and execute **1-tick authority handoffs** guarded by monotonic `AuthorityLeaseEpoch` fencing tokens and `WorldPersistenceBackend`.

| Topology Profile | Player Scale | Downstream / Client | Upstream / Client | Datagram Payload Cap |
| :--- | :---: | :---: | :---: | :---: |
| **Deterministic Lockstep (`sag-net-standard`)** | `2–8p` | `2–8 KB/s` | `2–6 KB/s` | `<= 1,184 B` (`1,200 B` w/ 16B hdr) |
| **Single-Server Authoritative (`sag-net-standard`)** | `4–250p` | `24–48 KB/s` (`96 KB/s` alert) | `4–10 KB/s` (`20 KB/s` alert) | `<= 1,184 B` (`1,200 B` w/ 16B hdr) |
| **Dynamic Server Mesh (`sag-net-mesh` via `sag-gateway`)** | `250–1,000+p` | `32–64 KB/s` (`112 KB/s` alert) | `4–12 KB/s` (`24 KB/s` alert) | `<= 1,184 B` client / `64 KB` intra-mesh |

## 5. Performance & Profiling Targets

Sagittarius enforces strict quantitative performance gates across **Interactive Single-Viewport Rendering** (`60 / 120+ FPS`), **Multi-Window PIE** (`>= 60 FPS` across 4 logical `1280x720` PIE windows sharing one `wgpu::Device`, auto-scaling internal 3D to `0.75x` `960x540` + spatial/TAAU upscale when `Players >= 3`), **Dedicated & Mesh Server Nodes** (`60 Hz` tick at `250–1,000+` players), and **Headless Machine-Speed Verification** (`100k` dynamic entities ticking in `<= 2.5 ms` on 8 cores).

### Nested PIE Fork & Startup Latency Tiers

| Startup Tier | Target | Hard Ceiling | Scope |
| :--- | :---: | :---: | :--- |
| **Tier 1: ECS + `SharedStaticPhysics` CoW Fork (`sag-world`)** | `<= 0.5 ms` | `2.0 ms` | Atomic `ChunkPage` & static collider BVH `Arc` refcount bump (`500k` static entities `< 5 ms`) |
| **Tier 2: Single-Window Standalone PIE (`GameMode` + `Possess`)** | `< 15.0 ms` | `40.0 ms` | Fork + `PlayerStart` sweep + default `Pawn` spawn + camera bind in `MainViewport` |
| **Tier 3: 4-Window Multiplayer PIE (OS Windows + Swapchains + Loopback)** | `<= 150.0 ms` | `400.0 ms` | Secondary `winit` windows (`Mailbox` unfocused) + `SharedGpuContext` surfaces + 2-RTT loopback join |

### CPU & GPU Frame-Time Budget (`16.67 ms` @ 60 FPS / `8.33 ms` @ 120 FPS)

| Stage / Subsystem | 60 FPS Client / Dev | 120 FPS PC High | 250p / Mesh Server (`60 Hz`) | Architectural Guardrails |
| :--- | :---: | :---: | :---: | :--- |
| **1. `BusAndNetIngest` + `PredictionIsland`** | `0.30 ms` | `0.20 ms` | `0.60 ms` | Wait-free SPSC drain; `< 0.15 ms` scoped client replay |
| **2–4. Framework, Bytecode BP & `SagColumnView` Plugins** | `3.50 ms` | `1.80 ms` | `4.50 ms` | Parallel chunk DAG; Wasmtime `>= 29` fuel + 50 ms epoch cap |
| **5. `PhysicsBackend` (`rapier3d` Islands + KCC + Grid)** | `2.40 ms` | `1.30 ms` | `3.80 ms` | Zero-copy `SharedStaticPhysics`; incremental body sync |
| **6. `HierarchyAndAnimSync` (`sag-anim` SIMD Poses)** | `1.40 ms` | `0.75 ms` | `0.40 ms` *(on-demand)* | `Changed<LocalTransform>` skip; server evals hitboxes on demand |
| **7. `ReplicationAndObs` (`sag-net*`, CoW, WAL, `prof`)** | `1.00 ms` *(4-PIE: `1.50 ms`)* | `0.60 ms` | `3.20 ms` *(parallel)* | Parallel worker AOI/Halo bit-packing; async cell-WAL flush |
| **8. `RenderAndAudioExtract` (`< 1.0 ms` Delta Scatter)** | `0.90 ms` | `0.60 ms` | `0.00 ms` *(stripped)* | Dirty-chunk scatter; `kira` runs on dedicated audio thread |
| **`sag-director` `egui_dock` Overlay *(Dev Only)*** | `0.40 ms` | `0.30 ms` | `0.00 ms` *(stripped)* | Virtualized `show_rows` outliner (`<= 0.40 ms` even @ `1M` entities) |
| **CPU Headroom Margin** | `6.77 ms` | `2.78 ms` | `4.17 ms` | Absorbs OS scheduling, streaming & burst combat |
| **GPU Execution *(Pipelined Frame T, `TDD-005`/`007`)*** | `<= 13.5 ms` | `<= 6.5 ms` | `0.00 ms` | 2-phase Hi-Z + `multi_draw_indexed_indirect`, Froxel Forward+, clipmaps, VFX, HUD |

### Lock-Free Rolling Telemetry (`sag-kernel::prof`)
`sag-kernel::prof` maintains a pre-allocated **256-tick ring buffer** per CPU system and `wgpu` timestamp query pass, computing true rolling **`p50 / p95 / p99 / max`** in `< 20 us` (replacing v1 all-time-max counters). Supports optional `--features tracy` (`tracing-tracy`), Chrome Trace JSON export (`--trace-out`), and `.sag_cache/crash_last.json` flight-recorder dumps.

## 6. Tooling & Pipeline Integration

Sagittarius v2.0 unifies human creative flow and autonomous CLI engineering through five decoupled pipelines (detailed across **TDD-002** through **TDD-007**):

1. **Authenticated Connect, Message Board & 16-Verb `sag.exe` CLI (`sag-bus` & `sag-cli`, `TDD-002`):** Clicking **Open Engine for Connect** writes `.sag_cache/daemon.json` + `.sag_cache/editor.lock` and copies a 1-click attach snippet. External CLI agents authenticate via `90s` renewable leases, watch `.sag/board.jsonl`, inspect any `WorldInstance` via `--instance` on wait-free `ArcSwap<PublishedWorldView>` snapshots (`0.00 ms` sim lock), and commit speculatively verified `sag world tx` batches.
2. **Viewport-First Studio, Summonable Pro Docks & Object Editor (`sag-director`, `TDD-003`):** Unobstructed `egui_dock` workspace with `RMB` fly-cam, unmodified `W/E/R/Q` 3D Gizmos, `Ctrl+Z`/`Ctrl+Y` 256-step `UndoStack`, isolated studio-lit Object Editor Preview (`<= 1024x1024` dirty-only) with anim/VFX/audio previewers, Multi-Window & Local-Mesh PIE toolbar, and Summonable Pro Docks (`Ctrl+K` palette, virtualized 1M-entity outliner, `256m` Cell Minimap, Server-Mesh Zone Visualizer, Terrain Brush).
3. **Two-Layer Object-Owned CAS Asset Cooker (`sag-assets`, `TDD-005`):** Creators drop `.glb`, `.ktx2`/`.png`, and `.wav`/`.ogg` art directly onto `objects/<id>/overrides/`. Background worker threads (`100 ms` debounce) validate bounds, `Quat` sockets, and triangle/texture budgets, cook `.sagmesh` (MikkTSpace + 4 `meshopt` LODs), `.sagtex` (KTX2 `BC7`/`BC5`/`ASTC`), and `.sagskel`/`.saganim` into `.sag_cache/cooked/cas/<blake3>`, and hot-swap bindless GPU handles in `< 50 ms`.
4. **Standalone External Project Release Cooker (`sag build --release`):**
   - `sag-app` contains **zero hardcoded sample dependencies** (`dep:player-dash` evicted).
   - Running `sag build --project <dir> --release --target <triple>` generates `<dir>/.sag_cache/release_build/` statically linking `sag-app` (or `sag-server`) + all `<dir>/plugins/*` (`StaticNative`), bakes `configs/*.ron` into `.rodata` `BakedConfigTable` (`ConfigHandle(u16)`), packs deduplicated CAS `.sagpak` archives, strips `sag-director`/`sag-bus`/Wasmtime, and outputs clean shipping binaries into `<dir>/dist/`.
   - On Windows, `IncrementalWasmBuilder` automatically locates MSVC `link.exe` / SDK paths via `vswhere` (and caches prebuilt host proc-macros) so creators double-clicking `Sagittarius.exe` never need a Visual Studio Developer Prompt.
5. **Automated Scale & Determinism CI Gates (`sag check` & `sag net verify`):** `sag check --determinism` enforces `libm` and bans `HashMap`/`SystemTime`/`thread_rng` in simulation crates; `sag net verify` stress-tests 16–64 peers + server-mesh handoffs under synthetic RTT/jitter/loss on `SimNetBus` in `< 1.5 s` wall time.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Architectural Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Windows MSVC Wasmtime Fuel Trap Crash (`0xc0000409`) or Infinite Guest Loop** | **Critical** | Upgrades to **Wasmtime `>= 29.0`** (Cranelift native unwind trampolines eliminating C `longjmp` `/GS` stack-cookie aborts), pairing deterministic fuel metering (`consume_fuel`) with a 50 ms cooperative epoch watchdog (`epoch_interruption`) and automatic CoW rollback. |
| **2** | **PIE Playtesting Corrupting Authored Scene or Blocking Background CLI Commits** | **Critical** | `EditorAuthored` pauses simulation Stages `2..5` in browse mode; `Pie*` worlds fork CoW `Arc<ChunkPage>` + `Arc<SharedStaticPhysics>` (`PieWorldMut` type guard), while background CLI / Object Editor commits mutate `EditorAuthored` via `Arc::make_mut` safely (`"Restart PIE to test"`). |
| **3** | **32-Bit Float Jitter (`> 4 km`) or Monolithic RON Stalls on Massive Open Worlds** | **High** | `256m` Cell-Relative `WorldPos { cell: IVec3, local: Vec3 }` preserves sub-15-nm precision across planetary maps; Camera-Relative (`RTE`) extraction centers GPU `f32` math at `(0,0,0)`; `WorldCell`s stream asynchronously with distant baked HLOD proxies. |
| **4** | **Multi-Window PIE `15 FPS` VSync Serialization or 4-Window Audio Echo** | **High** | `SharedGpuContext` sets `PresentMode::Fifo` **only on the OS-focused window** and `PresentMode::Mailbox` / `AutoNoVsync` on unfocused PIE surfaces; `sag-audio` routes `1.0` master gain only to the focused window (`0.0` muted on unfocused). |
| **5** | **Gizmo-Moved Instances Blocking `ObjectArchetype` Component/Asset Propagation** | **High** | Splits locks into `FLAG_TRANSFORM_LOCKED` (set on gizmo drag: protects transform/deletion while allowing archetype component/asset propagation) and `FLAG_INSTANCE_LOCKED` (locks explicit `component_overrides` fields unless authorized by a `ReviserId`). |
| **6** | **Offline CLI Split-Brain Overwrite When GUI Has Connect `Closed`** | **High** | `Sagittarius.exe` holds `.sag_cache/editor.lock` (`{ pid, connect_open }`); `sag.exe` refuses unforced offline disk fallback with `SAG_E001_CONNECT_CLOSED` whenever `pid` is alive, and live `world.tx` commits flush coalesced atomic `.ron` files in the background. |
| **7** | **Server-Mesh Boundary Split-Brain or Mid-Flight Authority Loss (`sag-net-mesh`)** | **High** | Every cross-node entity handoff increments a monotonic **`AuthorityLeaseEpoch(u64)`** fencing token verified by `sag-gateway`, neighboring nodes, and `WorldPersistenceBackend`; `256m` Ghost Halos prevent cross-border sightline or physics discontinuities. |
| **8** | **Cross-Platform Float Divergence & Console/iOS No-JIT Certification** | **High** | Enforces pure-Rust `libm` math, sorted `EntityId` / chunk order, seeded `ChaCha8` RNG, full Rapier island + Blueprint rollback snapshots, and 100% static native AOT plugin linking (`StaticNative`) for PC, iOS/Android, PS5 `AGC`, Xbox `GDK/DX12`, and Switch `NVN`. |

### Sagittarius TDD Suite Index (v2.1 — Approved)

- [x] **TDD-001** — Sagittarius Engine (Master Architecture — *this document*)
- [x] **TDD-002** — Engine Connect, Message Board & CLI Protocol (`sag-bus` & `sag-cli`)
- [x] **TDD-003** — Viewport, Dockable Bridge, Object Editor & PIE UX (`sag-director`)
- [x] **TDD-004** — AI-First ECS, Gameplay Framework & Hybrid Plugin Runtime (`sag-world` & `sag-plugins`)
- [x] **TDD-005** — Modern PBR Forward+ Renderer, Object-Owned Assets & Multi-Viewport (`sag-assets` & `sag-render`)
- [x] **TDD-006** — Deterministic Networking, Possession Replication & Multi-Window PIE (`sag-net`, `sag-net-standard` & `sag-net-mesh`)
- [x] **TDD-007** — Terrain & GPU Foliage, Skeletal Animation, Kira Spatial Audio, GPU VFX & Runtime HUD (`sag-terrain`, `sag-anim`, `sag-audio`, `sag-vfx` & `sag-ui`)
