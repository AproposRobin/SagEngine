# [TDD-004] AI-First ECS, Gameplay Framework & Hybrid Plugin Runtime (sag-world & sag-plugins)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-004` |
| **Status** | Draft |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | AIGameEngine / sag-world & sag-plugins |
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

**`sag-world`** and **`sag-plugins`** form the deterministic simulation heart of Sagittarius Engine v2.0.

Traditional game engines force an awkward trade-off: either fragile MCP automation bolted onto legacy human-centric editors (slow domain reloads, bloated prefabs, mutable play-in-editor state) or stripped-down toys that abandon real AAA gameplay architecture. Sagittarius v2.0 delivers **uncompromised modern engine architecture** requiring zero coding knowledge from the creator while preserving 100% clean, human-editable Rust underneath:

1. **True Isolated PIE World Instances (O(dirty-chunk) CoW Forking):** Strict architectural separation between the **Authored Editor World** (never mutated during playtesting) and **1..N Forked PIE Worlds** created instantaneously via Copy-on-Write chunk sharing on **Play from Player Start** or **Play from Here**, and cleanly dropped with zero residual leaks on **Stop PIE**. The same CoW primitive powers sub-millisecond AI headless verification rollbacks and `sag-net` client prediction/reconciliation.
2. **First-Class Classic Gameplay Framework:** Uncompromised, genre-agnostic AAA gameplay primitives built natively into `sag-world`—**`GameMode`**, **`PlayerStart`**, **`PlayerController`**, **`Pawn` / `Character`**, and the **`Possess(controller, pawn)` / `Unpossess(controller)`** event pipeline—so human creators and AI agents build shooters, third-person action games, vehicles, turrets, drones, spectators, and multiplayer matches on rock-solid boundaries from tick zero.
3. **Object Archetypes (`objects/<archetype_id>/`) & Live Schema Reflection:** Every game object type owns its component stack, owned assets, and shared `config_refs` (baked into immutable `ConfigHandle(u16)` structs on release cooking, with opt-in PC moddable overrides). Editing an archetype in the **Object Editor Preview Viewport** propagates cleanly to every live instance without corrupting per-instance overrides or `HumanLocked` pins.
4. **Hybrid Sandboxed-Dev / Static-Shipping Plugin Runtime:** AI-authored and human-authored gameplay plugins run inside `wasmtime` sandboxes (cooperative epoch interruption + memory caps, `< 450 ms` incremental hot-swap) during PC iteration, while compiling statically into a single native Rust binary for PC, Mobile, and Console shipping builds.

### Core Crates Composed Beneath Engine Traits
- **Custom Built:** `sag-kernel` (work-stealing job DAG, frame arenas, deterministic RNG), `sag-world` (`WorldManager` / `WorldInstance` isolation, Archetypal 16 KiB SoA ECS, Gameplay Framework, Object Archetype Registry, Depth-Bucketed Hierarchy, CoW Snapshot Ring, Runtime Schema Registry), `sag-plugins` (WIT/WASM host, lifetime-free Rust macro SDK, built-in native fallback, static AOT linker).
- **Composed Behind Traits:** `rapier3d` (`enhanced-determinism` feature), `wasmtime` (Cranelift AOT WASM Component Model), `kira` (audio DSP).

## 2. System Architecture & Ownership

### World Isolation, Gameplay Framework & Hybrid Plugin Architecture

```mermaid
flowchart TD
  subgraph Kernel["sag-kernel (Deterministic Foundation)"]
    Pool["Work-Stealing Fiber / Worker Pool"]
    DAG["Read/Write Access DAG Compiler"]
    Arenas["Per-Worker Frame Scratch Arenas"]
    Clock["Fixed-Step Clock & Seeded ChaCha8 RNG"]
  end

  subgraph WorldMgr["WorldManager (True Isolated WorldInstances)"]
    EditorWorld["Authored Editor World (Immutable During PIE)"]
    PieFork["CoW Snapshot Fork on Play / Drop on Stop"]
    PieWorlds["1..N Forked PIE Worlds (Standalone / Server / Clients)"]
    VerifyWorld["Headless AI Verification World (Ephemeral CoW Fork)"]
  end

  subgraph Gameplay["Classic Gameplay Framework (sag-world)"]
    GameMode["GameMode (Level Ruleset & Match Lifecycle)"]
    PlayerStart["PlayerStart Markers (Transform, Team/Tags, Clearance)"]
    Controller["PlayerController (Input, Camera, UI Owner)"]
    Pawn["Pawn / Character (Character, Vehicle, Turret, Drone, Spectator)"]
    PossessBus["Possess / Unpossess & PossessionChanged Pipeline"]
  end

  subgraph EcsCore["sag-world Storage & Schema Core"]
    Arch["Archetypal 16 KiB SoA Chunks (Ref-Counted CoW)"]
    ObjReg["Object Archetype Registry (objects/{id}/)"]
    Hier["Depth-Bucketed Hierarchy Levels"]
    Snap["CoW Dirty-Chunk Snapshot Ring"]
    Refl["Runtime Schema Registry & Live Migrator"]
    Spat["Spatial Index & Rapier3D Bridge"]
  end

  subgraph Plugins["sag-plugins (Unified SagPlugin ABI)"]
    SDK["Lifetime-Free Macro Rust SDK"]
    WasmHost["Dev Mode: wasmtime Sandbox (Cooperative Epoch & Mem Cap)"]
    DylibHost["Dev Opt-In: Native Dylib Hot-Reload"]
    StaticLink["Shipping Mode: Static Native Rust Crate Link"]
  end

  EditorWorld --> PieFork
  PieFork --> PieWorlds
  PieFork --> VerifyWorld
  DAG --> Pool
  Pool --> Arch
  Pool --> Hier
  Pool --> Spat
  Arenas --> Pool
  Clock --> Pool
  GameMode --> PlayerStart
  GameMode --> Controller
  Controller --> PossessBus
  PossessBus --> Pawn
  Gameplay --> Arch
  ObjReg --> Arch
  Refl --> Arch
  Snap --> Arch
  SDK --> WasmHost
  SDK --> DylibHost
  SDK --> StaticLink
  WasmHost -->|"72-Byte EntityBatchRow / CommandBuf"| EcsCore
  DylibHost --> EcsCore
  StaticLink --> EcsCore
```

### True Isolated PIE World Lifecycle
Play-In-Editor (**PIE**) never touches the authored scene state:
1. **Authored Editor World (`WorldRole::EditorAuthored`):** Holds canonical entities, Informative Volumes, `PlayerStart` markers, `GameMode` binding, and `HumanLocked` transforms. While PIE is active, the Editor World is frozen as read-only backing chunks.
2. **CoW Fork on Play (`Play from Player Start` / `Play from Here`):** `WorldManager::start_pie(config)` increments `ref_count` on every active 16 KiB `ArchetypeChunk` (`< 0.1 ms`), instantiates `1..N` isolated `WorldInstance`s (each with its own `rapier3d` physics pipeline, RNG stream, event queues, and tick counter), and invokes `GameMode::on_pie_start()`.
   - **Play from Player Start:** Evaluates level `PlayerStart` markers against `GameMode` spawn policy and `rapier3d` capsule clearance checks.
   - **Play from Here:** Injects a transient `OverrideSpawnTransform` from the editor viewport camera raycast/ground projection so the creator spawns immediately at their current viewpoint without moving any `PlayerStart` entity.
3. **Clean Drop on Stop PIE:** `WorldManager::stop_pie()` halts PIE ticks, drops every PIE `WorldInstance` (releasing its CoW dirty pages and `rapier3d` arenas), closes secondary PIE windows, and hands focus back to the untouched **Authored Editor World**.

### Classic Gameplay Framework (Uncompromised AAA Separation)
- **`GameMode`:** Level-assigned singleton ruleset (server-only in multiplayer) declaring `default_pawn_archetype`, `spectator_archetype`, `player_controller_type`, `spawn_policy` (`RoundRobin`, `LeastCrowded`, `TeamTagMatch`, `PlayFromHere`), respawn delay, and match lifecycle phases (`WaitingToStart`, `InProgress`, `PostMatch`).
- **`PlayerStart`:** Explicit world marker entities carrying `Transform`, `team_id: Option<u8>`, `tags: Vec<String>`, `priority: i16`, and a capsule clearance radius verified against `rapier3d` static/dynamic colliders before spawning.
- **`PlayerController`:** Logical owner of player input bindings, camera rig target, HUD/UI focus, score/session state, and network connection ownership. Decoupled from physical bodies so dying, respawning, spectating, or switching vehicles never destroys player state.
- **`Pawn` / `Character`:** Any possessable world entity—biped `Character`, wheeled/hover `Vehicle`, fixed `Turret`, recon `Drone`, or free-fly `Spectator`. Exposes a standard `Possessable` component (`camera_socket`, `input_profile`, `controller: Option<EntityId>`).
- **`Possess(controller, pawn)` / `Unpossess(controller)` Pipeline:** Executed deterministically at the `GameplayFramework` tick barrier. Automatically unpossesses any prior pawn, updates reciprocal links (`PlayerController.possessed_pawn` and `Pawn.controller`), increments `possession_seq`, switches active camera/input bindings, and emits `PossessionChanged { controller, old_pawn, new_pawn, seq }` to gameplay plugins and `sag-net`.

### PIE Fork, GameMode Spawn & Possession Flow

```mermaid
sequenceDiagram
  participant Dir as sag-director PIE Toolbar
  participant WM as WorldManager
  participant GM as GameMode (PIE World)
  participant PC as PlayerController
  participant Pawn as Pawn / Character

  Dir->>WM: StartPie(PlayFromPlayerStart or PlayFromHere)
  WM->>WM: CoW Fork EditorWorld chunks (ref_count bump) into PIE WorldInstance
  WM->>GM: Initialize GameMode and register PlayerStart markers
  GM->>PC: Spawn PlayerController(player_index=0)
  alt Play From Player Start
    GM->>GM: Select cleared PlayerStart by policy and rapier3d capsule sweep
  else Play From Here
    GM->>GM: Use viewport camera ground-projected override transform
  end
  GM->>Pawn: Instantiate default_pawn_archetype at chosen spawn transform
  GM->>PC: Dispatch Possess(controller, pawn)
  PC->>Pawn: Bind controller ownership, input profile, and camera socket
  PC-->>GM: Emit PossessionChanged(old=None, new=pawn, seq=1)
  Note over Dir,Pawn: Live Playtesting runs strictly inside forked PIE WorldInstance
  Dir->>WM: StopPie()
  WM->>WM: Drop PIE WorldInstance and reclaim CoW dirty pages
  WM-->>Dir: Restore untouched Authored Editor World
```

### Lifetime-Free Macro Rust SDK (AI-Ergonomic Tier-2 Authoring)
Tier-2 gameplay plugins remain 100% real, human-editable Rust while removing borrow-checker and lifetime friction via procedural macros that generate both **WASM Component WIT bindings** (dev) and **zero-overhead direct Rust trait calls** (shipping):

```rust
use sag_sdk::prelude::*;

#[sag_config(path = "configs/dash.ron")]
pub struct DashConfig {
    #[range(5.0..40.0)] pub impulse_speed: f32,
    #[range(0.1..5.0)]  pub cooldown_sec: f32,
}

#[sag_component(version = 1, replicate = "OwnerPredicted")]
pub struct DashState {
    pub remaining_cd: f32,
    pub active_timer: f32,
}

#[sag_system(group = "FixedSimPlugins", reads = [DashConfig, Pawn, InputState], writes = [DashState, Velocity])]
pub fn tick_dash(ctx: &mut SagCtx) {
    let cfg = ctx.config::<DashConfig>();
    let dt = ctx.fixed_dt();
    ctx.for_each_entity(|_id, (pawn, input, mut dash, mut vel): (&Pawn, &InputState, &mut DashState, &mut Velocity)| {
        if !pawn.is_possessed() {
            return;
        }
        dash.remaining_cd = (dash.remaining_cd - dt).max(0.0);
        if input.pressed(Action::Dash) && dash.remaining_cd <= 0.0 {
            vel.linear = input.move_dir_3d() * cfg.impulse_speed;
            dash.remaining_cd = cfg.cooldown_sec;
            dash.active_timer = 0.18;
        }
    });
}
```

### Live Schema Migration & Hot-Reload Flow

```mermaid
sequenceDiagram
  participant Agent as Connected CLI Agent
  participant Builder as sag-plugins Incremental Builder
  participant Migrator as sag-world Schema Migrator
  participant World as Live ECS World

  Agent->>Builder: sag plugin build dash_plugin --hot
  Builder->>Builder: Compile wasm32-wasip2 (under 400ms) and extract SchemaHash
  Builder->>World: Fork CoW Snapshot for 60-tick epoch and panic smoke test
  alt Smoke Test Fails (Trap or Epoch Timeout)
    Builder-->>Agent: Return StructuredDiagnostic (trap trace and tick budget)
  else Smoke Test Passes
    Builder->>Migrator: Diff old DashState schema vs new DashState schema
    Migrator->>World: Migrate live SoA columns (Added=Default, Removed=Drop, Renamed=Map)
    Migrator->>World: Swap wasmtime Instance atomically at BusIngest boundary
    Migrator-->>Agent: Hot-swap complete (migrated 142 entities in 0.18ms)
  end
```

## 3. Data Structures & Memory Budget

### WorldInstance Isolation, Gameplay Framework & SoA Internals

#### 1. `WorldInstance` Isolation & `WorldManager`
```rust
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum WorldRole {
    EditorAuthored,      // Single source of truth; immutable while PIE runs
    PieStandalone,       // Single-player isolated PIE fork
    PieServer,           // Authoritative ListenServer or DedicatedServer PIE fork
    PieClient(u8),       // Client PIE fork 0..N bound to its own window surface
    HeadlessVerify,      // Ephemeral CLI verification fork (discarded after check)
}

pub struct WorldInstance {
    pub id: WorldInstanceId,
    pub role: WorldRole,
    pub tick: u64,
    pub rng_seed: u64,
    pub ecs: ArchetypeWorld,          // Shares read-only CoW chunks with EditorAuthored
    pub physics: RapierPhysicsState,  // Independent deterministic rapier3d world
    pub framework: GameplayFrameworkState,
}
```
- **Zero-Leak Guarantee:** All PIE systems hold `&mut WorldInstance` scoped strictly to `Pie*` roles; `EditorAuthored` is locked behind `EditorReadGuard` while any PIE instance is alive.

#### 2. Classic Gameplay Framework Core Components
```rust
#[sag_component(version = 1, replicate = "ServerOnly")]
pub struct GameModeRules {
    pub default_pawn_archetype: ArchetypeId,
    pub spectator_archetype: ArchetypeId,
    pub player_controller_type: ControllerKind,
    pub spawn_policy: SpawnSelectionPolicy,
    pub match_phase: MatchPhase,
    pub respawn_delay_sec: f32,
}

#[sag_component(version = 1, replicate = "None")]
pub struct PlayerStart {
    pub team_id: Option<u8>,
    pub tags: SmallVec<[TagId; 4]>,
    pub priority: i16,
    pub clearance_radius: f32,
    pub clearance_height: f32,
}

#[sag_component(version = 1, replicate = "OwnerOnly")]
pub struct PlayerController {
    pub player_index: u8,
    pub net_peer_id: Option<PeerId>,
    pub possessed_pawn: Option<EntityId>,
    pub possession_seq: u32,
    pub active_camera: CameraRigState,
}

#[sag_component(version = 1, replicate = "ServerAuthoritative")]
pub struct Pawn {
    pub controller: Option<EntityId>,
    pub kind: PawnKind,               // Character, Vehicle, Turret, Drone, Spectator
    pub camera_socket: SocketHash,
    pub input_profile: InputProfileId,
}
```

#### 3. Object Archetypes (`objects/<archetype_id>/`) & Release Config Baking
- Every distinct object type lives as a self-contained directory under `objects/<archetype_id>/` containing its `archetype.ron` (component stack, default values, owned asset slots, and shared `config_refs`) alongside its owned asset `overrides/`.
- **Live Archetype Propagation:** When a creator or connected agent edits an archetype in the **Object Editor Preview Viewport** (e.g., adding a `Health` component, adjusting collider extents, or swapping its owned mesh), `ArchetypeRegistry::propagate(archetype_id)` applies the delta to all instances referencing `archetype_id` across the Editor World—automatically preserving per-instance `Transform`s, explicit instance field overrides, and `HumanLocked` guards.
- **Shared `config_refs` → `ConfigHandle(u16)` Release Baking:** In dev manifests, archetypes attach shared tuning configs via `config_refs: ["player_movement", "dash"]`. During `sag build --release`, the Release Cooker resolves `config_refs` into immutable, zero-allocation **`ConfigHandle(u16)`** indices referencing baked read-only archetype config tables (anti-tamper, multiplayer determinism, console certification), with opt-in moddable config override packs on PC.

#### 4. Generational Entity, 16 KiB CoW SoA Chunks & Depth-Bucketed Hierarchy
- `EntityId(u64)`: `32-bit index | 24-bit generation | 4-bit partition | 4-bit flags`.
- `EntityMeta` (16 bytes per slot): `{ generation: u32, archetype_id: u32, chunk_idx: u32, row_idx: u16, flags: u16 }` — O(1) lookup with zero hashing.
- **Reference-Counted 16 KiB SoA Chunks:**
```rust
#[repr(align(64))]
pub struct ArchetypeChunk {
    pub ref_count: AtomicU32,          // >1 means shared with Editor/PIE/Snapshot; CoW before write
    pub len: u16,                      // Active entities in this chunk
    pub capacity: u16,                 // Computed from 16 KiB / sum(component sizes)
    pub dirty_mask: u64,               // Per-column dirty bits for replication & change-ledger
    pub data: [u8; 16_384],            // 64-byte aligned SoA component columns
}
```
- **Depth-Bucketed Composable Hierarchy:** `HierarchyLevels: Vec<Vec<HierarchyEntry>>` (16-byte `{ entity, parent }` entries) indexed by tree depth (`0 = roots`, `1 = children`, ...), swept lock-free in parallel per depth level during `HierarchySync`.

#### 5. WASM Host-Guest Data Bridge (`72-Byte #[repr(C)] EntityBatchRow` ABI & Fallback Resilience)
`sag-plugins` marshals **72-byte zero-padding `#[repr(C)] EntityBatchRow`** structs in bulk into a shared linear-memory scratch buffer, executes the plugin tick across active entities in one batched call, and writes dirty kinematic/state fields back atomically:
```rust
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EntityBatchRow {
    pub entity_id: u64,          // 8 bytes (offset 0)
    pub pos: [f32; 3],           // 12 bytes (offset 8)
    pub rot_y_rad: f32,          // 4 bytes (offset 20)
    pub vel: [f32; 3],           // 12 bytes (offset 24)
    pub input_move: [f32; 2],    // 8 bytes (offset 36)
    pub input_flags: u32,        // 4 bytes (offset 44)
    pub dash_cd: f32,            // 4 bytes (offset 48)
    pub dash_timer: f32,         // 4 bytes (offset 52)
    pub health: f32,             // 4 bytes (offset 56)
    pub max_health: f32,         // 4 bytes (offset 60)
    pub role_flags: u32,         // 4 bytes (offset 64)
    pub _reserved: u32,          // 4 bytes (offset 68) — exact 72 bytes, zero implicit padding
}
```
- **Built-In Fallback Plugin Resilience:** If a project's `.wasm` plugin artifact is missing, mid-compile, or fails smoke validation on startup, `sag-plugins` seamlessly falls back to a compiled-in native Rust reference implementation over the identical `EntityBatchRow` ABI so playtesting never deadlocks.

### Memory Budget (`sag-world` & `sag-plugins`)

| Pool | v2 PC Dev (incl. 4-Window PIE) | PC Shipping | Console | Mobile |
| :--- | :--- | :--- | :--- | :--- |
| **EntityMeta & Sparse-Set Tables** | 64 MB | 32 MB | 48 MB | 16 MB |
| **16 KiB Archetype Chunk Slab Pool (Shared CoW)** | 384 MB | 192 MB | 288 MB | 64 MB |
| **PIE & CoW Snapshot Dirty Page Reserve** | 320 MB *(1–5 PIE worlds)* | 64 MB | 128 MB | 32 MB |
| **Per-Worker Scratch Arenas (4 MB x N)** | 64 MB | 32 MB | 48 MB | 16 MB |
| **WASM Sandboxes (`16–64 MB` per plugin cap)** | 256 MB *(dev)* | 0 MB *(static)* | 0 MB *(static)* | 0 MB *(static)* |

## 4. Networking & Replication

`sag-world` provides the exact low-level and Gameplay Framework primitives that make `sag-net` (`TDD-006`) deterministic, authority-clean, and fast:

- **Gameplay Framework Authority Hooks:** `GameModeRules` runs exclusively on authoritative server `WorldInstance`s; `PlayerController` replicates strictly to its owning `PeerId`; `Pawn` possession transitions route through `Possess`/`Unpossess` with monotonically increasing `possession_seq: u32` so clients and server never disagree on which entity owns incoming `InputFrame`s.
- **Multi-Window PIE World Isolation:** Because every `WorldInstance` is self-contained and shares read-only editor chunks via CoW, `sag-director` can run `1 PieServer + 3 PieClient` worlds concurrently inside one process over local loopback `NetTransport` with minimal memory duplication.
- **Per-Column `dirty_mask`:** Every write access (`Write<T>`) stamps the chunk's `dirty_mask` bit and records `world_tick`, letting `sag-net` skip untouched chunks in O(1).
- **Deterministic Iteration Order:** Systems iterate entities in canonical `(ArchetypeId, chunk_idx, row_idx)` order (or sorted `EntityId` when cross-archetype). `HashMap` iteration is lint-banned (`clippy::disallowed_types`) inside simulation crates; `BTreeMap` and dense `Vec` indices are enforced.
- **Instant Rewind & Replay:** On client misprediction at tick `T`, `sag-net` calls `world.restore_snapshot(T)` (O(dirty chunks), `< 0.1 ms`) and replays buffered inputs `T+1..now` through the exact same deterministic DAG.

## 5. Performance & Profiling Targets

| Benchmark / Operation | Target | Hard Ceiling | Notes |
| :--- | :--- | :--- | :--- |
| **Archetype SoA Iteration (100k entities, 8 cores)** | `<= 1.2 ms` | `2.5 ms` | Native shipping; SIMD auto-vectorized |
| **CoW PIE World Fork (`Play` Startup, 10k entities)** | `<= 0.5 ms` | `2.0 ms` | Ref-count bump + fresh `rapier3d` world init |
| **Stop PIE World Drop & Dirty Page Reclaim** | `<= 0.4 ms` | `1.5 ms` | Zero residual mutations on Editor World |
| **Object Archetype Live Propagation (1k instances)** | `<= 0.8 ms` | `2.5 ms` | Columnar delta patch preserving instance overrides |
| **WASM Batched Plugin Overhead vs. Native** | `<= 1.6x` | `2.5x` | Dev iteration only; `1.0x` in static shipping |
| **CoW World Snapshot Commit (10k entities)** | `<= 0.08 ms` | `0.25 ms` | Ref-count bump only; no chunk memcpy |
| **Depth-Bucketed Hierarchy Sync (20k nodes, 5 levels)** | `<= 0.65 ms` | `1.20 ms` | Lock-free parallel per-depth sweep |
| **Incremental WASM Plugin Rebuild & Hot-Swap** | `<= 450 ms` | `900 ms` | Precompiled `sag-sdk` rlib cache in `.sag_cache/` |
| **Live Schema Migration (10k entities)** | `<= 1.5 ms` | `5.0 ms` | Linear column copy + default fill |
| **Headless Simulation Throughput (10k entities, 1 core)** | `>= 1,200 ticks/s` | `>= 800 ticks/s` | Phase 1 measured **6,673 ticks/sec**; powers sub-second AI verification runs |

## 6. Tooling & Pipeline Integration

### Object Archetypes, Gameplay Framework & Dual-Profile Plugin Pipeline

1. **Object Editor → Engine Message Board Loop:** When a creator opens an object in the **Object Editor Preview Viewport** and requests a new behavior or component (e.g., *"Add destructible health with debris on break"*), `sag-director` posts a structured `ObjectComponentRequest` to the shared **Engine Message Board** (`.sag/board.jsonl`). The connected CLI agent updates `objects/<archetype_id>/archetype.ron` (and any Tier-1 Blueprint or Tier-2 Rust plugin), runs a headless CoW PIE smoke test, and commits—propagating changes cleanly to every instance.
2. **Instant Plugin Scaffolding (`sag plugin scaffold <name> --genre <kit>`):** Generates a ready-to-compile crate inside `plugins/<name>/` wired to the prebuilt `sag-sdk` cache in `.sag_cache/target/`, avoiding cold Cargo rebuilds.
3. **Pre-Warmed Compilation Cache:** Engine startup pre-compiles `sag-sdk` and core crates for `wasm32-wasip2` once; subsequent plugin edits recompile *only* the thin leaf plugin crate (`~250–450 ms`).
4. **Dual Build Profiles (`sag build`):**
   - `sag run --dev`: Loads `plugins/*` dynamically as sandboxed `.wasm` components (or opt-in `.dll`/`.so` for heavy profiling), retaining hot-reloadable `config_refs`.
   - `sag build --release --target <platform>`: Auto-generates a static plugin registry (`generated_plugins.rs`), bakes `config_refs` into immutable `ConfigHandle(u16)` tables (with opt-in PC mod overrides), and compiles every active plugin directly into the shipping native Rust binary—100% compliant with PlayStation, Xbox, Nintendo Switch, and iOS certification.
5. **Determinism Static Linter (`sag check --determinism`):** Runs custom Clippy lints flagging `std::collections::HashMap`, `SystemTime::now()`, unseeded `rand::thread_rng()`, and platform-divergent trig calls inside simulation plugins before allowing promotion.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **PIE Playtest Mutating the Authored Editor World** | **Critical** | Enforced at the Rust type boundary: `WorldManager` holds `EditorAuthored` behind an immutable read guard while any `Pie*` `WorldInstance` exists; all PIE physics, spawns, damage, and possession writes land exclusively in CoW-forked PIE chunks and are discarded on `StopPie()`. |
| **2** | **Windows MSVC Wasmtime 27 `out_of_gas` `/GS` Stack-Check (`0xc0000409`)** | **High** | Observed during Phase 1 on x86_64 Windows MSVC: triggering a Wasmtime 27 fuel-exhaustion trap inside an infinite loop unwinds through `wasmtime_longjmp_27_0_0`, trips MSVC's `/GS` stack-security cookie check, and aborts the host process with `STATUS_STACK_BUFFER_OVERRUN (0xc0000409)` instead of returning a catchable `Trap::OutOfFuel`. **v2.0 Mitigation:** Upgrade to a patched Wasmtime release and switch the infinite-loop watchdog from synchronous fuel `longjmp` traps to **cooperative epoch interruption / async yield** (`Config::epoch_interruption(true)` + dedicated watchdog thread) so runaway guest loops terminate cleanly without C-runtime stack unwinding. |
| **3** | **All `PlayerStart` Markers Blocked or Missing on PIE Launch** | **High** | `GameMode` validates capsule clearance via `rapier3d` sweep before spawning; if every `PlayerStart` is obstructed or none exist, `GameMode` falls back to spawning the `PlayerController` in a `Spectator` pawn at the viewport camera and emits an actionable warning on the Engine Message Board. |
| **4** | **Orphaned `PlayerController` When Possessed `Pawn` Is Destroyed** | **High** | Entity despawn hooks automatically invoke `Unpossess(controller)` before freeing the pawn's slot, emitting `PossessionChanged(new=None)` so `GameMode` triggers respawn countdown or spectator fallback cleanly with zero dangling `EntityId`s. |
| **5** | **WASM Host-Guest Boundary Overhead on Huge Entity Counts** | **High** | Batch column marshaling (`72-byte EntityBatchRow`, 256–1,024 rows per call) + opt-in native `dylib` mode for heavy dev workloads + static native compilation (`0` FFI cost) in shipping builds. |
| **6** | **Breaking Component Layout Changes (Incompatible Type Change)** | **High** | When a field changes type incompatibly (e.g. `f32` to `Vec3`) without a migration map, `sag-world` logs a structured warning, preserves unaffected archetypes, and cleanly respawns only entities of the broken archetype from `objects/<id>/archetype.ron` + `world/levels/*.ron`. |
| **7** | **Cyclic Parent-Child Hierarchy Inserted by Agent** | **Medium** | `BusIngest` validates acyclicity on every `SetParent` op in O(depth) and rejects cycles with `SAG_E031_HIERARCHY_CYCLE` before touching `HierarchyLevels`. |
| **8** | **CoW Snapshot Memory Spike Under Multi-Window PIE + 100% Churn** | **Medium** | Hard cap on CoW dirty-page slab budget (`320 MB` dev / `64 MB` ship); oldest intermediate history snapshots prune first while keeping active PIE worlds and keyframes intact. |
| **9** | **Floating-Point Divergence Between WASM (Dev) and Native (Ship)** | **Medium** | `rapier3d` `enhanced-determinism` + `libm` pure-Rust math functions enforce identical IEEE-754 rounding; CI runs cross-target tick-hash equivalence checks. |
