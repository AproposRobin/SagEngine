# [TDD-004] AI-First ECS, Gameplay Framework & Hybrid Plugin Runtime (sag-world & sag-plugins)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-004` |
| **Status** | Approved |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | Sagittarius Engine / sag-world & sag-plugins |
| **Last Updated** | Dec 4, 2026 |

## Table of Contents
1. [Executive Summary & Pillars](#1-executive-summary-pillars)
2. [System Architecture & Ownership](#2-system-architecture-ownership)
3. [Data Structures & Memory Budget](#3-data-structures-memory-budget)
4. [Networking & Replication](#4-networking-replication)
5. [Performance & Profiling Targets](#5-performance-profiling-targets)
6. [Tooling & Pipeline Integration](#6-tooling-pipeline-integration)
7. [Edge Cases & Risks](#7-edge-cases-risks)

## 1. Executive Summary & Pillars

**`sag-world`**, **`sag-plugins`**, **`sag-blueprints`**, **`sag-sdk`**, **`sag-config`**, and **`sag-kernel`** form the deterministic simulation, spatial streaming, physics, persistence, and hybrid gameplay execution heart of **Sagittarius Engine v2.0**—engineered to sustain **`100,000–1,000,000+` entities** across seamless multi-kilometer worlds with bit-identical reproducibility across `1` to `32` CPU threads.

1. **Dynamic `65,535`-Component SoA ECS & Write-Only Deferred CoW (`sag-world`):** Lifts all prototype component caps by supporting up to `65,535` dynamic `#[repr(C)] Pod` components (`ComponentId(u16)`) in 64-byte AVX-512/NEON aligned `ChunkPage`s (`16 KiB` standard / `64 KiB` wide-row) backed by `sag_kernel::ChunkSlabAllocator`, `TableGraph` O(1) transitions, `PagedSparseSet<T>` side tables, immutable `EntityId(u64)` handles, and write-only deferred Copy-on-Write (`ChunkColMut<'a, T>`) so read sweeps never trigger false page copies.
2. **True CoW PIE Isolation (`<= 0.5 ms` Fork) Without Blocking Background Edits:** `WorldManager` forks `PieStandalone`, `PieServer`, `PieClient(0..3)`, and `MeshNode(0..M)` `WorldInstance`s via O(1) `Arc<ChunkPage>` + `Arc<SharedStaticPhysics>` refcount bumps (`PieWorldMut` type guard), while allowing background CLI `world.tx` and Object Editor commits to update `EditorAuthored` concurrently via `Arc::make_mut` without disturbing active PIE.
3. **`256m` Cell-Relative Coordinates, Async `WorldCell` Streaming & `WorldPersistenceBackend`:** `WorldPos { cell: IVec3, local: Vec3 }` (`256m` grid cells, `[-128, 128) m` local `f32`) eliminates 32-bit float precision jitter across planetary worlds, streams `256m` spatial cells + distant baked HLOD proxies off-thread, and persists runtime world mutations through a pluggable **`WorldPersistenceBackend`** (`.sag_state/` embedded cell-delta WAL + async fenced MMO cluster database adapter).
4. **First-Class Classic Gameplay Framework:** Genre-agnostic **`GameModeRules`** (server-only resource), **`PlayerStart`** (clearance-swept spawn markers + `1.8m` multi-player `"Play from Here"` ring), **`PlayerController`** (swizzled `NetEntityId` ownership), **`Pawn`**, deterministic **`Possess`/`Unpossess`** (`possession_seq`), and 24-byte `InputFrame` routing into per-pawn **`PawnInputState`**.
5. **Pure-Rust `rapier3d` Behind `PhysicsBackend` + Tiled `NavMesh`:** Decouples simulation physics behind `pub trait PhysicsBackend`. Default `RapierPhysicsBackend` (`enhanced-determinism`) pairs zero-copy **`Arc<SharedStaticPhysics>`** (shared across Editor and all PIE forks—zero full-world rebuilds!) with incremental dynamic island sync (`GlobalTransform` + cell-cluster origin rebasing), `sag-terrain` heightfield tiles, swept **`KinematicCharacterController`**, 2-level `SpatialGrid`, and background-baked tiled `NavMesh`.
6. **3-Tier Hybrid Gameplay Runtime & Windows-Safe Wasmtime `>= 29`:** Combines Tier-1 flat bytecode RON Blueprints (`BlueprintVm` v2), Tier-2 **`wasm32-unknown-unknown` sandboxes on Wasmtime `>= 29.0`** (Cranelift native unwind trampolines + deterministic fuel metering + 50 ms cooperative epoch watchdog permanently eliminating Windows MSVC `0xc0000409` aborts!) over the generic **Zero-Encode L1-Hot `SagColumnView` 16 KiB Chunk Window ABI** (plus opt-in `NativeDylib`), and Tier-3 **Static-Linked Native Rust (`StaticNative`)** in shipping builds—paired with `.rodata` `BakedConfigTable` (`ConfigHandle(u16)`).

## 2. System Architecture & Ownership

### Dynamic ECS, `PhysicsBackend`, `WorldPersistenceBackend` & 3-Tier Runtime Architecture

```mermaid
flowchart TD
  subgraph Kernel["sag-kernel & sag-config Foundation"]
    Pool["Global JobPool (crossbeam-deque Shared Across All PIE Worlds)"]
    Slab["ChunkSlabAllocator (64B-Aligned 16KiB/64KiB Pages) & Paged FrameArenas"]
    Clock["Nanosecond FixedClock (ppm_adjust), ChaCha8 RNG & libm Math"]
    CfgBake["BakedConfigTable (ConfigHandle u16 .rodata + PC Mod Layer)"]
  end

  subgraph WorldMgr["WorldManager & Multi-Scale Streaming (sag-world)"]
    EditorW["EditorAuthored World (Stages 2..5 Paused; Accepts CoW Bus Edits)"]
    PieW["CoW PIE & Mesh WorldInstances (PieWorldMut Type Boundary)"]
    Cells["256m WorldCell Streamer (cell_x_z.ron / .sagcell + Distant HLODs)"]
    Persist["WorldPersistenceBackend (.sag_state Cell-Delta WAL / Async MMO DB)"]
  end

  subgraph EcsAndFramework["Dynamic SoA Storage & Classic Gameplay Framework"]
    Tables["Dynamic ComponentId(u16) ChunkPages + TableGraph + PagedSparseSet"]
    ObjReg["ObjectArchetypeRegistry (ObjectArchetypeId u64 vs EcsTableId u32)"]
    Framework["GameModeRules, PlayerStart, PlayerController, Pawn, Possess & PawnInputState"]
    Phys["PhysicsBackend Trait -> RapierPhysicsBackend (Arc SharedStaticPhysics + Dynamic Islands + Swept KCC + Tiled NavMesh)"]
  end

  subgraph HybridRuntime["3-Tier Hybrid Gameplay Runtime"]
    Tier1["Tier 1: sag-blueprints v2 Flat Vec<BpInstruction> Bytecode VM"]
    Tier2["Tier 2 Dev: Wasmtime >=29 (wasm32-unknown-unknown, Fuel+Epoch, 16KiB SagColumnView) & NativeDylib"]
    Tier3["Tier 3 Ship: StaticNative Zero-Copy SIMD Slice Execution"]
  end

  Pool --> Tables
  Slab --> Tables
  Clock --> Pool
  CfgBake --> Tier1
  CfgBake --> Tier2
  CfgBake --> Tier3
  EditorW -->|"<=0.5ms Arc ChunkPage + SharedStaticPhysics Fork"| PieW
  Cells --> Tables
  Tables --> Persist
  ObjReg --> Tables
  Framework --> Tables
  Tables <--> Phys
  Tier1 -->|"DeferredCommandBuffer"| Tables
  Tier2 -->|"Zero-Encode SagColumnView & CommandStream"| Tables
  Tier3 --> Tables
```

### CoW PIE Lifecycle & Concurrent Background Authoring (`XDRIFT-09` Resolved)
1. **Paused Authoring Baseline:** `EditorAuthored` executes only Stage 1 (`BusAndNetIngest`), incremental `SharedStaticPhysics` / `HierarchyAndAnimSync`, and Stage 8 (`RenderAndAudioExtract`). Simulation Stages `2..5` never tick on `EditorAuthored`.
2. **Sub-Millisecond CoW Fork (`<= 0.5 ms`):** `WorldManager::start_pie(PieLaunchConfig)` clones `Arc<ChunkPage>`, `Arc<EntityMetaPage>`, and `Arc<SharedStaticPhysics>` pointers into `1..N` `WorldInstance`s wrapped in `PieWorldMut<'a>`. Even on a `500,000`-entity open world (`450k` static + `50k` dynamic), forking 4 PIE worlds completes in `< 5 ms` with zero static BVH rebuild.
3. **Non-Blocking Background Commits During PIE:** No global freeze locks `EditorAuthored` during PIE. If a connected CLI agent commits `sag world tx` or the creator edits an `ObjectArchetype` in the Object Editor while PIE runs, `EditorAuthored` forks only the touched chunks via `Arc::make_mut` while active `Pie*` worlds continue ticking on their isolated snapshots undisturbed (`"Restart PIE to test"`).
4. **Multi-Player `"Play from Here"` & `Possess` Flow:** In `CameraHere` mode with `Players: 2..4`, `GameModeRules` projects the viewport camera onto walkable geometry for Player `0` and places Players `1..3` on a clearance-swept `1.8m` ring around Player `0` (falling back to `Spectator` if enclosed). At `FixedSimPre`, `Possess(controller, pawn)` increments `possession_seq` and routes each `PlayerController`'s validated 24B `InputFrame` into its possessed pawn's `PawnInputState`.

### PIE Fork, `GameMode` Spawn & `Possess` Sequence

```mermaid
sequenceDiagram
  participant Dir as sag-director PIE Toolbar
  participant WM as WorldManager
  participant GM as GameModeRules (Server/Standalone)
  participant PC as PlayerController
  participant Pawn as Pawn + PawnInputState

  Dir->>WM: start_pie(PieLaunchConfig)
  WM->>WM: Bump Arc<ChunkPage> & Arc<SharedStaticPhysics> refcounts (<=0.5ms)
  WM->>GM: on_pie_start() -> index PlayerStart markers
  loop For player_index in 0..player_count
    GM->>PC: Spawn PlayerController(player_index, possession_seq=0)
    GM->>GM: Sweep PlayerStart or 1.8m CameraHere ring via PhysicsBackend
    GM->>Pawn: spawn_bundle(default_pawn_archetype) at cleared WorldPos
    GM->>PC: Possess(controller, pawn) -> possession_seq = 1
    PC->>Pawn: Link Pawn.controller, bind camera_socket & zero PawnInputState
  end
  Note over WM,Pawn: Each tick FixedSimPre copies validated InputFrame -> PawnInputState
  Dir->>WM: stop_pie()
  WM->>WM: Drop Pie* WorldInstances & dirty pages (under 3ms - EditorAuthored untouched)
```

### Stateless Lifetime-Free Macro SDK & Zero-Encode `SagColumnView` ABI

Plugins are **100% stateless** (`SagPlugin` holds zero mutable `static` globals; all state resides in `#[sag_component]` columns or `#[sag_resource]` world singletons so rollback and Multi-PIE never leak state). `#[sag_system]` compiles identically to **`wasm32-unknown-unknown`** (`SagColumnView` 16 KiB L1-hot window) in dev and zero-copy native SIMD slices in shipping:

```rust
use sag_sdk::prelude::*;

#[sag_config(path = "configs/dash.ron")]
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct DashConfig {
    #[range(5.0..40.0)] pub impulse_speed: f32,
    #[range(0.1..5.0)]  pub cooldown_sec: f32,
}

#[sag_component(version = 1, replicate = OwnerPredicted)]
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct DashState {
    #[quantize(bits = 12, range = 0.0..10.0)] pub remaining_cd: f32,
    #[quantize(bits = 10, range = 0.0..2.0)]  pub active_timer: f32,
}

#[sag_system(group = FixedSimPlugins, reads = [Pawn, PawnInputState], writes = [DashState, Velocity])]
pub fn tick_dash(ctx: &mut SagSystemCtx, pawns: &[Pawn], inputs: &[PawnInputState], dashes: &mut [DashState], vels: &mut [Velocity]) {
    let cfg: &DashConfig = ctx.config(); // O(1) ConfigHandle(u16) lookup in BakedConfigTable
    let dt = ctx.fixed_dt();
    for i in 0..ctx.len() {
        if !pawns[i].is_possessed() { continue; }
        dashes[i].remaining_cd = (dashes[i].remaining_cd - dt).max(0.0);
        if inputs[i].just_pressed(ACTION_DASH) && dashes[i].remaining_cd <= 0.0 {
            vels[i].linear = inputs[i].wish_dir_3d() * cfg.impulse_speed;
            dashes[i].remaining_cd = cfg.cooldown_sec;
            dashes[i].active_timer = 0.18;
        }
    }
}
```

### Binary `ColumnPatchPlan` Live Schema Migration & Hot-Swap

```mermaid
sequenceDiagram
  participant Agent as Connected CLI Agent
  participant Builder as sag-plugins WasmBuilder (vswhere + .cwasm)
  participant Host as Wasmtime >=29 Host (Fuel + 50ms Epoch)
  participant World as sag-world Binary ColumnMigrator

  Agent->>Builder: sag plugin build player_dash --hot
  Builder->>Builder: Off-thread compile wasm32-unknown-unknown (<300ms) & extract PluginManifest
  Builder->>Host: Fork CoW WorldSnapshot & run 60-tick fuel + epoch watchdog smoke test
  alt Trap or Determinism Violation
    Host-->>Agent: StructuredDiagnostic JSON (0 host aborts - live world untouched)
  else Smoke Test Passes
    Host->>World: Compile binary ColumnPatchPlan (src/dst byte spans + #[renamed_from] + defaults)
    World->>World: Bulk SIMD byte-span migrate affected ChunkPages (<=0.5ms @ 10k entities)
    World-->>Agent: Atomic swap at Stage 1 BusAndNetIngest
  end
```

## 3. Data Structures & Memory Budget

### Core ECS, Coordinate, Physics & Persistence Contracts

#### 1. Immutable `EntityId(u64)`, Disambiguated Archetype IDs & 64B-Aligned `ChunkPage`s
- **`EntityId(u64)`:** `[32-bit slot | 24-bit NonZero gen | 8-bit domain_partition]`. Mutable lock/dormancy flags live in `EntityMeta.flags: u16` inside 4,096-slot `Arc<EntityMetaPage>` CoW pages (`FLAG_TRANSFORM_LOCKED` protects gizmo-placed transforms while permitting archetype propagation; `FLAG_INSTANCE_LOCKED` locks `component_overrides`).
- **`ObjectArchetypeId(u64)` vs. `EcsTableId(u32)`:** `ObjectArchetypeManifest` (`objects/<id>/archetype.ron`, owned by `sag-world` and embedding `sag_assets::OwnedAssetSlots` + `SocketDef` with full `Quat` rotation) uses `ObjectArchetypeId(u64)` (`ArchetypeNetIndex(u32)` on wire), whereas `EcsTableId(u32)` indexes transient runtime SoA tables so adding runtime status components never breaks an entity's visual/asset identity.
- **Separated `ChunkHeader` & Strictly 64B-Aligned `ChunkPage`:**
```rust
#[repr(C, align(64))]
pub struct ChunkPage(pub [u8; 16_384]); // 64 KiB LargeChunkPage when row stride > 256B

pub struct ArchetypeChunk {
    pub entities: Arc<[EntityId]>,                     // CoW entity handle column
    pub len: u16,
    pub capacity: u16,
    pub col_added_ticks: SmallVec<[u64; 16]>,
    pub col_changed_ticks: SmallVec<[u64; 16]>,        // Written ONLY when ChunkColMut derefs mutably
    pub row_dirty_bits: SmallVec<[[u64; 4]; 16]>,      // Per-row change mask for O(1) sag-net delta skip
    pub page: Arc<ChunkPage>,                          // Column 0 guaranteed at offset 0 (64B AVX-512 aligned)
}
```

#### 2. `256m` Cell-Relative Coordinates, `PhysicsBackend` & `WorldPersistenceBackend`
```rust
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct WorldPos {
    pub cell: [i32; 3],   // 256m x 256m x 256m spatial cell coordinate
    pub local: [f32; 3],  // Normalized [-128.0, 128.0)m intra-cell offset (<15nm precision)
}

pub trait PhysicsBackend: Send + Sync {
    fn sync_incremental(&mut self, static_bvh: &Arc<SharedStaticPhysics>, dirty_bodies: &[BodySyncOp]);
    fn step_simulation(&mut self, fixed_dt: f32, pool: &JobPool) -> PhysicsStepEvents;
    fn move_character(&self, static_bvh: &SharedStaticPhysics, kcc: &KccConfig, pose: WorldPos, disp: Vec3) -> KccMoveResult;
    fn cast_ray(&self, static_bvh: &SharedStaticPhysics, origin: WorldPos, dir: Vec3, max_toi: f32, filter: QueryFilter) -> Option<RayHit>;
    fn snapshot_dynamic_state(&self) -> Arc<DynamicPhysicsSnapshot>; // Preserves IslandManager & NarrowPhase warm-start contacts
    fn restore_dynamic_state(&mut self, snap: &DynamicPhysicsSnapshot);
}

pub trait WorldPersistenceBackend: Send + Sync {
    fn append_cell_deltas(&self, epoch: AuthorityLeaseEpoch, tick: u64, deltas: &[CellMutationRecord]) -> PersistResult<()>;
    fn load_cell_state(&self, level_id: &str, cell: [i32; 3]) -> PersistResult<Option<CompressedCellDelta>>;
    fn flush_checkpoint(&self, tick: u64) -> PersistResult<CheckpointDigest>;
}
```

#### 3. Zero-Encode L1-Hot `SagColumnView` WASM Window ABI (Replaces Hardcoded `EntityBatchRow`)
One shared `wasmtime::Engine` (`>= 29.0`, `.cwasm` AOT disk cache) maps a fixed `64 KiB` L1-hot guest exchange window per active plugin instance. For each matching `ArchetypeChunk`, the host copies only queried `reads` + `writes` `Pod` column slices directly into `SagColumnView { component_id: u16, flags: u16, elem_size: u32, guest_offset: u32 }`, invokes `sag_system_exec`, and copies back **only** columns with `FLAG_COL_WRITTEN` set (`0` field-by-field row marshaling, `0` game-specific hardcoded fields).

### Reconciled 6-Column Memory Budgets (`TDD-004` Pools)

Every pool below matches `TDD-001`'s 6-Column Master Memory Table megabyte-for-megabyte:

| Subsystem & Sub-Pool | PC Dev (4-PIE) | PC Shipping | Consoles | Mobile | 250p Standard Server | 1,000p Mesh Node |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EntityMeta` CoW Pages & `PagedSparseSet`s** | `64 MB` | `32 MB` | `48 MB` | `16 MB` | `48 MB` | `64 MB` |
| **`16/64 KiB` `ChunkPage` Slab Pool (`ChunkSlabAllocator`)** | `384 MB` | `192 MB` | `288 MB` | `64 MB` | `192 MB` | `256 MB` |
| **PIE Forks, CoW Snapshot Ring & `.sag_state` Cell WAL** | `320 MB` | `64 MB` | `128 MB` | `32 MB` | `96 MB` | `128 MB` |
| **Per-Worker Paged `FrameArena`s (`4 MB x N`)** | `64 MB` | `32 MB` | `48 MB` | `16 MB` | `48 MB` | `64 MB` |
| **Subtotal — ECS Worlds, CoW, Arenas & Cell WAL** | **`832 MB`** | **`320 MB`** | **`512 MB`** | **`128 MB`** | **`384 MB`** | **`512 MB`** |
| **`SharedStaticPhysics` BVH + Terrain Heightfields** | `128 MB` | `56 MB` | `80 MB` | `28 MB` | `80 MB` | `112 MB` |
| **Dynamic `PhysicsBackend` Islands, KCC & Contact Snaps** | `128 MB` | `48 MB` | `72 MB` | `24 MB` | `80 MB` | `96 MB` |
| **Tiled `NavMesh` & 2-Level `SpatialGrid`** | `64 MB` | `24 MB` | `40 MB` | `12 MB` | `32 MB` | `48 MB` |
| **Subtotal — Physics & NavMesh (`TDD-004/007`)** | **`320 MB`** | **`128 MB`** | **`192 MB`** | **`64 MB`** | **`192 MB`** | **`256 MB`** |
| **Tier-2 `wasmtime >= 29` Dev Sandboxes (`16–64 MB`/plug)** | `256 MB` | `0 MB` | `0 MB` | `0 MB` | `0 MB` | `0 MB` |
| **Tier-1 `BlueprintVm` Bytecode (`8 MB`) + `BakedConfigTable` (`8 MB`)** | `16 MB` | `16 MB` | `16 MB` | `8 MB` | `16 MB` | `16 MB` |
| **Subtotal — Sandboxes, Blueprints & Configs** | **`272 MB`** | **`16 MB`** | **`16 MB`** | **`8 MB`** | **`16 MB`** | **`16 MB`** |

## 4. Networking & Replication

`sag-world` and `sag-sdk` supply the exact deterministic, zero-hash primitives required by both `sag-net-standard` and `sag-net-mesh` (`TDD-006`):

- **Closed `ReplicationMode` & `#[quantize]` Grammar:** `sag-sdk-macros` validates `replicate = None | ServerOnly | OwnerOnly | OwnerPredicted | ServerAuthoritative` at compile time and emits bit-packed `QuantizeCodec` implementations from field-level `#[quantize(...)]` attributes.
- **Unified `PlayerController` & Per-Pawn `PawnInputState`:** `PlayerController` stores `Option<EntityId>` locally and swizzles automatically to `Option<NetEntityId>` on the wire via `sag-net`'s O(1) `NetIdMap`. Incoming 24B `InputFrame`s (`possession_seq`-checked) populate `PawnInputState` so `OwnerPredicted` client `PredictionIsland` replays, 4-window PIE, 250p standard servers, and 1,000p mesh worker shards run identical gameplay systems.
- **Tick-Granular Row Dirty Tracking & Bit-Exact Rollback:** `col_changed_ticks` + `row_dirty_bits` allow `sag-net` to skip clean chunks and rows in O(1) against any client's `last_acked_tick`. Full-world Lockstep and Timeline Revert restore `Arc<ChunkPage>`s, `PagedSparseSet<BpEntityRuntime>`, and `DynamicPhysicsSnapshot` (preserving Rapier `IslandManager` and `NarrowPhase` warm-start contacts), while `state_hash()` updates incrementally via a dirty-chunk Merkle `blake3` tree.

## 5. Performance & Profiling Targets

| Benchmark / Operation | Target | Hard Ceiling | Verification Condition |
| :--- | :---: | :---: | :--- |
| **Full 8-Stage Tick (`100k` Dynamic Entities, 8 Cores)** | `<= 2.50 ms` | `4.00 ms` | Includes `HierarchySync`, incremental Rapier, KCC, `SpatialGrid` & bytecode `BlueprintVm`; bit-identical `state_hash()` across `1/4/8/16` threads |
| **Pure SoA SIMD Column Sweep (`100k` Entities, 8 Cores)** | `<= 0.45 ms` | `1.00 ms` | 64-byte aligned `ChunkPage` slices (`StaticNative`) |
| **CoW PIE Fork (`500k` Entities: `450k` Static + `50k` Dynamic)** | `< 5.00 ms` | `12.00 ms` | `< 0.5 ms` @ `10k` entities; zero `SharedStaticPhysics` rebuild |
| **CoW Snapshot Commit (`100k` Entities, Dirty-Page Ref Bump)** | `<= 0.12 ms` | `0.35 ms` | Lazy Merkle `state_hash()` over dirty chunks only |
| **`SagColumnView` WASM Window Overhead vs. Native** | `<= 1.35x` | `1.80x` | L1-hot `64 KiB` window (`0` readback on clean columns); `1.0x` in `StaticNative` |
| **Incremental `wasm32-unknown-unknown` Rebuild & Smoke Swap** | `<= 350 ms` | `750 ms` | Pre-warmed `sag-sdk` rlib + `.cwasm` cache + auto `vswhere` linker |
| **Binary `ColumnPatchPlan` Live Schema Migration (`10k` Entities)** | `<= 0.50 ms` | `2.00 ms` | Direct byte-span copies (`0` JSON round-trips) |
| **Async `256m` `WorldCell` Link at `BusAndNetIngest`** | `<= 0.10 ms` | `0.25 ms` | Off-thread `.ron`/`.sagcell` parse + pre-built chunk page attach |

## 6. Tooling & Pipeline Integration

1. **Object Editor -> `ArchetypeRegistry::propagate`:** Adding/modifying components or sockets on `objects/<id>/archetype.ron` migrates all matching `EditorAuthored` instances via `TableGraph` while preserving `FLAG_TRANSFORM_LOCKED` poses and explicit `component_overrides` bitmasks.
2. **Pre-Warmed `wasm32-unknown-unknown` Toolchain & Auto-MSVC Discovery:** `sag-plugins` pre-warms `sag-sdk` artifacts in `.sag_cache/target/` and resolves Windows MSVC `link.exe` via `vswhere` / cached host proc-macros so `sag plugin build --hot` works out-of-the-box from desktop Explorer launches.
3. **3-Mode Execution Profiles (`sag run` / `sag build`):**
   - `WasmSandbox` (default dev): Maximum crash/loop isolation (`wasmtime >= 29` fuel + 50 ms epoch watchdog).
   - `NativeDylib` (`sag run --dev --native-plugins`): Zero-copy pointer pass for heavy profiler sessions (`std::panic::catch_unwind` guarded).
   - `StaticNative` (`sag build --release`): Generates static registration glue, embeds `.rodata` `BakedConfigTable` (`ConfigHandle(u16)`), and links all plugins into one cert-compliant native executable.
4. **Determinism Static Linter (`sag check --determinism`):** Flags `HashMap`/`HashSet`, `SystemTime`, `thread_rng`, stateful plugin globals, and non-`libm` float transcendentals in simulation crates.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Windows MSVC Wasmtime `/GS` Stack-Cookie Abort (`0xc0000409`) on Fuel Trap** | **Critical** | Upgrades `wasmtime` to **`>= 29.0`** (native Cranelift unwind trampolines instead of C `longjmp`) paired with deterministic fuel metering + 50 ms cooperative `epoch_interruption` watchdog; Windows CI fuel-trap test runs un-ignored on every build. |
| **2** | **False Copy-on-Write Duplicating 100% of World Chunks Every Tick** | **Critical** | `ChunkColRef<'a, T>` never touches `Arc` refcounts; `ChunkColMut<'a, T>` invokes `Arc::make_mut` and stamps `col_changed_ticks` strictly on actual mutable dereference. |
| **3** | **Full Rapier3D World Rebuild Hitch on Projectile Spawn / Despawn** | **Critical** | Deletes `rebuild_from_world`: static geometry lives in immutable `Arc<SharedStaticPhysics>`, and dynamic bodies insert/remove incrementally in O(1) using `GlobalTransform` + cell-cluster origin rebasing. |
| **4** | **Rollback Divergence After `restore_snapshot` on Active Contacts or Blueprints** | **High** | `WorldSnapshot` captures `DynamicPhysicsSnapshot` (warm-start `NarrowPhase` impulses + `IslandManager`) and ECS-stored `PagedSparseSet<BpEntityRuntime>`, while plugins are enforced stateless. |
| **5** | **Cross-Platform Float Drift (`Windows msvcrt` vs. `Linux glibc` vs. `wasm32`)** | **High** | Routes all simulation trig/quat/slerp transcendentals through `sag_kernel::math` (`libm`) and canonicalizes `-0.0` / `NaN` bit patterns before hashing or network quantization. |
| **6** | **All `PlayerStart`s Obstructed or Possessed `Pawn` Destroyed Mid-Tick** | **High** | Blocked `PlayerStart`s fall back cleanly to `Spectator` + Message Board warning; entity despawn hooks invoke `Unpossess` (`possession_seq += 1`) before slot recycle so `PlayerController` never holds a dangling `EntityId`. |
| **7** | **Corrupted `.sag_state/` Cell WAL on Power Loss or Node Crash** | **Medium** | Every WAL record in `WorldPersistenceBackend` carries a `CRC32C`/`BLAKE3` frame header and monotonic `AuthorityLeaseEpoch` + `tick`; truncated tail frames roll back cleanly to the last valid commit boundary. |
