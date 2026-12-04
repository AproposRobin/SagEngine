# [TDD-001] Sagittarius Engine

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-001` |
| **Status** | Draft |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | AIGameEngine / Core |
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

**Project SA** (*Sagittarius A\**, where the engine name comes from) is an uncompromised modern game engine designed so creators require **zero coding knowledge**—while keeping **100% real, clean, human-editable Rust code** underneath every system.

Traditional game engines (Unity, Unreal, Godot) retrofitted with external MCP wrappers still saddle both humans and AI agents with decades of legacy editor friction: multi-second domain reloads, sprawling Content Browsers, opaque binary prefabs, cluttered 50-field component inspectors, and non-deterministic play-in-editor loops. **Sagittarius Engine v2.0** removes that friction from the ground up. A creator opens `Sagittarius.exe`, clicks **Open Engine for Connect**, attaches their preferred CLI coding agent (Antigravity, Claude Code, Codex, or a local CLI agent), directs the world through a clean modern viewport and shared **Engine Message Board**, refines object archetypes in an isolated **Object Editor Preview Viewport**, and playtests instantly in true isolated **Play-In-Editor (PIE)**—including multi-window local multiplayer.

### Core Design Pillars (v2.0)

1. **Zero Coding Required, 100% Real Rust Underneath** — Creators express game rules, level layouts, and component changes visually and in plain English; connected CLI coding agents author clean, idiomatic, git-friendly Rust plugins, declarative blueprints, and deterministic RON manifests that any human engineer can also inspect or edit directly.
2. **Open Engine for Connect & Shared Engine Message Board** — No brittle API-key chatboxes embedded inside the renderer. Creators click **Open Engine for Connect** in `Sagittarius.exe` to expose a secure loopback IPC session (`127.0.0.1:0` in `.sag_cache/daemon.json`) and attach any CLI coding agent. Human intent and agent execution synchronize through the shared **Engine Message Board** (`.sag/board.jsonl` + live IPC stream + dockable viewport panel) carrying Game/Level Direction Prompts, Reviser notifications, Object Editor component requests, volume updates, and verified batch commits.
3. **Modern Viewport-Only Workspace with Dockable Panels (Zero Content Browser)** — `Sagittarius.exe` presents a sleek, unobstructed 3D engine viewport backed by ImGui-style dockable and moveable panels (`egui_dock`). There is **no traditional Content Browser, folder tree, or table of contents**. Every mesh, texture, audio clip, and shared config is **owned directly by its object archetype** (`objects/<archetype_id>/`). Clicking an object reveals brief, mild object identity only; entering explicit **Transform Mode** activates an interactive **3D Viewport Gizmo** plus a transient dockable `Location / Rotation / Scale` panel.
4. **Isolated Object Editor Preview Viewport** — Any object archetype opens in a dedicated, isolated 3D preview viewport (inspired by Unreal's Blueprint `AActor` viewport—without requiring coding or node graphs) to inspect or swap owned assets, tune attached shared configs, inspect existing components, and add or request new components that propagate cleanly across all instances of that archetype.
5. **True Play-In-Editor (PIE), Classic Gameplay Framework & Multi-Window Multiplayer** — Uncompromised engine foundations from day one: non-retained isolated PIE world forks (**Play from Player Start** / **Play from Here**, cleanly discarded on Stop so playtesting never mutates the authored level), first-class **`GameMode`**, **`PlayerStart`**, **`PlayerController`**, **`Pawn`/`Character`**, **`Possess`/`Unpossess`**, and **Multi-Window PIE** opening `1..4` simultaneous visual windows on a shared GPU device to test multiplayer live.
6. **Universal CLI Agent Accessibility & Two-Tier Authoring** — Progressive Schema Discovery (`< 1 KB` root manifest), Tier-1 Declarative Logic Blueprints (RON/JSON, `< 1 ms` validation), and Tier-2 Lifetime-Free Macro Rust/WASM SDK empower frontier coding agents and compact local CLI agents alike.
7. **Dual-Mode Perception & Art-Source Agnostic Ownership** — Symbolic spatial probes (reachability, sightlines, clearances, clipping) pair with on-demand Multi-Pass Agent Vision captures. Semantic parametric proxies let levels boot immediately while drop-in human `.glb`/`.ktx2`/`.wav` overrides replace object-owned assets seamlessly without breaking physics or gameplay.
8. **Object-Attached Shared Configs & Deterministic Release Baking** — Gameplay tuning (movement speed, gravity, cooldowns, recoil, economy) lives in schema-validated shared configs referenced by archetypes via `config_refs` with `human_tuned` lock protection. Shipping builds bake configs into read-only `ConfigHandle(u16)` structs by default (anti-tamper, multiplayer determinism, console cert), with opt-in moddable overrides for PC.

### Locked Architectural Decisions (v2.0)

| Decision Area | Locked v2.0 Specification | Deep-Dive TDD |
| :--- | :--- | :--- |
| **Product Distribution Model** | Standalone native GUI binary (`Sagittarius.exe`, `windows_subsystem = "windows"`, Startup Project Launcher, `%APPDATA%\SagittariusEngine\`) paired with `sag.exe` CLI for connected agents | `TDD-001`, `TDD-003` |
| **Agent Connection & Collaboration** | **Open Engine for Connect** (`sag connect`, loopback TCP `127.0.0.1:0` in `.sag_cache/daemon.json`) + **Shared Engine Message Board** (`.sag/board.jsonl` + live IPC stream + dockable panel) | `TDD-002` |
| **Viewport & Panel Architecture** | **Modern Viewport-Only Workspace** using ImGui-style dockable/moveable panels (`egui_dock`), zero Content Browser/folder tree, mild object identity, explicit **Transform Mode** (3D Gizmo + transient `Location/Rotation/Scale` panel) | `TDD-003` |
| **Object Authoring Surface** | **Isolated Object Editor Preview Viewport** per `ObjectArchetype` (studio preview stage, owned assets, shared configs, component list, `+ Add / Modify Component` requests to the Message Board) | `TDD-003`, `TDD-004`, `TDD-005` |
| **Asset Ownership Model** | **Object-Owned Asset Model** (`objects/<archetype_id>/` + `overrides/`): meshes, textures, audio, sockets, and colliders belong directly to their archetype; parametric proxies auto-upgrade on `.glb`/`.ktx2`/`.wav` drop-in | `TDD-004`, `TDD-005` |
| **PIE & Gameplay Framework** | **True Isolated CoW PIE World Forks** (**Play from Player Start** / **Play from Here**, discarded on Stop) + first-class **`GameMode`**, **`PlayerStart`**, **`PlayerController`**, **`Pawn`/`Character`**, **`Possess`/`Unpossess`** + **Multi-Window PIE** (`1..4` windows) | `TDD-003`, `TDD-004`, `TDD-006` |
| **Authoring & Runtime Core** | Custom Archetypal SoA ECS (`sag-world`) with CoW snapshots + Two-Tier Authoring (Tier-1 RON Blueprints + Tier-2 Macro Rust/WASM SDK) + proven crates (`wgpu 23`, `rapier3d`, `wasmtime`, `kira`, `winit 0.30`, `egui 0.30`) | `TDD-002`, `TDD-004`, `TDD-005` |
| **Canonical On-Disk Storage** | **100% Deterministic Text Manifests (RON/TOML/MD/JSONL)** (`objects/`, `volumes/`, `world/`, `blueprints/`, `configs/`, `plugins/`, `.sag/board.jsonl`) + gitignored `.sag_cache/` | `TDD-002`, `TDD-004` |

### v1 Prototype → v2.0 Realignment Delta Table

Phase 1 built and verified our 14-crate Rust workspace core (achieving **6,673 ticks/sec** headless simulation throughput). **v2.0** preserves every proven low-level engine foundation while decisively replacing early prototype UX experiments with an uncompromised, modern architecture:

| Capability Area | Verified v1 Prototype Baseline (14 Crates) | v2.0 Realignment Status | v2.0 Target Architecture |
| :--- | :--- | :--- | :--- |
| **Custom Archetypal ECS & CoW Snapshots (`sag-world`)** | Verified at **6,673 ticks/sec** headless; 16 KiB SoA chunks, depth-bucketed hierarchy | **Carries Forward + Extended** | Extended with isolated `WorldInstance` PIE forks, `ObjectArchetype` propagation, and first-class Gameplay Framework |
| **Physics, Audio & Renderer (`rapier3d`, `kira`, `wgpu 23`)** | Forward+ PBR, triplanar parametric proxies, `enhanced-determinism` physics, `R32Uint` picking | **Carries Forward + Extended** | Extended with 3D Transform Gizmo render/picking pass, Object Editor Preview target, and Multi-Window PIE surfaces on shared `wgpu::Device` |
| **Hybrid Plugin Runtime (`sag-plugins`)** | WIT/WASM sandbox (`wasmtime`), lifetime-free Rust macros, static AOT shipping compilation | **Carries Forward + Hardened** | Retains clean human- & agent-editable Rust crates; adds cooperative epoch interruption for Windows MSVC Wasmtime safety |
| **Loopback TCP Daemon & `sag.exe` CLI (`sag-bus`)** | Loopback TCP JSON-RPC 2.0 (`127.0.0.1:0`), Progressive Schema Discovery, Tier-1 Blueprints, Probes, `LockGuard` | **Carries Forward + Rebuilt Collaboration** | Adds **Open Engine for Connect** handshake (`sag connect`) and **Shared Engine Message Board** (`.sag/board.jsonl` + live IPC `sag board`) |
| **AI Interaction Surface** | Single-shot in-viewport HTTP API-key chatbox + multi-provider credential panel | **Removed / Replaced** | Replaced entirely by **Open Engine for Connect** + **Shared Engine Message Board** driving any external CLI coding agent |
| **Viewport UI & Object Editing (`sag-director`)** | Fixed overlay panels + always-on inspector transform sliders | **Rebuilt for v2.0** | Modern viewport-only layout with **`egui_dock` dockable panels**, mild object identity, explicit **Transform Mode** (3D Gizmo + transient panel), and **Object Editor Preview Viewport** |
| **Asset Organization** | Flat `assets/slots.ron` + `assets/overrides/` directory | **Rebuilt for v2.0** | **Object-Owned Asset Model** (`objects/<archetype_id>/` + `overrides/`) with **zero Content Browser / folder tree** |
| **Playtesting & Multiplayer Verification** | In-place playtest toggle mutating live scene; single-process headless net harness only | **Rebuilt + Extended** | **True Non-Retained PIE World Forks** (`Play from Player Start` / `Play from Here`, clean discard on Stop), **`GameMode`/`PlayerStart`/`PlayerController`/`Pawn`/`Possess`**, and **Multi-Window Visual MP PIE** alongside headless `SimNetBus` |
| **Informative Volumes, Revisers, Configs & Change-Ledger** | `Smart|Objects|Volumes` picking, "+ Place Volume Here", Reviser auto-resolve, `config_refs` + `ConfigHandle(u16)` baking | **Carries Forward** | Integrated cleanly into dockable panels and connected to the Shared Engine Message Board |

### Delivery Phases

| Phase | Target Scope | Key Deliverables |
| :--- | :--- | :--- |
| **Phase 1 (v1 Core — Verified)** | 14-Crate Rust Core Foundation | `sag-world` CoW ECS (**6,673 ticks/sec**), `wgpu 23` Forward+ PBR, `rapier3d`, `sag-plugins` WASM/AOT, loopback TCP `sag-bus`, standalone `Sagittarius.exe` + `sag.exe` |
| **Phase 2 (v2.0 Realignment Core)** | Modern Dockable UX, Connect + Message Board, Object Editor & True PIE | **Open Engine for Connect** + `.sag/board.jsonl` Message Board, `egui_dock` workspace, Explicit 3D Transform Gizmo + transient panel, Isolated **Object Editor Preview Viewport**, Object-Owned Archetypes, **True Isolated PIE** + `GameMode`/`PlayerStart`/`PlayerController`/`Pawn`/`Possess` |
| **Phase 3 (Multi-Window MP PIE & `sag-net`)** | PC • Visual & Headless Multiplayer | Multi-Window PIE (`1..4` simultaneous windows on shared `wgpu::Device`), Gameplay Framework replication (`Possess`/`Unpossess`), `#[sag_component(replicate)]`, Volume-aware interest management, headless `SimNetBus` |
| **Phase 4 (Multi-Platform & Shipping)** | Mobile (iOS/Android) • Consoles (PS/Xbox/Switch) | Static AOT native plugin linking (zero JIT/dylib), Console RHI backends, Cooked Object-Owned Asset & `ConfigHandle(u16)` bundles, certification compliance |

## 2. System Architecture & Ownership

### Core Technical Stack

- **Core Language:** Rust (memory-safe, zero-cost abstractions, fearless concurrency, `no_std`-compatible simulation core, 100% real human-editable game code underneath).
- **Distribution Binaries:** Standalone native GUI binary (`Sagittarius.exe`, built with `windows_subsystem = "windows"` and Startup Project Launcher) paired with `sag.exe` CLI for connected external CLI coding agents; user-local launcher and dock-layout state lives in `%APPDATA%\SagittariusEngine\`.
- **Architecture:** Custom Data-Oriented Archetypal SoA ECS with CoW `WorldInstance` isolation (Authored Editor World vs. 1..N PIE World Forks), Classic Gameplay Framework (`GameMode`, `PlayerStart`, `PlayerController`, `Pawn`/`Character`, `Possess`/`Unpossess`), Depth-Bucketed Hierarchy, Lock-Free Work-Stealing Worker Pool, Deterministic Fixed-Timestep Simulation.
- **Composed Low-Level Crates (Behind Engine Traits):** `wgpu 23` (multi-viewport / multi-window RHI), `rapier3d` (`enhanced-determinism`), `wasmtime` (WASM Component Model sandbox), `kira` (audio), `winit 0.30` (multi-window/input), `egui 0.30` + `egui_dock` (ImGui-style dockable viewport panels).
- **Target Platforms:** PC (Windows, Linux, macOS), Mobile (iOS, Android), Consoles (PlayStation, Xbox, Nintendo).

### Layered Subsystem Architecture

```mermaid
flowchart TD
  subgraph Workspace["Modern Viewport Workspace (sag-director / Sagittarius.exe)"]
    MainVP["Main Level Viewport + 3D Transform Gizmo (wgpu 23)"]
    DockUI["Dockable Panels: Message Board, Volumes, Revisers, Ledger (egui_dock)"]
    ObjEd["Isolated Object Editor Preview Viewport (Single Archetype Stage)"]
    PieWin["Multi-Window PIE Surfaces (1..4 Live Windows on Shared GPU)"]
  end

  subgraph AgentLayer["Connected CLI Coding Agent (Zero In-Engine API Keys)"]
    CliAgent["External CLI Coding Agent (Antigravity / Claude Code / Codex / Local)"]
    SagCli["sag.exe CLI (connect, board, discover, probe, world tx, pie)"]
  end

  subgraph ControlPlane["Engine Connect & Message Board (sag-bus)"]
    Connect["Open Engine for Connect Handshake (127.0.0.1:0)"]
    Board["Shared Engine Message Board (.sag/board.jsonl + Live IPC)"]
    TxLog["Atomic CommandBus, LockGuard & Change-Ledger"]
    Percept["Progressive Schema, Symbolic Probes & Vision Broker"]
  end

  subgraph Runtime["Sagittarius Runtime Core (Rust)"]
    AuthWorld["Authored Editor World & ObjectArchetypes (sag-world)"]
    PieWorld["Isolated CoW PIE World Forks + Gameplay Framework"]
    Jobs["Work-Stealing DAG Scheduler (sag-kernel)"]
    BP["Tier-1 Declarative Blueprint VM (sag-blueprints)"]
    Cfg["Shared Config Store & Release Baker (sag-config)"]
    Assets["Object-Owned Asset Slots & Forward+ PBR (sag-assets / sag-render)"]
  end

  subgraph Plugins["Hybrid Plugin Runtime (sag-plugins)"]
    CorePlug["Core Native Plugins (Render, Rapier3D, Kira, Net)"]
    WasmPlug["Tier-2 Real Rust/WASM Gameplay Crates (plugins/)"]
  end

  DockUI <-->|"Prompts, Revisers, Component Requests, Ack"| Board
  ObjEd -->|"Owned Assets, Configs, Component Requests"| Board
  ObjEd -->|"Archetype Edits"| TxLog
  MainVP -->|"Explicit Transform Mode / Volumes"| TxLog
  MainVP -->|"Play from Start / Here / Multi-Window"| PieWorld
  CliAgent <--> SagCli
  SagCli <-->|"Loopback TCP + Session Token"| Connect
  Connect <--> Board
  Connect <--> TxLog
  Connect <--> Percept
  TxLog --> AuthWorld
  TxLog --> BP
  TxLog --> Cfg
  TxLog --> WasmPlug
  AuthWorld -->|"O(dirty-chunk) CoW Fork on Play"| PieWorld
  Percept --> AuthWorld
  Jobs --> AuthWorld
  Jobs --> PieWorld
  Jobs --> BP
  Jobs --> CorePlug
  Jobs --> WasmPlug
  Assets --> CorePlug
  CorePlug --> MainVP
  CorePlug --> ObjEd
  CorePlug --> PieWin
```

### Subsystem Ownership Matrix & TDD Map

| Crate | Primary Responsibility | Owned By Spec |
| :--- | :--- | :--- |
| `sag-bus` | **Open Engine for Connect** loopback daemon, **Shared Engine Message Board** (`.sag/board.jsonl` + IPC), `sag.exe` CLI, Progressive Schema Discovery, Two-Tier Blueprint/Rust validation, Dual-Mode Perception, `LockGuard` | `TDD-002` |
| `sag-director` | Modern viewport-only `wgpu` + `egui_dock` workspace, **Open Engine for Connect** UI, Message Board dock, brief object identity, explicit **Transform Mode** (3D Gizmo + transient panel), **Object Editor Preview Viewport**, **True PIE & Multi-Window Launcher**, Informative Volumes, Revisers & Change-Ledger | `TDD-003` |
| `sag-kernel` & `sag-world` | Work-stealing DAG scheduler, Archetypal 16 KiB SoA ECS, CoW Snapshot Ring, isolated `WorldInstance` PIE forks, Classic Gameplay Framework (`GameMode`, `PlayerStart`, `PlayerController`, `Pawn`/`Character`, `Possess`/`Unpossess`), `ObjectArchetype` propagation | `TDD-004` |
| `sag-plugins` | Hybrid WIT/WASM Component sandbox (`wasmtime` w/ cooperative epoch interruption), lifetime-free Rust macro SDK, static AOT shipping compilation | `TDD-004` |
| `sag-assets` & `sag-render` | `wgpu 23` Forward+ PBR renderer, **Object-Owned Asset Model** (`objects/<archetype_id>/`), Parametric Proxies, 3D Gizmo render/pick pass, isolated **Object Editor Preview** stage, Multi-Window PIE surfaces, Multi-Pass Agent Vision | `TDD-005` |
| `sag-net` *(Optional Plugin)* | Gameplay Framework replication (`GameMode`, `PlayerController`, `Pawn`, `Possess`/`Unpossess`), Multi-Window visual MP PIE local transport, `#[sag_component(replicate)]` codegen, CoW prediction/reconciliation, headless `SimNetBus` | `TDD-006` |

### Deterministic Tick Graph (8-Stage Parallel DAG)

Each active `WorldInstance`—the **Authored Editor World** (simulation paused during editing; ingest + hierarchy + render active) or any **1..N Isolated PIE World Forks**—runs the exact same deterministic 8-stage DAG:

| Order | Tick Group | Cadence | Ownership & Parallelism |
| :--- | :--- | :--- | :--- |
| 1 | `BusIngest` | Per Frame | Applies atomic `sag-bus` transactions to Authored World, `HumanLocked` checks, archetype/config hot-reloads, raw window input |
| 2 | `FixedSimPre` | Fixed (`60 Hz`) | Routes `InputFrame` through `PlayerController` to possessed `Pawn`, processes `GameMode` lifecycle & `Possess`/`Unpossess` events, advances deterministic tick & seeded RNG |
| 3 | `FixedSimBlueprints` | Fixed (`60 Hz`) | Executes Tier-1 Declarative Logic Blueprints across parallel archetype batches |
| 4 | `FixedSimPlugins` | Fixed (`60 Hz`) | Executes Tier-2 real Rust/WASM gameplay plugin systems via read/write DAG |
| 5 | `FixedSimPhysics` | Fixed (`60 Hz`) | Runs `rapier3d` (`enhanced-determinism`), Swept CCD, updates Spatial Index |
| 6 | `HierarchySync` | Post-Sim | Lock-free depth-bucketed `LocalTransform` to `GlobalTransform` sweep |
| 7 | `ReplicationAndObs` | Fixed / Post-Sim | *(MP / PIE)* Delta encode/decode + CoW Snapshot commit + `sag-prof` frame digest |
| 8 | `RenderExtract` | Uncapped | Double-buffered render proxy copy to `wgpu 23` Main Viewport, Object Editor Preview target, and active PIE window surfaces |

### End-to-End Closed-Loop Iteration Flow

```mermaid
sequenceDiagram
  participant Creator as Creator (Zero Coding Needed)
  participant Viewport as Sagittarius Viewport (sag-director)
  participant Bus as sag-bus (Connect & Message Board)
  participant Agent as Connected CLI Coding Agent
  participant World as sag-world (Authored & CoW PIE)

  Creator->>Viewport: Click Open Engine for Connect
  Viewport->>Bus: Bind 127.0.0.1:0 and write .sag_cache/daemon.json
  Agent->>Bus: sag connect --agent cli_agent
  Bus-->>Viewport: Show Connected status badge
  Creator->>Viewport: Post Level Direction Prompt or Object Component Request
  Viewport->>Bus: Append message to .sag/board.jsonl and stream IPC event
  Bus-->>Agent: Deliver message via sag board watch
  Agent->>Bus: sag discover, sag schema, sag probe and edit Rust/Blueprints
  Agent->>Bus: sag world tx --verify 300
  Bus->>World: Fork CoW Snapshot and run 300-tick headless verification
  World-->>Bus: Spatial Probes + GameMode/Possess Invariants PASS
  alt Verification Failed
    Bus-->>Agent: Structured JSON diagnostics and auto-rollback
  else Verification Passed
    Bus->>World: Commit atomically to Authored World and record ChangeBatchId
    Bus->>Viewport: Stream BatchCommitted to Engine Message Board and glow diffs
    Creator->>Viewport: Click Play from Player Start (or Multi-Window PIE)
    Viewport->>World: Fork isolated PIE World(s) via CoW Snapshot
    Creator->>Viewport: Playtest live and click Stop PIE
    Viewport->>World: Discard PIE fork completely (Authored World untouched)
  end
```

## 3. Data Structures & Memory Budget

### Core Data-Oriented Layouts

- **Generational `EntityId(u64)`:** `[0..32]` index, `[32..56]` generation, `[56..60]` partition, `[60..64]` flags (`Replicated`, `Persistent`, `HumanLocked`, `UnreviewedChange`).
- **Archetypal 16 KiB SoA Chunks:** 64-byte cache-line aligned component columns for AVX2/NEON vectorization; sparse-set side tables for high-churn tags and relationships (`NoteAttachedTo`, `InsideVolume`, `PossessedBy`).
- **CoW `WorldInstance` Isolation (True PIE):** Both the **Authored Editor World** and every **PIE World Fork** share immutable chunk pages via reference-counted page tables (`Arc`-style CoW chunks). Launching **Play from Player Start**, **Play from Here**, or **4-Window Multiplayer PIE** forks the world in O(page-table) time (`< 15 ms`) with zero deep-copy stall; pressing **Stop PIE** simply drops the fork's page table so the Authored World is guaranteed 100% uncorrupted.
- **Classic Gameplay Framework Handles:** First-class `GameModeId`, `PlayerStartId`, `PlayerControllerId`, and `PawnId` components/resources provide decoupled input/camera ownership and clean `Possess(controller, pawn)` / `Unpossess(controller)` runtime transitions (detailed in `TDD-004` and `TDD-006`).
- **Object-Owned Archetypes & Shared Config Baking:** Every entity type is defined by an `ObjectArchetype` (`objects/<archetype_id>/archetype.ron`) owning its component stack, mesh/texture/audio asset slots, collider/socket contracts, and shared `config_refs: Vec<String>`. Release cooking compiles shared configs into read-only `ConfigHandle(u16)` structs by default (anti-tamper, determinism, console cert), with opt-in moddable PC overrides.
- **Canonical On-Disk Project Tree (100% Deterministic Text, Zero Content Browser):**

```text
%APPDATA%/SagittariusEngine/       # User-local (never in git): recent_projects.json, dock_layout.ron

my_game/
  project.sag.ron                  # Engine version, default GameMode, enabled plugins, platform profiles
  .sag/
    board.jsonl                    # Shared Engine Message Board (prompts, revisers, component requests, agent status)
    AGENT_QUICKSTART.md            # <400-token onboarding cheat sheet for any CLI coding agent
  objects/<archetype_id>/          # Object-Owned Archetypes (replaces traditional Content Browser)
    archetype.ron                  # Component stack, owned asset slot contracts, shared config_refs
    overrides/                     # Drop-in human .glb, .ktx2/.png, .wav/.ogg replacements
  volumes/<vol_id>/                # volume.ron (3D shape/constraints), brief.md, refs/*.png
  world/
    levels/<id>.ron                # Authored entities (immutable during PIE), PlayerStarts, GameMode ref, HumanLocked
    revisers/<rev_id>.ron          # Persistent 3D-anchored Reviser threads
  blueprints/*.ron                 # Tier-1 schema-validated logic (FSMs, abilities, triggers)
  configs/*.ron                    # Shared tuning configs with human_tuned lock markers
  plugins/<name>/                  # Tier-2 clean, human- & agent-editable Rust/WASM gameplay crates
  .sag_cache/                      # Gitignored: daemon.json, compiled .wasm, cooked GPU cache, change-ledger
```

### Platform Resident Memory Ceilings

| Subsystem | v2 PC Dev (Bridge, ObjEd & 4-Win PIE) | PC Shipping (Min-Spec 8 GB) | Consoles (Current Gen) | Mobile (Mid-Range 4 GB) |
| :--- | :--- | :--- | :--- | :--- |
| **ECS Authored + PIE CoW Worlds** | 640 MB *(CoW shared pages)* | 256 MB | 384 MB | 96 MB |
| **GPU Textures, Meshes, ObjEd & PIE Targets** | 2,304 MB (VRAM, shared `wgpu::Device`) | 1,536 MB (VRAM) | 4,096 MB (Unified) | 512 MB (Unified) |
| **Physics (`rapier3d`) & NavMesh** | 320 MB *(multi-PIE islands)* | 128 MB | 192 MB | 64 MB |
| **Audio (`kira`) Buffers & DSP** | 128 MB | 128 MB | 192 MB | 48 MB |
| **WASM Sandbox & Blueprint VM** | 256 MB *(dev)* | 16 MB *(static)* | 16 MB *(static)* | 8 MB *(static)* |
| **CoW Snapshot & Replay Ring** | 256 MB | 64 MB | 128 MB | 32 MB |
| **Dockable Bridge, Message Board & Bus** | 352 MB *(dev)* | 0 MB *(stripped)* | 0 MB *(stripped)* | 0 MB *(stripped)* |
| **Total Resident Ceiling** | **~4.25 GB** | **~2.1 GB** | **~5.0 GB** | **~760 MB** |

## 4. Networking & Replication

Networking lives inside the removable `sag-net` core plugin (specified in **TDD-006**) and integrates directly with Sagittarius v2.0's Classic Gameplay Framework and Multi-Window PIE:

- **Zero Single-Player Overhead:** Single-player builds disable `feature = "net"`, compiling out all replication storage and packet code.
- **First-Class Gameplay Framework Authority:** `GameMode` executes strictly server-side; `PlayerStart` spawn selection is server-authoritative; `PlayerController` replicates owner-only; `Pawn` ownership and `Possess`/`Unpossess` transitions replicate cleanly across server and clients without input desync.
- **Multi-Window Visual Multiplayer PIE:** From the viewport PIE toolbar, creators select `Players: 1..4` and `Net Mode: Standalone | Listen Server | Dedicated Server` to spawn simultaneous live `winit 0.30` windows connected over loopback `NetTransport`—testing co-op, PvP, and possession handoffs visually in seconds.
- **Headless Agent Multiplayer Verification:** `SimNetBus` runs `1 Server + N Headless Clients` in one process with synthetic RTT, jitter, and 5–15% packet loss so connected CLI agents verify multiplayer determinism before human playtests.
- **Zero-Boilerplate AI & Human Replication:** Components declare `#[sag_component(replicate = "DeltaQuantized")]`; codegen emits deterministic bit-packed encoders automatically, paired with Volume-aware Spatial Interest Management.

| Metric (64-Player Baseline) | Target | Hard Alert Ceiling |
| :--- | :--- | :--- |
| **Server → Client Bandwidth** | 24–48 KB/s | `> 96 KB/s` |
| **Client → Server Bandwidth** | 4–10 KB/s | `> 20 KB/s` |
| **MTU Payload Cap** | `<= 1,200 bytes` | `> 1,280 bytes` |

## 5. Performance & Profiling Targets

Sagittarius enforces triple performance budgets: **Interactive Single-Viewport Rendering** (60/120 FPS), **Multi-Window PIE Responsiveness** (`>= 60 FPS` across 4 simultaneous 720p PIE windows sharing one `wgpu::Device`), and **Headless Machine-Speed Verification** (`>= 1,000 ticks/sec` per core—Phase 1 verified **6,673 ticks/sec** across all 14 crates, over 6.6x above target).

### Frame-Time Budget (`16.67 ms` @ 60 FPS / `8.33 ms` @ 120 FPS)

| Stage / Thread | 60 FPS Budget | 120 FPS Budget | Guardrails |
| :--- | :--- | :--- | :--- |
| **Bus Ingest, Board Sync & Config Watch** | `0.30 ms` | `0.20 ms` | Zero blocking disk I/O on main thread |
| **Gameplay Framework, Blueprints & Plugins** | `4.00 ms` | `2.00 ms` | Per-plugin WASM epoch/fuel & p99 watchdog |
| **Physics (`rapier3d`) & Spatial Index** | `2.50 ms` | `1.40 ms` | Parallel island solver + sleep culling |
| **Hierarchy Sync & Animation** | `1.50 ms` | `0.80 ms` | Depth-bucketed SIMD sweep |
| **Networking (`sag-net`, MP / Multi-PIE)** | `1.00 ms` | `0.60 ms` | Zero-alloc bit-packed deltas |
| **CoW Snapshot & `sag-prof` Digest** | `0.50 ms` | `0.30 ms` | Dirty-page pointer swap only |
| **Render Extract (`wgpu 23` Forward+ & ObjEd)** | `2.50 ms` | `1.50 ms` | Multi-threaded draw-list sort; ObjEd skips render when idle |
| **Dockable Bridge Overlay (`egui_dock`, Dev only)** | `0.80 ms` | `0.50 ms` | Stripped completely in shipping builds |
| **Headroom Margin** | `3.57 ms` | `1.03 ms` | Absorbs streaming & OS jitter |
| **GPU Execution (Pipelined N-1)** | `<= 13.5 ms` | `<= 7.0 ms` | Instancing, Forward+ light culling, shared mesh/texture caches |

### AI-Readable Telemetry (`sag-prof`)
Every headless verification run and PIE session emits a compact JSON frame digest (p50/p95/p99 per system, archetype counts, WASM fuel/epochs, GPU pass timestamps). Regressions exceeding `+10%` over budget surface automatically to the connected CLI agent.

## 6. Tooling & Pipeline Integration

Sagittarius v2.0 replaces monolithic legacy editors with four clean, decoupled pipelines (detailed in **TDD-002** through **TDD-006**):

1. **Open Engine for Connect & Shared Engine Message Board (`Sagittarius.exe`, `sag.exe` & `sag-bus`):** Click **Open Engine for Connect** in `Sagittarius.exe` to bind loopback TCP JSON-RPC 2.0 (`127.0.0.1:0`, advertised in `.sag_cache/daemon.json` with a per-session token) and copy a 1-click attach snippet for any external CLI coding agent. Both human direction (Game/Level Direction Prompts, Revisers, Object Editor component requests) and agent work (`AgentStatus`, `BatchCommitted`) flow through `.sag/board.jsonl` + live IPC with atomic `sag world tx` validation.
2. **Modern Dockable Viewport, Object Editor Preview & True PIE (`sag-director`):** Native `wgpu 23` + `egui_dock` workspace with zero Content Browser. Creators work directly in the 3D viewport, toggle explicit **Transform Mode** (3D Gizmo + transient `Location/Rotation/Scale` panel), open any object archetype in an isolated **Object Editor Preview Viewport** to edit owned assets/components/configs across all instances, author Informative Volumes and Revisers, review Change-Ledger highlights, and launch isolated **Play from Player Start**, **Play from Here**, or **Multi-Window Multiplayer PIE**.
3. **Object-Owned Asset & Parametric Proxy Pipeline (`sag-assets`):** Zero global asset browsers. Each archetype (`objects/<archetype_id>/`) owns its typed mesh, texture, audio, socket, and collider contracts. Levels boot immediately with crisp triplanar **Semantic Parametric Proxies**; dropping human `.glb`/`.ktx2`/`.wav` files into an object's `overrides/` (or onto its Object Editor Preview viewport) validates bounds/sockets and hot-swaps live in `< 50 ms`.
4. **Shared Configs & Static AOT Release Cooker (`sag build`):** Archetypes reference shared tuning configs via `config_refs` with `human_tuned: true` locks in `configs/*.ron`. Release builds strip `sag-director`, `sag-bus`, and WASM JIT, statically compile Tier-2 Rust gameplay crates into one native binary per target platform, and bake configs into read-only `ConfigHandle(u16)` structs by default (with opt-in moddable overrides for PC).

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Architectural Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **AI Plugin Crash, Infinite Loop, or Windows MSVC Wasmtime Fuel Trap (`0xc0000409`)** | **Critical** | Tier-2 dev plugins run in `wasmtime` sandboxes with memory caps (`16–64 MB`) and cooperative epoch-interruption watchdogs (avoiding MSVC `/GS` stack-cookie traps on `out_of_gas`); traps auto-rollback via CoW Snapshot and return structured JSON diagnostics. |
| **2** | **PIE Playtesting Mutating or Corrupting the Authored Level** | **Critical** | Hard `WorldInstance` isolation: PIE always runs on a non-retained CoW Snapshot Fork (`Play from Player Start` / `Play from Here`); `Stop PIE` drops the fork completely, leaving `world/levels/*.ron` and the Authored Editor World untouched. |
| **3** | **CLI Agent Disconnect Mid-Task or Context Loss** | **High** | All human prompts, Revisers, and Object Editor requests persist durably in `.sag/board.jsonl` with monotonic `seq` numbers. Any reconnecting or replacement CLI agent runs `sag connect` + `sag board list --unacked` and resumes cleanly without lost intent. |
| **4** | **AI Clobbering Approved Layout, Assets, or Tuning** | **High** | `sag-bus`'s `LockGuard` rejects unauthorized mutations to `HumanLocked` entities, human asset overrides, or `human_tuned` config fields unless the batch references an authorizing human Reviser or Object Editor request. |
| **5** | **Archetype Edit Propagation Across Live Instances & Active PIE** | **High** | Editing an `ObjectArchetype` in the Object Editor Preview Viewport updates all Authored World instances via schema-hashed component migration while keeping any active PIE fork isolated until restart (with a clear `"Restart PIE to apply"` notice). |
| **6** | **Multi-Window PIE GPU Memory Spike or Input Focus Confusion** | **Medium** | All `1..4` PIE `winit 0.30` windows share one `wgpu::Device`, mesh cache, and texture cache (allocating only lightweight swapchains/GBuffers), with clear per-window player titles and focus-gated input routing. |
| **7** | **Console & iOS No-JIT / No-Dylib Certification Rules** | **High** | Hybrid plugin architecture compiles all Tier-2 Rust gameplay crates **statically AOT** into a single signed native binary for shipping builds. |
| **8** | **Cross-Platform Determinism & Multiplayer Desync** | **High** | `rapier3d` `enhanced-determinism`, `libm`, sorted `EntityId` iteration, seeded `ChaCha8` RNG, and automated headless `SimNetBus` state-hash verification before human multi-window playtests. |

### Sagittarius TDD Suite Index (v2.0)

- [x] **TDD-001** — Sagittarius Engine (Master Architecture — *this document*)
- [x] **TDD-002** — Engine Connect, Message Board & CLI Protocol (`sag-bus`)
- [x] **TDD-003** — Viewport, Dockable Bridge, Object Editor & PIE UX (`sag-director`)
- [x] **TDD-004** — AI-First ECS, Gameplay Framework & Hybrid Plugin Runtime (`sag-world` & `sag-plugins`)
- [x] **TDD-005** — Modern PBR Forward+ Renderer, Object-Owned Assets & Multi-Viewport (`sag-assets` & `sag-render`)
- [x] **TDD-006** — Deterministic Networking, Possession Replication & Multi-Window PIE (`sag-net`)
