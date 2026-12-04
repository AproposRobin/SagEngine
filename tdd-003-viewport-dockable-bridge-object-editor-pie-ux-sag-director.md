# [TDD-003] Viewport, Dockable Bridge, Object Editor & PIE UX (sag-director)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-003` |
| **Status** | Draft |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | AIGameEngine / sag-director |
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

**`sag-director`** is the creator-facing visual workspace of **Sagittarius Engine v2.0**. It looks and feels like a sleek, modern 3D game engine viewport—while systematically stripping away the clutter and coding barriers of traditional editors.

There is **no Content Browser, no sprawling folder tree, no table of contents, no 50-field component inspector, no always-on transform sliders, and no cramped API-key chatbox**. Instead, `sag-director` pairs an unobstructed live 3D viewport with ImGui-style dockable panels (`egui_dock`), an **Open Engine for Connect** bridge to your CLI coding agent, an isolated **Object Editor Preview Viewport**, explicit **3D Gizmo Transform Mode**, and true **Play-In-Editor (PIE)** including multi-window multiplayer testing:

1. **Modern Viewport-Only Workspace with Dockable & Moveable Panels (`egui_dock`):** Full-bleed live `wgpu 23` PBR viewport by default. Panels (**Engine Message Board**, **Revisers**, **Volumes**, **Change-Ledger**, **Object Editor Preview**) can be docked, tabbed, floated, collapsed, or rearranged freely—persisted in user-local `%APPDATA%\SagittariusEngine\dock_layout.ron`—while upholding a strict **anti-overload rule** (`>= 75%` clear viewport in default layout).
2. **Open Engine for Connect & Dockable Engine Message Board:** Top-bar **`Open Engine for Connect`** toggle with live status pill (`Closed` / `Listening` / `Connected: <agent>`) and 1-click copyable CLI attach snippet. Creators submit plain-English **New Game / Level Direction Prompts** straight into the dockable **Engine Message Board** panel, watch real-time `AgentStatus` progress, and click **Acknowledge** or **Revert** on `BatchCommitted` cards.
3. **Brief, Mild Object Identity & Explicit Transform Mode (3D Gizmo + Transient Panel):** Clicking any object displays ONLY a mild, unobtrusive identity chip: semantic name, archetype badge, `HumanLocked` pin, quick **Note / Reviser** trigger, and **"Open Object Editor"**. Always-on transform sliders are strictly prohibited. Entering explicit **Transform Mode** (`W` Move / `E` Rotate / `R` Scale or toolbar toggle) activates an interactive **3D Viewport Gizmo** directly on the object AND opens a **transient dockable Transform Panel** (`Location`, `Rotation`, `Scale` + **Drop to Floor**), which disappears immediately upon exiting Transform Mode (`Esc` / `Q`).
4. **Isolated Object Editor Preview Viewport:** Clicking **"Open Object Editor"** (or double-clicking an object) opens a dedicated, isolated 3D Preview Viewport rendering **ONLY that single `ObjectArchetype`** on a clean studio stage (like Unreal's Blueprint `AActor` preview—with zero coding). Creators swap owned assets (meshes, textures, audio, sockets, colliders), inspect attached shared configs with instance-count badges, browse clean component cards, and click **"+ Add / Modify Component"** to post a structured `ObjectComponentRequest` directly to the Engine Message Board. Edits propagate cleanly across every instance of that object type.
5. **True PIE Toolbar & Multi-Window Multiplayer Launcher:** Top-bar PIE controls provide **`Play from Player Start`** (spawns via active `GameMode` + `PlayerStart` + `PlayerController::Possess`), **`Play from Here`** (possesses default pawn at current camera pose), **`Stop PIE`** (discards the isolated CoW PIE world cleanly without touching the authored level), plus **`Players (1..4)`** and **`Net Mode (Standalone / Listen Server / Dedicated)`** to launch simultaneous multi-window multiplayer PIE!
6. **Informative Volumes, Revisers, Semantic Change-Ledger & Zero Shipping Footprint:** Retains `Smart | Objects | Volumes` hybrid picking, **"+ Place Volume Here"** with live 3D bounds gizmos, **Revisers Panel** (auto-resolve on Acknowledge, 1-click Resolve / Remove / Clear Resolved), **Semantic Change-Ledger**, and complete compile-time stripping (`#[cfg(feature = "director")]`) in retail builds.

## 2. System Architecture & Ownership

### Dockable Viewport, Object Editor & Multi-Window PIE Architecture

```mermaid
flowchart TD
  subgraph Windows["Native winit 0.30 + wgpu 23 Windows (Shared GPU Device)"]
    MainWin["Main Workspace Window (Sagittarius.exe)"]
    PieWins["Multi-Window PIE Surfaces (1..4 Live Game Windows)"]
  end

  subgraph DockTree["egui_dock Moveable & Dockable Panel Tree"]
    LevelVP["Main 3D Level Viewport + 3D Transform Gizmo + Mild Identity Chip"]
    ObjPreview["Object Editor Preview Viewport (Isolated Single-Archetype Stage)"]
    BoardDock["Engine Message Board Dock (Direction Prompts, Status, Batch Cards)"]
    TransDock["Transient Transform Panel (Location/Rotation/Scale - Transform Mode ONLY)"]
    AuxDocks["Collapsible Docks: Volumes, Revisers, Semantic Change-Ledger"]
  end

  subgraph Controllers["sag-director State Controllers"]
    ConnCtrl["Open Engine for Connect Controller"]
    SelCtrl["Selection & Explicit Transform Mode Controller"]
    ObjCtrl["Object Editor Archetype Session"]
    PieCtrl["True PIE & Multi-Window Launcher"]
    VolRev["Volumes, Revisers & Change-Ledger Store"]
  end

  subgraph Core["Engine Runtime Core"]
    Bus["sag-bus (Connect, .sag/board.jsonl & Atomic CommandBus)"]
    World["sag-world (Authored World + Isolated CoW PIE Forks)"]
    Render["sag-render (Forward+ PBR, 3D Gizmo, ObjEd Target, R32Uint Pick)"]
    Cfg["sag-config (Shared Configs & human_tuned Locks)"]
  end

  MainWin --> DockTree
  LevelVP --> SelCtrl
  ObjPreview --> ObjCtrl
  BoardDock --> ConnCtrl
  TransDock --> SelCtrl
  AuxDocks --> VolRev
  ConnCtrl <-->|"Handshake & Board Stream"| Bus
  SelCtrl -->|"Explicit Gizmo / Panel Commit + Auto HumanLock"| Bus
  ObjCtrl -->|"ObjectComponentRequest"| Bus
  ObjCtrl -->|"Owned Asset Drop & Config Edit"| Cfg
  VolRev -->|"Volume / Reviser / Ack / Revert"| Bus
  PieCtrl -->|"Fork CoW PIE World(s) / Stop & Discard"| World
  World --> Render
  Render --> LevelVP
  Render --> ObjPreview
  Render --> PieWins
```

### Workspace, Transform Mode, Object Editor & True PIE State Machine

```mermaid
stateDiagram-v2
  [*] --> ProjectLauncher : Launch Sagittarius.exe
  ProjectLauncher --> ViewportBrowse : Open or Create Project
  ViewportBrowse --> TransformMode : Press W / E / R or Click Transform
  TransformMode --> ViewportBrowse : Press Esc / Q (Hide 3D Gizmo and Transform Panel)
  ViewportBrowse --> ObjectEditorPreview : Click Open Object Editor on Selected Object
  ObjectEditorPreview --> ViewportBrowse : Close Preview Tab or Focus Main Viewport
  ViewportBrowse --> PieRunning : Play from Player Start / Play from Here / Multi-Window
  TransformMode --> PieRunning : Launch PIE (Exits Transform Mode First)
  PieRunning --> ViewportBrowse : Stop PIE (Discard Forked World - Authored World Untouched)
```

### Anti-Overload Design Rules & Strict Non-Goals
To guarantee `sag-director` feels crisp, approachable for non-coders, and free of legacy editor bloat, these rules are enforced architecturally:
- **Zero Content Browser / Folder Tree / Table of Contents:** Creators never dig through nested asset folders. Assets are discovered and replaced directly on the objects that own them inside the **Object Editor Preview Viewport**.
- **Zero Always-On Transform Sliders:** Selection in `ViewportBrowse` shows ONLY brief, mild identity (name, archetype, `HumanLocked` pin, quick Note, **"Open Object Editor"**). Numeric `Location / Rotation / Scale` inputs exist **exclusively** inside the transient dockable **Transform Panel** while **Transform Mode** is explicitly active.
- **Zero Raw ECS Property Dumps or Node Graphs:** No raw struct-field inspectors, shader graphs, animation node spaghetti, or embedded script editors. Clean component cards + **"+ Add / Modify Component"** requests delegate implementation to the connected CLI coding agent (which writes real Rust/Blueprints underneath).
- **Zero In-Engine API-Key Chatboxes:** All AI collaboration flows cleanly through **Open Engine for Connect** and the shared **Engine Message Board** dock.

## 3. Data Structures & Memory Budget

### Dockable Workspace, Transform Mode & PIE Control Structures

```rust
pub enum DockTab {
    MainViewport,                                      // Always present; >=75% area in default layout
    ObjectEditorPreview { archetype_id: ArchetypeId }, // Isolated 3D archetype preview stage
    EngineMessageBoard,                                // Prompts, Reviser events, AgentStatus, BatchCommitted
    TransformPanel,                                    // Auto-shown ONLY while TransformMode != Off
    RevisersPanel,                                     // Open/Resolved 3D pins (Resolve / Remove / Clear)
    VolumesPanel,                                      // Informative Volumes + "+ Place Volume Here"
    ChangeLedger,                                      // Semantic diff highlights (Acknowledge / Revert)
}

pub enum TransformMode {
    Off,        // Default browse mode: no 3D gizmo, no TransformPanel
    Move,       // 3D translation arrows + planar handles + transient TransformPanel
    Rotate,     // 3D axial rotation rings + angle snap + transient TransformPanel
    Scale,      // 3D axial & uniform scale handles + transient TransformPanel
}

pub struct MildObjectIdentity {
    pub entity_id: EntityId,
    pub display_name: SmallStr<64>,
    pub archetype_id: ArchetypeId,
    pub human_locked: bool,
    pub unreviewed_badge: Option<ChangeKind>, // Added | Modified
    pub open_reviser_count: u16,
}

pub struct PieLaunchConfig {
    pub spawn_origin: PieSpawnOrigin, // PlayerStart | CameraHere
    pub player_count: u8,             // 1..=4 simultaneous PIE windows
    pub net_mode: PieNetMode,         // Standalone | ListenServer | DedicatedServer
    pub window_layout: PieWindowLayout, // SideBySide | Grid | Cascaded
}
```

### On-Disk Schemas Managed by `sag-director`

#### 1. Informative Volume (`volumes/<vol_id>/volume.ron` + `brief.md`)
```ron
InformativeVolume(
  id: "vol/courtyard_ambush",
  name: "Sunken Courtyard Ambush",
  shape: OrientedBox(center: (0.0, 4.0, -18.0), half_extents: (16.0, 6.0, 14.0), yaw_deg: 0.0),
  brief_path: "brief.md",
  ref_images: [
    RefImage(file: "refs/mood_brutalist.png", caption_file: "refs/mood_brutalist.caption.txt"),
  ],
  constraints: VolumeConstraints(
    traversal_clearance_min_m: 1.2,
    max_jump_gap_m: 3.5,
    max_dynamic_entities: 40,
    role_tags: ["combat_arena", "high_verticality", "destructible_cover"],
    portals: [
      PortalDef(name: "south_entry", pos: (0.0, 0.0, -4.0), facing_deg: 180.0),
      PortalDef(name: "north_exit", pos: (0.0, 2.0, -32.0), facing_deg: 0.0),
    ],
  ),
  locked: false,
)
```

#### 2. Reviser Ticket (`world/revisers/<rev_id>.ron`) & Semantic Change-Ledger Entry
```rust
pub struct ReviserTicket {
    pub id: ReviserId,
    pub status: ReviserStatus,          // Open | InProgress | ReadyForReview | NeedsHumanInput | Resolved
    pub target: ReviserTarget,          // Entity(EntityId) | Archetype(ArchetypeId) | Volume(VolumeId) | WorldPoint(Vec3)
    pub camera_pose: CameraPose,        // Exact human viewpoint when note was created
    pub context_snapshot: AssetHash,    // Auto-captured thumbnail + active config hash
    pub thread: Vec<ReviserMessage>,    // Human directives + CLI agent explanations
    pub linked_batches: Vec<ChangeBatchId>,
    pub allow_lock_override: bool,      // Explicit permission to edit a HumanLocked target
}

pub struct ChangeLedgerEntry {
    pub batch_id: ChangeBatchId,
    pub timestamp_utc: u64,
    pub actor_label: SmallStr<48>,
    pub reviser_id: Option<ReviserId>,
    pub reason: SmallStr<160>,
    pub affected_entities: Vec<EntityChangeRecord>, // Added | Modified | Deleted + human-readable field diff
    pub review_state: ReviewState,                  // Unreviewed | Acknowledged | Reverted
}
```

### Memory Budget (`sag-director` — Dev Only, `0 MB` Shipping)

| Resource | Ceiling | Notes |
| :--- | :--- | :--- |
| **`egui 0.30` + `egui_dock` Atlas & Panel State** | 32 MB | Single font atlas + serialized dock tree state |
| **Object Editor Preview Render Target (`1024x1024`)** | 24 MB | Dedicated HDR color + depth + pick texture (allocated only while open) |
| **Reference Image Thumbnails (GPU LRU)** | 128 MB | Downsampled `512px` preview textures; full-res stays on disk |
| **GPU Picking Render Target (`R32Uint`)** | 16 MB | Single-pixel readback for objects, 3D gizmo axes, and volumes |
| **3D Transform Gizmo, Volume & Highlight Buffers** | 12 MB | Instanced translucent volumes, X/Y/Z gizmo meshes, Unreviewed/Locked outlines |
| **Total `sag-director` Overhead** | **212 MB** | **0 MB in retail builds (`feature = "director"` off)** |

## 4. Networking & Replication

`sag-director` is strictly a **local development workspace** and never replicates Volumes, Revisers, Dock layouts, or Object Editor UI over `sag-net` in shipping games.

- **Multi-Window Visual Multiplayer PIE Launcher:** Directly from the main viewport's PIE toolbar, creators pick `Players: 1..4` and `Net Mode: Standalone | Listen Server | Dedicated Server`. `sag-director` orchestrates `winit 0.30` to open N synchronized PIE windows sharing a single `wgpu::Device` (`TDD-005`) while `sag-world` and `sag-net` (`TDD-006`) wire loopback server/client authority—allowing live visual testing of `GameMode` spawning, `PlayerStart` assignment, `Possess`/`Unpossess` handoffs, and client prediction side-by-side.
- **Server-Side Debug Overlay During Local MP PIE:** An optional toggle overlays authoritative server hitboxes, Volume-aware interest boundaries, and client reconciliation vectors directly onto any PIE window.
- **Team Collaboration (Async via Git):** Because `.sag/board.jsonl`, `objects/`, `volumes/`, `world/revisers/`, and `HumanLocked` flags are deterministic text files on disk, multiple creators and multiple CLI coding agents collaborate cleanly via standard git branches and pull requests.

## 5. Performance & Profiling Targets

| Metric | Target | Hard Ceiling | Notes |
| :--- | :--- | :--- | :--- |
| **Dockable Workspace Overlay Cost (Browse Mode)** | `<= 0.80 ms` | `1.50 ms` | `egui_dock` layout + volume wireframes + mild identity chip |
| **3D Transform Gizmo Ray-Axis Drag Update** | `< 1.00 ms` | `2.00 ms` | Instantaneous 60/120 FPS manipulation + debounced physics rebuild |
| **Object Editor Preview Render Pass (When Open)** | `<= 1.20 ms` | `2.50 ms` | Studio 3-point lit single archetype; `0.00 ms` when tab closed/idle |
| **True PIE Fork Launch (`Play from Start` / `Here`)** | `< 15 ms` | `40 ms` | O(page-table) CoW Snapshot Fork for 10,000 entities |
| **Stop PIE Teardown & Authored World Restore** | `< 5 ms` | `15 ms` | Drops PIE CoW fork & closes PIE windows cleanly |
| **Multi-Window PIE (4x 720p Windows, Shared GPU)** | `>= 60 FPS` | `>= 30 FPS` | Shared `wgpu::Device`, mesh buffers, and texture caches |
| **Object / Volume / Gizmo Click Picking Latency** | `< 4 ms` | `16 ms` | `R32Uint` GPU pass + ray-vs-OBB volume intersection |
| **Live Config Slider → Simulation Apply (`F2`)** | `< 1 ms` | `2 ms` | Direct in-memory `sag-config` update + debounced RON write |

## 6. Tooling & Pipeline Integration

### Core Creator Workflows in `Sagittarius.exe`

1. **Startup Project Launcher & Open Engine for Connect:**
   - Launching `Sagittarius.exe` opens the native Startup Project Launcher (**Recent Projects** from `%APPDATA%\SagittariusEngine\recent_projects.json`, **`+ New Game Project`** scaffolder for `Arena3D` / `EmptySandbox3D`, native OS `rfd` folder picker, and bundled sample launch).
   - Inside a project, the clean top toolbar shows `[Projects] [Play Start | Play Here | Stop | Players: 1..4 | Net Mode] [Transform: Move/Rotate/Scale] [Smart | Objects | Volumes] [Open Engine for Connect ●]`.
   - Clicking **`Open Engine for Connect`** opens the loopback daemon and reveals a **1-click Copy Attach Command** button; once the user's CLI coding agent runs `sag connect`, the pill turns green (`Connected: <agent>`).
2. **New Game / Level Direction Prompt (Engine Message Board Dock):**
   - Creators open the dockable **Engine Message Board** panel to write a plain-English **New Game or Level Direction Prompt** (core fantasy, genre mechanics, `GameMode` objective, attached Informative Volumes or reference images) and click **Post to Board**.
   - `sag-director` appends `LevelBlockoutPrompt` to `.sag/board.jsonl` and streams it to the connected CLI agent. Live `AgentStatus` progress updates appear inline, followed by **`BatchCommitted`** review cards with 1-click **Acknowledge** (auto-resolving linked Revisers) and **Revert** (CoW rollback).
3. **Mild Object Identity & Explicit Transform Mode (`W` / `E` / `R`):**
   - Left-clicking an object in `ViewportBrowse` shows ONLY a sleek, mild identity chip: object name, archetype tag, `HumanLocked` pin, quick **Add Reviser Note**, and **"Open Object Editor"**.
   - Pressing **`W` (Move)**, **`E` (Rotate)**, or **`R` (Scale)** (or clicking the toolbar Transform toggle) activates **Transform Mode**: an interactive **3D Viewport Gizmo** renders on the selected object and the **transient dockable Transform Panel** (`Location / Rotation / Scale` + **Drop to Floor** + snap toggles) appears automatically. Dragging the gizmo or editing fields auto-pins `HumanLocked = true`, updates `rapier3d` colliders, and saves to `world/levels/*.ron`. Pressing **`Esc`** or **`Q`** exits Transform Mode, hiding both gizmo and Transform Panel immediately.
4. **Object Editor Preview Viewport (Zero Content Browser, Zero Coding):**
   - Clicking **"Open Object Editor"** (or double-clicking any object) opens a dockable, isolated **3D Preview Viewport** showing ONLY that object archetype on a studio turntable stage with optional collider & socket wireframes.
   - Inside this focused panel, creators: (a) drag-and-drop replacement `.glb`/`.ktx2`/`.wav` art directly onto the object's owned asset slots; (b) view and tune attached shared configs (`Shared by N instances` badges with automatic `human_tuned` locks); (c) review clean, readable component cards; and (d) click **"+ Add / Modify Component"** to describe a new or changed behavior in plain English—posting an `ObjectComponentRequest` straight to the Engine Message Board for the connected CLI agent. All archetype updates propagate across every instance of that type.
5. **Informative Volumes (`V`), Revisers & Semantic Change-Ledger (`C`):**
   - Switch picking priority (`Smart | Objects | Volumes`), click **"+ Place Volume Here"** to drop a floor-snapped Informative Volume, resize bounds interactively via 3D volume handles, attach Markdown briefs and reference images, or delete (`BusOp::DeleteVolume`).
   - Pin 3D Reviser notes on any object, archetype, or volume; manage them in the dockable **Revisers Panel** (auto-resolved on Acknowledge, plus 1-click **Resolve**, **Remove**, and **Clear Resolved**). Inspect glowing unreviewed additions (emerald) and modifications (amber) in the **Change-Ledger** (`C`).
6. **True Play-In-Editor (PIE) & Multi-Window Multiplayer Testing:**
   - Click **`Play from Player Start`** (`F5`) or **`Play from Here`** (`Shift+F5`) to fork an isolated PIE world executing the active `GameMode` → `PlayerStart` → `PlayerController::Possess` flow, complete with Mouse-Wheel camera zoom, `H` Controls Help, and collapsible `F2` Playtest Config Drawer.
   - Set `Players: 2..4` and `Listen Server` or `Dedicated` to open simultaneous live multiplayer PIE windows. Clicking **`Stop PIE`** (`Shift+Esc`) closes all PIE windows and discards every forked world cleanly—guaranteeing the Authored Editor World never drifts.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Scope Creep Back Into a Bloated Legacy Editor / Content Browser** | **High** | Hard architectural guardrails: zero Content Browser or folder trees, zero raw ECS field inspectors, Transform Panel strictly transient to active Transform Mode, and `>= 75%` clear viewport in default dock layout. |
| **2** | **Accidental Mutation of Authored Editor World During PIE** | **Critical** | `sag-director` routes PIE exclusively to non-retained CoW `WorldInstance` forks; live physics, damage, spawns, and pickups are structurally isolated and discarded atomically on `Stop PIE`. |
| **3** | **Editing an Archetype in Object Editor While PIE Is Running** | **Medium** | Object Editor mutations apply cleanly to the Authored Archetype and surface a clear `"PIE Active — Restart PIE to preview archetype changes"` badge so live playtests never hit mid-frame schema mismatches. |
| **4** | **Dock Layout Corruption or Off-Screen Floating Panels Across Monitors** | **Medium** | `egui_dock` deserialization clamps all floating windows to active OS monitor work areas on startup and provides a 1-click **`Reset Default Layout`** action. |
| **5** | **Multi-Window PIE Input Focus Confusion or Orphaned Windows** | **Medium** | Each PIE window displays an unmistakable title bar (`PIE Server — Player 1`, `PIE Client — Player 2`) with an active-focus highlight border, and a single master **`Stop PIE`** button in the main toolbar tears down all child windows together. |
| **6** | **Orphaned Reviser When Connected Agent Deletes Target Entity** | **Medium** | If an entity with an open Reviser is deleted during a batch, `sag-bus` re-anchors the Reviser to its last known `WorldPoint(Vec3)` + parent `VolumeId` and flags `TargetDeleted` in the thread so feedback is never lost. |
| **7** | **Accidental `HumanLocked` Deadlock** | **Medium** | When a CLI agent cannot fulfill a prompt or component request because a nearby object is `HumanLocked`, it posts `AgentStatus(Blocked)` / `NeedsHumanInput`; the viewport highlights the blocking object with a 1-click **"Allow Agent to Modify"** action. |
