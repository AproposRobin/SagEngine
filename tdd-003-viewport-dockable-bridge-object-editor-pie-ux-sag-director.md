# [TDD-003] Viewport, Dockable Bridge, Object Editor & PIE UX (sag-director)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-003` |
| **Status** | Approved |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | Sagittarius Engine / sag-director |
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

**`sag-director`** is the creator-facing visual Studio workspace of **Sagittarius Engine v2.0**. It combines the sleek, immediate clarity of a modern 3D viewport with extreme large-scale engineering ergonomics (`100k–1,000,000+` entities, streamed `256m` open-world cells, and multi-node server-meshed PIE)—while systematically eliminating the clutter and coding barriers of legacy game editors.

There is **no mandatory Content Browser, no sprawling folder tree, no 50-field raw struct inspector, no always-on transform sliders, and no embedded API-key LLM chatbox** (`connector_ui.rs` and in-viewport chat drawers are permanently removed). Instead, `sag-director` pairs an unobstructed `>= 75%` clear viewport default with `egui_dock` panels, **Open Engine for Connect**, an isolated **Object Editor Preview Viewport**, explicit **3D Gizmo Transform Mode**, a `256`-step `O(delta)` **Undo/Redo Stack**, **Summonable Pro Docks** for massive worlds, and true **Multi-Window / Mesh PIE**:

1. **Viewport-First Workspace (`>= 75%` Default Clear Area) + Summonable Pro Docks (`egui_dock`):** Full-bleed live PBR viewport by default (`DockTab::MainViewport` rendered zero-blit to its exact physical `ViewportRect` scissor hole), persisted in `%APPDATA%/SagittariusEngine/dock_layout.ron` with multi-monitor work-area clamping. While default browse mode stays clean, creators building massive open worlds or MMOs summon opt-in **Pro Docks** on demand:
   - **`Ctrl+K` Visual Semantic & Archetype Palette:** `< 1 ms` trigram search across all `ObjectArchetype`s (spawned or unspawned), named entities, `PlayerStart`s, `WorldCell`s, Volumes, and Revisers with studio thumbnail cards.
   - **Virtualized `1M`-Entity Scene Filter (`DockTab::SceneFilter`):** Fixed-row `egui::ScrollArea::show_rows` (`O(visible_rows)`, `<= 0.15 ms` @ `1,000,000` entities) folding scatter/foliage layers (`Pine_Cluster x 250,000`) and filtering by Cell, Volume, Archetype, or Lock state.
   - **`256m` World Cell Streaming Minimap (`DockTab::WorldCellMinimap`):** Interactive top-down grid displaying `Loaded`, `Streaming`, `HLOD`, and dirty `.sag_state/` cells with 1-click camera teleport.
   - **Server-Mesh Zone & Authority Visualizer (`DockTab::ServerMeshInspector`):** Visualizes `sag-net-mesh` simulation node color zones, `64m` hot-cell splits, `256m` Boundary Ghost Halos, and live cross-node entity handoffs.
   - **Terrain & Foliage Brush Dock (`DockTab::TerrainBrush`, `TDD-007`):** Non-destructive heightmap sculpt, PBR splat paint, and GPU foliage scatter brushes.
2. **Open Engine for Connect & Dockable Engine Message Board:** Top-bar **`Open Engine for Connect`** toggle with live lease status pill (`Closed` / `Listening` / `Connected: <agent>`) and 1-click Copy Attach Command. Creators post plain-English **Level / Game Direction Prompts** into the **Engine Message Board** dock, monitor live `AgentStatus`, and click **Acknowledge** or **Revert** on `BatchCommitted` cards.
3. **Mild Object Identity, `RMB` Fly-Cam & Explicit `W/E/R` Transform Mode + `Ctrl+Z` Undo:** Clicking an object in `ViewportBrowse` shows ONLY a mild identity chip (name, `ObjectArchetypeId` badge, `TransformLocked` / `InstanceLocked` pins, Reviser trigger, **"Open Object Editor"**). Free-fly `W/A/S/D/E/Q` camera movement is gated strictly behind **holding `RMB`**, freeing unmodified **`W` (Move)**, **`E` (Rotate, `EulerRot::YXZ` `[yaw, pitch, roll]` deg)**, **`R` (Scale)**, and **`Q`/`Esc` (Exit)** for screen-constant **3D Viewport Gizmos** + the transient **Transform Panel** (with raycast AABB-bottom **Drop to Floor**, `Shift+Click` / box-marquee multi-select, two-phase drag coalescing, and `Ctrl+Z`/`Ctrl+Y` undo/redo).
4. **Isolated Object Editor Preview Viewport (`<= 1024x1024`, Dirty-Only):** Double-clicking an object or pressing **"Open Object Editor"** opens an isolated studio 3-point lit 3D preview (`768x768` nominal, `1024x1024` max, `0.0 ms` GPU cost when idle) with CAS slot reuse thumbnails, skeletal anim / VFX / spatial audio previewers (`TDD-007`), shared config sliders (`human_tuned` locks), and **"+ Add / Modify Component"** requests to `.sag/board.jsonl`.
5. **True PIE & Multi-Window / Mesh Launcher:** Launches isolated CoW PIE worlds (`Play from Player Start` `F5` / `Play from Here` `Shift+F5`, `Players: 1..4`, `Standalone | ListenServer | DedicatedServer | LocalMesh`, `Shift+F1` cursor release, `Shift+Esc` global stop, 1:1 gamepad routing) while keeping simulation **strictly paused in `ViewportBrowse`**.
6. **Zero-Stall 3-Tier Picker, `O(1)` Highlights & Zero Shipping Footprint:** Analytical Ray-Gizmo -> CPU BVH & oriented `yaw_deg` Volume OBB -> async `8x8` cropped `R32Uint` readback ring (`0.00 ms` `Maintain::Wait` stalls), `O(1)` dense `u8` entity highlight flags, and 100% compile-time stripping (`#[cfg(feature = "director")]`) in retail builds.

## 2. System Architecture & Ownership

### Dockable Studio, Summonable Pro Docks & Multi-Window PIE Architecture

```mermaid
flowchart TD
  subgraph Windows["Native winit 0.30 Windows Sharing Single SharedGpuContext"]
    MainWin["Main Studio Window (Sagittarius.exe - Fifo VSync When Focused)"]
    PieWins["Multi-Window PIE Surfaces 1..4 (1280x720 Logical, Mailbox Unfocused)"]
  end

  subgraph DockTree["egui_dock Workspace (Default >=75% Clear Viewport)"]
    LevelHole["MainViewport Central Scissor Hole (Zero-Blit Swapchain Render)"]
    ObjPreview["ObjectEditorPreview Tab (Dirty-Only Native wgpu Texture <=1024x1024)"]
    BoardDock["Engine Message Board Dock (.sag/board.jsonl Tail & Batch Cards)"]
    TransDock["Transient Transform Panel (Visible ONLY When TransformMode != Off)"]
    CoreDocks["Core Collapsible Docks: Volumes, Revisers, Semantic Change-Ledger"]
    ProDocks["Summonable Pro Docks: Ctrl+K Palette, 1M SceneFilter, Cell Minimap, Mesh Zones, Terrain Brush"]
  end

  subgraph EditCore["Zero-Stall Editor Core (sag-director)"]
    Picker["3-Tier Picker: 1. Ray-Gizmo -> 2. CPU BVH & Oriented Volume -> 3. Async 8x8 R32Uint"]
    DragUndo["Two-Phase ActiveDragSession & 256-Step O(delta) UndoStack (Ctrl+Z / Ctrl+Y)"]
    SceneIdx["Incremental EditorSceneIndex (Trigram Search & Dense u8 Highlight Array)"]
    ThumbPool["Async Background CAS Thumbnail Renderer (128MB GPU LRU Atlas)"]
    PieCtrl["Unified PieLaunchConfig Controller (Shift+F1 Release, Shift+Esc Stop, Gamepad Map)"]
  end

  MainWin --> DockTree
  LevelHole --> Picker
  Picker --> DragUndo
  TransDock --> DragUndo
  ProDocks --> SceneIdx
  ObjPreview --> ThumbPool
  PieCtrl --> PieWins
  PieCtrl --> LevelHole
```

### Workspace, `RMB` Camera, Transform Mode, Object Editor & PIE State Machine

```mermaid
stateDiagram-v2
  [*] --> ProjectLauncher : Launch Sagittarius.exe (recent_projects.json)
  ProjectLauncher --> ViewportBrowse : Open or Scaffold Project (Sim Stages 2..5 Paused)
  ViewportBrowse --> TransformMode : Unmodified W / E / R or Toolbar Toggle (RMB Not Held)
  TransformMode --> ViewportBrowse : Press Q or Esc (Hide 3D Gizmo & Transient Transform Panel)
  ViewportBrowse --> ObjectEditorPreview : Double-Click Object, Identity Chip, or Ctrl+K Palette
  ObjectEditorPreview --> ViewportBrowse : Close Tab or Focus MainViewport
  ViewportBrowse --> PieRunning : F5 Play Start / Shift+F5 Play Here (1..4 Windows or LocalMesh)
  TransformMode --> PieRunning : Launch PIE (Commits Pending Drag & Exits TransformMode)
  PieRunning --> ViewportBrowse : Shift+Esc or Toolbar Stop PIE (Drop CoW Forks Cleanly)
```

### Anti-Overload Design Rules & Keyboard Disambiguation
- **Zero Mandatory Folder Trees or Raw Inspectors:** Default layout guarantees `>= 75%` unobstructed 3D viewport. Pro Docks (`SceneFilter`, `WorldCellMinimap`, `ServerMeshInspector`, `TerrainBrush`) remain closed until summoned by the creator and collapse cleanly to tabs/icons.
- **Strict Camera vs. Gizmo Key Separation:** Holding **`RMB`** enables fly-camera `W/A/S/D/E/Q` + mouse look + scroll speed adjust. With **`RMB` released**: `W` = Move, `E` = Rotate, `R` = Scale, `Q`/`Esc` = Exit Transform Mode (second `Esc` clears selection), `F` = Frame Selection, `V` = Place Volume, `C` = Toggle Change-Ledger, `Ctrl+K` = Semantic Palette, `Ctrl+Z` / `Ctrl+Y` = Undo / Redo, `F5` / `Shift+F5` = Start PIE, `Shift+F1` = Release PIE Cursor Grab, `Shift+Esc` = Stop All PIE Windows.
- **Transform vs. Instance Lock Separation:** Moving/rotating/scaling an entity via the 3D Gizmo stamps `FLAG_TRANSFORM_LOCKED` (preventing AI layout commands from moving/deleting it while **still allowing `ObjectArchetype` component/asset updates to propagate**). Clicking the explicit lock pin on `MildObjectIdentity` toggles `FLAG_INSTANCE_LOCKED` to freeze overridden fields as well.

## 3. Data Structures & Memory Budget

### Dockable Tabs, Undo Transactions & Unified `PieLaunchConfig`

`PieLaunchConfig` is unified across `sag-world`, `sag-director`, and `sag-net` (eliminating duplicate launch structs):

```rust
pub enum DockTab {
    MainViewport,                                              // Transparent scissor hole; >=75% default area
    ObjectEditorPreview { archetype_id: ObjectArchetypeId },   // Dirty-only studio 3D stage (<=1024x1024)
    EngineMessageBoard,                                        // Prompts, AgentStatus, BatchCommitted, VerificationReport
    TransformPanel,                                            // Transient: mounted ONLY while TransformMode != Off
    RevisersPanel,                                             // 3D & slot-granular Reviser pins
    VolumesPanel,                                              // Oriented Informative Volumes (yaw_deg preserved)
    ChangeLedger,                                              // Batch diffs + O(1) u8 highlight toggles
    // Summonable Pro Docks (Closed by default; opt-in for 100k-1M+ open worlds & MMOs):
    SceneFilter,                                               // Virtualized show_rows outliner w/ scatter folding
    WorldCellMinimap,                                          // 256m cell streaming, HLOD & .sag_state WAL map
    ServerMeshInspector,                                       // sag-net-mesh node zones, 64m splits & 256m Ghost Halos
    TerrainBrush,                                              // sag-terrain height sculpt, splat & foliage scatter
}

pub struct MildObjectIdentity {
    pub entity_id: EntityId,
    pub display_name: SmallStr<64>,
    pub archetype_id: ObjectArchetypeId,
    pub cell_coord: [i32; 3],
    pub transform_locked: bool,       // Auto-set on gizmo drag (allows archetype component propagation)
    pub instance_locked: bool,        // Explicit pin locking component_overrides
    pub unreviewed_badge: Option<ChangeKind>,
    pub open_reviser_count: u16,
}

pub struct PieLaunchConfig {
    pub net_mode: PieNetMode,                     // Standalone | ListenServer | DedicatedServer | LocalMesh { nodes: u8 }
    pub player_count: u8,                         // 1..=4 simultaneous visual PIE players
    pub spawn_origin: PieSpawnOrigin,             // PlayerStart | CameraHere (1.8m clearance ring for Players 1..3)
    pub window_layout: PieWindowLayout,           // SideBySide | Grid2x2 | Cascaded | SecondMonitor
    pub net_emulation: Option<SyntheticNetProfile>, // None | Lan2ms | GoodWifi45ms | Lossy4G120ms
}

pub enum EditorDelta {
    TransformBatch { ids: Vec<EntityId>, before: Vec<WorldTransform>, after: Vec<WorldTransform> },
    ComponentOverride { entity_id: EntityId, component: ComponentId, before: Vec<u8>, after: Vec<u8> },
    ConfigTune { handle: ConfigHandle, field: SmallStr<48>, before: ConfigValue, after: ConfigValue },
    VolumeEdit { volume_id: VolumeId, before: Option<InformativeVolume>, after: Option<InformativeVolume> },
    TerrainPatch { cell: [i32; 2], before_compressed: Vec<u8>, after_compressed: Vec<u8> },
}
```

### Slot-Granular Reviser Tickets & Oriented Informative Volumes

- **`ReviserTarget` (`world/revisers/<rev_id>.ron`):** Unified as `Entity(EntityId) | Archetype { archetype_id: ObjectArchetypeId, slot: Option<SmallStr<32>> } | Volume(VolumeId) | WorldPoint(WorldPos)` with `ReviserStatus = Open | InProgress | ReadyForReview | NeedsHumanInput | Resolved | Reopened` (legacy HTTP `Queued` removed).
- **Oriented `InformativeVolume` (`volumes/<vol_id>/volume.ron`):** Preserves full `OrientedBox { center: WorldPos, half_extents: Vec3, yaw_deg: f32 }`, `Cylinder`, and `SplinePrism` geometry in both 3D wireframe overlays and analytical ray-vs-OBB picking, plus optional `acoustic_preset` (`TDD-007`) and `portals` (`TDD-006` AOI). `brief.md` is cached in memory on load/change—zero per-frame disk reads!

### Reconciled `sag-director` Memory Budget (`0 MB` in Shipping)

CPU UI allocations belong to the Master Table's `184 MB` Control/UI row (`128 MB sag-bus + 44 MB sag-director CPU + 12 MB sag-prof`), while GPU preview/thumbnail/pick/gizmo targets (`180 MB` VRAM) are accounted inside `TDD-005`'s `2,304 MB` Shared GPU VRAM pool so zero megabytes are double-counted:

| Resource Pool | Budget | Accounting Pool & Lifecycle |
| :--- | :---: | :--- |
| **`egui 0.30` + `egui_dock` State, Layout & CPU Font Data** | `32 MB` *(CPU RAM)* | Counted in Master `184 MB` Control/UI row (`0 MB` Shipping) |
| **`EditorSceneIndex` (`Ctrl+K` Trigrams, `UndoStack` 256-Ring & `u8` Highlights)** | `12 MB` *(CPU RAM)* | Counted in Master `184 MB` Control/UI row (`< 4 MB` undo @ `1M` entities) |
| **Total `sag-director` CPU Resident RAM** | **`44 MB`** | **Stripped completely in retail & server builds** |
| **Object Editor Preview Target (`<= 1024x1024` HDR + Depth + Pick)** | `24 MB` *(VRAM)* | Accounted in `TDD-005` `2,304 MB` Dev VRAM pool (lazy-allocated while open) |
| **CAS Slot & Reference Image Thumbnail Atlas (Async `256px` BC7 LRU)** | `128 MB` *(VRAM)* | Accounted in `TDD-005` `2,304 MB` Dev VRAM pool |
| **Async Cropped `R32Uint` Pick Ring + 3D Gizmo / Volume / Mesh-Zone Buffers** | `28 MB` *(VRAM)* | `16 MB` pick + `12 MB` overlays inside `TDD-005` `2,304 MB` Dev VRAM pool |

## 4. Networking & Replication

`sag-director` is strictly a **local authoring & diagnostic studio** (`0` bytes replicated in shipping games) that orchestrates visual Multi-Window PIE and local `sag-net-mesh` cluster debugging:

- **Multi-Window PIE & Dedicated Observer Routing:**
  - **`Standalone`:** `MainViewport` drives `PieStandalone`.
  - **`ListenServer + 1..3 Clients`:** `MainViewport` drives `PieServer` (`Player 0`) + `1..3` secondary `1280x720` `winit` windows (`0.75x` `960x540` internal 3D + upscale when `Players >= 3`, `PresentMode::Mailbox` unfocused).
  - **`DedicatedServer + 1..4 Clients`:** `PieServer` runs headless (`0` swapchain); `MainViewport` stays on `EditorAuthored` with a live **"Spectate Server Authority / Hitbox Ghost"** overlay toggle while `1..4` secondary windows drive pure `PieClient(0..3)` instances (`<= 5` OS windows total).
  - **`LocalMesh` (`2..4` Mesh Worker Worlds + In-Process `sag-gateway`):** Spins up a local Star Citizen–style server mesh inside one process! Summoning `DockTab::ServerMeshInspector` overlays `256m` / `64m` node authority boundaries, `256m` Ghost Halo proxies, and 1-tick player/projectile handoff trails directly inside the 3D viewport.

## 5. Performance & Profiling Targets

| Metric | Target | Hard Ceiling | Large-Scale Guarantee (`100k–1M+` Entities) |
| :--- | :---: | :---: | :--- |
| **`sag-director` UI Overlay (`egui_dock` + Pro Docks @ `1M` Entities)** | `<= 0.40 ms` | `0.80 ms` | Virtualized `show_rows` (~45 widgets) + `O(1)` byte highlights; `0` full-world scans |
| **`Ctrl+K` Semantic & Archetype Palette Search (`1M` Entities)** | `< 0.50 ms` | `1.00 ms` | Incremental in-memory trigram index |
| **3D Transform Gizmo Drag Frame (`ActiveDragSession`)** | `< 0.15 ms` | `0.50 ms` | `0.00 ms` disk I/O, `0` physics world rebuilds; coalesced undo on release |
| **3-Tier Hybrid Click / Hover Picker** | `< 0.10 ms` CPU | `0.30 ms` CPU | Ray-Gizmo -> CPU BVH -> async `8x8` `R32Uint` ring (`0` `Maintain::Wait` stalls) |
| **Object Editor Preview Pass (`768x768` Nominal / `1024x1024` Max)** | `<= 0.80 ms` @ 120Hz | `1.20 ms` @ 60Hz | **`0.00 ms`** when tab closed or turntable/archetype clean |
| **Single-Window PIE Launch (`Tier 2` Fork + `Possess`)** | `< 15.0 ms` | `40.0 ms` | Uses `< 0.5 ms` `Tier 1` CoW `ChunkPage` + `SharedStaticPhysics` fork |
| **4-Window Multiplayer PIE Launch (`Tier 3` Windows + Loopback)** | `<= 150.0 ms` | `400.0 ms` | Shared `wgpu::Device` & PSO cache; `>= 60 FPS` across all 4 windows |
| **Stop PIE Teardown & Authored World Restore** | `< 3.0 ms` | `10.0 ms` | Drops PIE forks & secondary surfaces; `EditorAuthored` `state_hash` identical |

## 6. Tooling & Pipeline Integration

### Core Creator Workflows in `Sagittarius.exe`

1. **Startup Project Launcher & Migration (`%APPDATA%/SagittariusEngine/`):** Reads `recent_projects.json` (automatically migrating legacy v1 `recent.json` on first boot), scaffolds v2.0 starter templates (`Arena3D`, `OpenWorldTerrain3D`, `EmptySandbox3D`) complete with `objects/`, `PlayerStart`s, `GameMode`, and `.sag/board.jsonl`, and throttles `winit` to `ControlFlow::Wait` when idle or minimized.
2. **Two-Phase Gizmo Transform, Multi-Select & `Ctrl+Z` Undo:** Select one or many objects (`Shift+Click` or `LMB` marquee), press `W`/`E`/`R` to manipulate via screen-constant 3D Gizmos or exact `EulerRot::YXZ` fields, click **Drop to Floor** (analytical downward raycast + AABB bottom offset onto `SharedStaticPhysics` / terrain), and undo/redo up to `256` coalesced `EditorDelta` steps via `Ctrl+Z` / `Ctrl+Y`.
3. **Object Editor Preview & Multi-Pillar Slot Authoring:** Drag-and-drop `.glb`, `.ktx2`, or `.wav` files onto owned slots (or pick from the deduplicated CAS thumbnail gallery), scrub imported skeletal animations & `SocketTransform` axes (`sag-anim`), preview GPU particle emitters (`sag-vfx`) and 3D audio falloff (`sag-audio`), tune `config_refs` sliders (`250 ms` debounced atomic save), or post an `ObjectComponentRequest` to the Engine Message Board.
4. **Scaling Effortlessly with Summonable Pro Docks:** Press `Ctrl+K` at any moment to jump to an unspawned projectile archetype or distant boss arena, open `WorldCellMinimap` to inspect `256m` cell memory & `.sag_state/` persistence deltas, or open `ServerMeshInspector` during `LocalMesh` PIE to watch dynamic `64m` hot-cell splitting live.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **UI Lag or Memory Spike at `1,000,000` World Entities** | **Critical** | Bans `world.entities()` UI loops and full-world undo snapshots: uses incremental `EditorSceneIndex`, `show_rows` virtualization, scatter folding, `O(1)` `u8` highlight bytes, and `< 4 MB` `EditorDelta` undo rings. |
| **2** | **`W/E/Q` Fly-Camera Colliding With `W/E/R/Q` Gizmo Hotkeys** | **High** | Fly-camera locomotion is strictly gated behind holding **`RMB`**; unmodified `W/E/R/Q` control Transform Mode unambiguously whenever `!egui.wants_keyboard_input()`. |
| **3** | **Slider / Gizmo Drag Causing 60 Hz Disk Writes & Physics Rebuilds** | **High** | Pointer drag updates only `ActiveDragSession` + incremental single-collider pose in memory; pointer release commits one `EditorDelta` and queues a `250 ms` coalesced background atomic `.ron` save. |
| **4** | **Docked Panels Shifting 3D Aspect Ratio or Misaligning Cursor Picks** | **High** | `MainViewport` extracts its exact physical-pixel `ViewportRect` from `egui_dock` every frame for `set_viewport` / `set_scissor_rect`, camera projection, and `(cursor - rect.min)` raycast/pick coordinates. |
| **5** | **Multi-Window PIE Cursor Trap (`CursorGrabMode::Confined`) or Stuck Keys** | **Medium** | **`Shift+F1`** releases cursor grab without stopping PIE; **`Shift+Esc`** tears down all PIE windows from any focused window; `Focused(false)` zeroes transient keyboard/mouse axes while keeping gamepads `0..3` bound 1:1. |
| **6** | **Off-Screen Floating Docks After Monitor Unplug** | **Medium** | Startup `dock_layout.ron` loader clamps all floating window rects to active OS monitor work areas and exposes 1-click **`Reset Default Layout`**. |
| **7** | **Editing an Archetype in Object Editor During Active PIE** | **Medium** | Applies via CoW `Arc::make_mut` to `EditorAuthored` without mutating running `Pie*` worlds and shows a non-blocking `"Authored archetype updated — Restart PIE to test"` banner. |
