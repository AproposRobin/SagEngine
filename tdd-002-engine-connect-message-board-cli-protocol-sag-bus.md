# [TDD-002] Engine Connect, Message Board & CLI Protocol (sag-bus)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-002` |
| **Status** | Approved |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | Sagittarius Engine / sag-bus & sag-cli |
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

**`sag-bus`** and **`sag-cli` (`sag.exe`)** form the lock-free local control plane, authenticated session-lease handshake layer, shared-memory bulk transport, and asynchronous collaboration bus of **Sagittarius Engine v2.0**. Together they replace both brittle third-party MCP wrappers bolted onto legacy editors and deprecated v1 in-engine HTTP API-key LLM chatboxes (`ureq` / `chat.rs` / `connector.rs` / `dispatcher.rs`, permanently purged in v2.0).

Instead of embedding LLM credentials inside the renderer or stalling simulation frames behind coarse read/write locks, `sag-bus` empowers creators to click **Open Engine for Connect** in `Sagittarius.exe` and attach **any CLI coding agent** (Antigravity, Claude Code, Codex, Gemini CLI, or a local open-weight CLI agent) over loopback IPC. Human creative direction and autonomous agent engineering synchronize through the strictly append-only **Engine Message Board** (`.sag/board.jsonl` + live IPC stream), backed by wait-free `ArcSwap<PublishedWorldView>` reads (`0.00 ms` main-thread lock contention), OS shared-memory (`memmap2`) bulk transfers, Progressive Schema Discovery, Dual-Mode Perception, and off-thread speculative CoW transaction verification.

### Core Design Pillars Upheld
- **Authenticated Open-for-Connect & `90s` Renewable Session Leases (`sag connect`):** Opt-in, zero-FFI cross-platform **loopback-only TCP JSON-RPC 2.0** listener (`127.0.0.1:0` in owner-ACL-protected `.sag_cache/daemon.json`). Every RPC authenticates via `BusRequest.auth` (`session_token`). Stateless one-shot CLI invocations (`sag discover` -> 30s LLM reasoning -> `sag world tx`) hold a **`90s` renewable Session Lease** refreshed on every authenticated command, while persistent `sag board watch` streams exchange `5s` keepalive pings (`15s` fast drop detection).
- **Split-Brain Guard (`.sag_cache/editor.lock`) & Coalesced Atomic Persistence:** `Sagittarius.exe` maintains `.sag_cache/editor.lock` (`{ pid, host_alive, connect_open }`). If `sag.exe` sees a live GUI process with `connect_open: false`, it refuses unforced offline disk fallback with `SAG_E001_CONNECT_CLOSED` (preventing silent disk overwrites), while committed IPC `world.tx` batches enqueue coalesced background atomic `.ron` writes (`temp` + `rename`) so live edits never vanish on exit.
- **Strictly Append-Only Engine Message Board (`.sag/board.jsonl` + Filtered `watch` Rings):** Every line on disk is 100% immutable (`BoardAck` and `VerificationReport` append as new sequence lines rather than mutating historical JSONL lines in place, keeping `git diff` and branch merges clean). Each `board.watch` subscriber owns a bounded 256-slot topic-filtered ring with conflated telemetry so slow terminals never backpressure engine ticks.
- **Wait-Free `ArcSwap<PublishedWorldView>` & `memmap2` Shared-Memory Bulk Arena:** Read/perception RPCs (`discover`, `schema`, `archetype`, `world query`, `probe`, `status`) execute on background I/O workers against an immutable CoW `PublishedWorldView` (`0.00 ms` simulation lock), while bulk payloads (`4x 1080p` vision captures, `50,000`-instance `SpawnBulkSoA` scatter, terrain patches) transfer zero-copy via `.sag_cache/shm/bus_<pid>.shm`.
- **Two-Tier Authoring & Complete 16-Verb `sag.exe` CLI (`--instance` Multi-World Router):** Consolidates all 16 CLI verb families with global `--instance <editor | pie-standalone | pie-server | pie-client-0..3 | mesh-node-0..N>` addressing so agents inspect live Multi-PIE or Server-Mesh worlds while mutations target `EditorAuthored` exclusively.

## 2. System Architecture & Ownership

### Lock-Free Control Plane, Shared-Memory & Speculative Verifier Topology

```mermaid
flowchart LR
  subgraph Callers["External CLI Coding Agents & Shell Tools"]
    CliAgent["CLI Agent (Antigravity / Claude Code / Codex / Local)"]
    SagCli["sag.exe CLI (16 Verb Families + --instance Router)"]
  end

  subgraph BusIO["sag-bus Bounded Async I/O Pool (Zero Sim Locks)"]
    Gate["Token Auth, 90s Lease Registry & editor.lock Guard"]
    BoardSvc["Immutable .sag/board.jsonl + 256-Slot Filtered Watch Rings"]
    ShmArena["OS Shared-Memory Bulk Slab (.sag_cache/shm/ 64MB)"]
    SpecVerify["Off-Thread Speculative CoW Verifier (300-Tick Smoke + LockGuard)"]
  end

  subgraph MainSched["Engine Main & Worker Pool"]
    PubView["ArcSwap PublishedWorldView (Wait-Free CoW Read + Octree BVH)"]
    IngestQ["Bounded SPSC BusIngest Queue (<=0.25ms Stage 1 Drain)"]
    AsyncDisk["Coalesced Atomic Temp+Rename RON Persistence Worker"]
    Vision["SharedGpuContext Async Offscreen Vision Broker"]
  end

  CliAgent <--> SagCli
  SagCli <-->|"Loopback TCP JSON-RPC + BusRequest.auth"| Gate
  Gate <--> BoardSvc
  Gate <-->|"Zero-Copy Bulk Descriptors"| ShmArena
  Gate -->|"Read / Query / Probe (0.00ms Sim Lock)"| PubView
  Gate -->|"capture (rgb, depth, semantic_id, navmesh)"| Vision
  Gate -->|"world.tx / plugin.build"| SpecVerify
  PubView -->|"O(1) CoW Chunk & Static BVH Ref"| SpecVerify
  SpecVerify -->|"Pre-Verified CommitTicket"| IngestQ
  IngestQ -->|"Atomic Chunk Swap"| PubView
  IngestQ -->|"BatchCommitted"| BoardSvc
  IngestQ --> AsyncDisk
```

### "Open Engine for Connect" Lease Handshake & Immutable Message Board Sequence

```mermaid
sequenceDiagram
  participant Creator as Creator (Sagittarius.exe)
  participant Bus as sag-bus Connect & BoardService
  participant Disk as .sag/board.jsonl, daemon.json & editor.lock
  participant Agent as CLI Coding Agent (sag.exe)

  Creator->>Bus: Toggle Open Engine for Connect ON
  Bus->>Disk: Write daemon.json (127.0.0.1:port, owner-ACL token) & editor.lock(connect_open=true)
  Bus-->>Creator: Display Listening pill & 1-click Copy Attach Command
  Agent->>Bus: sag connect --agent antigravity --project path
  Bus->>Bus: Validate auth token & register 90s renewable Session Lease
  Bus-->>Agent: Handshake OK (protocol v2, world_rev, board_head_seq, instances)
  Bus-->>Creator: Flip top-bar pill to Connected (antigravity)
  Creator->>Bus: Post LevelBlockoutPrompt or ObjectComponentRequest
  Bus->>Disk: Append immutable BoardEnvelope (seq N) to .sag/board.jsonl
  Bus-->>Agent: Push board.event (seq N) over sag board watch (5s keepalive)
  Agent->>Bus: sag board post --type AgentStatus (renews 90s lease)
  Agent->>Bus: sag world tx --file patch.ron --verify 300
  Bus->>Bus: Off-thread CoW fork + LockGuard + 300-tick BP/WASM/Physics/GameMode verify
  alt Verification Passed
    Bus->>Disk: Enqueue CommitTicket -> Stage 1 swap, append BatchCommitted (seq N+1), atomic RON save
    Bus-->>Creator: Show BatchCommitted card with Acknowledge & Revert
    Creator->>Bus: Click Acknowledge
    Bus->>Disk: Append immutable BoardAck(target_seqs=[N, N+1]) & auto-resolve linked Reviser
  else Verification Failed
    Bus-->>Agent: Return StructuredDiagnostic JSON (EditorAuthored untouched)
  end
```

### Consolidated `sag.exe` CLI Verb Grammar (All 16 Verb Families)

Every read/perception command accepts `--instance <editor | pie-standalone | pie-server | pie-client-0..3 | mesh-node-0..N>` (default `editor`). Write commands (`world tx`, `archetype upsert/delete`) strictly target `editor` and reject PIE targets with `SAG_E029_PIE_MUTATION_FORBIDDEN`:

| # | CLI Verb Family | Subcommands & Flags | Purpose & Typical Payload |
| :---: | :--- | :--- | :--- |
| **1** | `sag connect` | `[--agent <id>] [--project <dir>]` | Validates `daemon.json` token, opens `90s` renewable session lease, returns `world_rev` & unread board count (`~350 B`) |
| **2** | `sag status` | `[--instance <world>]` | Connection lease health, active PIE / Mesh worlds, `world_rev`, `state_hash`, and `board_head_seq` (`~320 B`) |
| **3** | `sag board` | `watch \| list [--since <seq>] [--unacked] \| post \| ack <seqs>` | Streams filtered NDJSON events, queries folded `.sag/board.jsonl`, posts `AgentStatus`, or appends `BoardAck` (`~200 B`) |
| **4** | `sag discover` | `[--instance <world>]` | `< 1 KB` root capability index: active `GameMode`, `NetTopology`, archetype/volume/cell counts, open revisers (`~850 B`) |
| **5** | `sag schema` | `<component \| archetype \| blueprint \| config \| gamemode \| ui> <name>` | Exact JSON/RON Schema + quantization/lock attributes + 1 minimal valid example (`~400–1,200 B`) |
| **6** | `sag archetype` | `inspect <id> \| upsert --file <ron> \| delete <id>` | Inspects or updates `objects/<id>/archetype.ron` (`ObjectArchetypeId`), owned CAS slots, sockets, and instance count |
| **7** | `sag world` | `query [--volume <id>] [--cell <x,y,z>] [--budget 1500tok] [--cursor <c>] \| tx --file <ron> [--verify <ticks>]` | Loose-octree spatial query (`O(log N + K)`) with keyset cursor pagination, or speculative CoW atomic transaction |
| **8** | `sag probe` | `<reachability \| sightline \| clearance \| clipping \| slice> [args]` | Deterministic spatial queries against `SharedStaticPhysics` + tiled `NavMesh` + terrain heightfields (`~500–2,000 B`) |
| **9** | `sag reviser` | `list [--open] \| add \| resolve <id> \| delete <id>` | Manages 3D/archetype-slot Reviser tickets (`world/revisers/<id>.ron`) synchronized with `.sag/board.jsonl` |
| **10** | `sag ledger` | `list \| ack <batch_id> \| revert <batch_id>` | Queries, acknowledges (auto-resolving linked Revisers), or reverts `EditorDelta` / `CommandBatch` history |
| **11** | `sag blueprint` | `check <path> \| compile <path>` | Validates Tier-1 `schema_version: 2` RON blueprint in `< 1 ms` (auto-upgrading v1) and compiles flat bytecode |
| **12** | `sag plugin` | `scaffold <name> [--genre <kit>] \| check <name> \| build <name> [--hot]` | Scaffolds stateless Rust crate, translates `cargo check` JSON diagnostics, or runs off-thread WASM build + 60-tick epoch smoke hot-swap |
| **13** | `sag pie` | `verify [--from-start \| --from-here] [--ticks 300] \| launch [--players 1..4] [--net <mode>] \| stop \| status` | Runs headless CoW PIE invariant verification or launches/stops live Multi-Window PIE |
| **14** | `sag net` | `verify --clients <N> [--topology standard \| mesh] [--nodes <M>] [--rtt-ms <ms>] [--loss <p>]` | Runs deterministic single-process `SimNetBus` stress suite (including `sag-net-mesh` cell handoffs) and posts `VerificationReport` |
| **15** | `sag capture` | `--camera <spec> --passes rgb,depth,semantic_id,navmesh [--shm]` | Async offscreen vision passes on `SharedGpuContext` (accepts `seg` alias for `semantic_id`) + full `SemanticLegendEntry` JSON |
| **16** | `sag build` / `run` / `check` | `build [--release --target <triple> --strict-no-proxies] \| run [--dev] \| check --determinism` | Standalone external project static AOT + `.sagpak` CAS cooker, dev runner, and `libm`/determinism static linter |

### Tier-1 `schema_version: 2` Blueprints & Tier-2 Stateless Rust Plugins

Tier-1 RON Blueprints (`schema_version: 2`, automatically migrating legacy v1 `SpawnProjectile` / `Vec<String>` files on load) compile once into flat `Vec<BpInstruction>` bytecode targeting `ObjectArchetypeId`s, resolving `SocketTransform` (`socket: "muzzle"`), and pushing `DeferredCommand::SpawnArchetype` + `AudioEvent::PlayOwnedSlot`:

```ron
// blueprints/turret_guard.bp.ron
Blueprint(
  id: "bp/turret_guard",
  schema_version: 2,
  target_archetype: "turret_guard",
  state_machine: StateMachine(
    initial: "Idle",
    states: {
      "Idle": State(
        on_enter: [SetBlackboardFloat(key: "scan_phase", value: 0.0)],
        on_tick: [
          SenseRadius(tag: "Player", radius: "@cfg.turret.detect_range", out: "target"),
          IfHas("target", Transition("Tracking")),
        ],
      ),
      "Tracking": State(
        on_tick: [
          RotateToward(target: "target", speed_deg: "@cfg.turret.turn_speed"),
          IfLineOfSight("target", [
            CooldownGate(key: "fire", seconds: "@cfg.turret.fire_cooldown", actions: [
              SpawnArchetype(archetype: "plasma_bolt", socket: "muzzle", speed: "@cfg.turret.bolt_speed"),
              PlayOwnedAudio(slot: "fire_sfx"),
              SpawnOwnedVfx(slot: "muzzle_flash", socket: "muzzle"),
            ]),
          ]),
          IfLostTarget("target", timeout: 2.0, Transition("Idle")),
        ],
      ),
    },
  ),
)
```

### Dual-Mode Perception Sequence (Symbolic Probes + Shared-Memory Vision)

```mermaid
sequenceDiagram
  participant Agent as Connected CLI Agent
  participant Bus as sag-bus Read & Vision Router
  participant View as ArcSwap PublishedWorldView
  participant Render as SharedGpuContext Offscreen Pass

  Agent->>Bus: sag probe reachability --from player_start_01 --to boss_gate
  Bus->>View: Query tiled NavMesh & SharedStaticPhysics (0.00ms main-thread lock)
  View-->>Bus: Path valid (len=24.6m, min_clearance=1.2m, 0 clips)
  Bus-->>Agent: Structured JSON + 24x24 elevation slice
  opt Multimodal Visual Check
    Agent->>Bus: sag capture --volume vol/courtyard --passes rgb,depth,semantic_id,navmesh
    Bus->>Render: Enqueue async RenderGraph offscreen VisionSubgraph (1024x576)
    Render-->>Bus: Map staging ring / .sag_cache/shm/ + SemanticLegendEntry JSON
    Bus-->>Agent: PNG/SHM descriptors + #RRGGBB -> EntityId/ObjectArchetypeId/VolumeId legend
  end
```

## 3. Data Structures & Memory Budget

### Authenticated Daemon & Split-Brain Guard Descriptors (`.sag_cache/`)

```json
// .sag_cache/daemon.json (0600 / Owner-only Windows DACL)
{
  "protocol_version": 2,
  "addr": "127.0.0.1:54128",
  "pid": 18420,
  "session_token": "sag_sess_9f3c2a1e84b7d019c4e2a8f10b55d391",
  "project_root": "C:/Projects/my_game",
  "connect_open": true,
  "shm_slab": ".sag_cache/shm/bus_18420.shm",
  "active_leases": [
    { "agent_id": "antigravity-cli", "lease_expires_utc": "2026-12-04T15:31:30Z", "watch_stream": true }
  ]
}
```

### Immutable Append-Only Message Board Schema (`.sag/board.jsonl`)

Disk lines in `.sag/board.jsonl` are **100% immutable** (`acked_by` is never mutated on old lines; `BoardService` folds `BoardMessage::BoardAck` entries in memory to materialize `acked_by` in RPC responses, keeping git history conflict-free):

```rust
pub struct BoardEnvelope {
    pub seq: u64,                         // Monotonic sequence number (1, 2, 3...)
    pub timestamp_utc: u64,
    pub author: BoardAuthor,              // Human | CliAgent(SmallStr<48>) | EngineSystem
    pub payload: BoardMessage,            // Strictly immutable on disk
}

pub enum BoardMessage {
    LevelBlockoutPrompt {
        level_id: SmallStr<64>,
        prompt_markdown: String,
        target_game_mode: Option<SmallStr<64>>,
        volume_ids: Vec<VolumeId>,
        ref_images: Vec<String>,
    },
    ReviserNotification {
        reviser_id: ReviserId,
        action: ReviserEventKind,         // Created | Updated | Resolved | Reopened | Deleted
        target: ReviserTarget,            // Entity | Archetype { archetype_id, slot } | Volume | WorldPoint
        summary: String,
        allow_lock_override: bool,
    },
    ObjectComponentRequest {
        archetype_id: ObjectArchetypeId,
        request_kind: ComponentReqKind,   // AddComponent | ModifyComponent | RemoveComponent | SwapOwnedAsset
        component_name: Option<SmallStr<64>>,
        slot_name: Option<SmallStr<32>>,
        description: String,
        affected_instance_count: u32,
    },
    VolumeUpdated {
        volume_id: VolumeId,
        change_kind: VolumeEventKind,     // Created | Moved | Resized | BriefEdited | Deleted
        bounds_summary: SmallStr<128>,
    },
    AgentStatus {
        agent_id: SmallStr<48>,
        state: AgentWorkState,            // Thinking | Editing | Building | Verifying | Blocked | Idle
        active_seq: Option<u64>,
        summary: SmallStr<200>,
    },
    BatchCommitted {
        batch_id: ChangeBatchId,
        linked_seqs: Vec<u64>,
        linked_reviser_id: Option<ReviserId>,
        files_touched: Vec<String>,
        entities_changed: u32,
        verify_ticks: u32,
        summary: SmallStr<200>,
    },
    BoardAck {
        target_seqs: Vec<u64>,            // Appended immutably; folded into acked_by in memory
        note: Option<SmallStr<200>>,
    },
    VerificationReport {
        kind: VerifyReportKind,           // PieVerify | NetVerifyStandard | NetVerifyMesh
        passed: bool,
        world_ticks: u32,
        peer_count: u16,
        peak_down_kbps: f32,
        state_hash: u64,
        diagnostics: Vec<StructuredDiagnostic>,
    },
}
```

### Closed 22-Variant v2.0 `BusOp` Contract & Shared-Memory Bulk Ref

All rotations across `BusOp` use intrinsic **`EulerRot::YXZ` (`[yaw_deg, pitch_deg, roll_deg]`)**, positions accept either flat `[f32; 3]` (`Cell (0,0,0)`) or explicit `256m` `WorldPosSpec { cell: [i32; 3], local: [f32; 3] }`, and `EntityRef` enables parent-child prefab hierarchies inside a single atomic batch:

```rust
pub enum EntityRef {
    Existing(EntityId),
    BatchLocal(SmallStr<32>),             // Resolves to EntityId assigned earlier in the same CommandBatch
}

pub enum BulkPayloadRef {
    InlineBytes(Vec<u8>),
    SharedMem { shm_name: SmallStr<64>, offset: u64, byte_len: u64, blake3: [u8; 32] },
}

pub enum BusOp {
    UpsertArchetype { manifest: ObjectArchetypeManifest },
    DeleteArchetype { archetype_id: ObjectArchetypeId, cascade_instances: bool },
    SpawnInstance {
        local_ref: Option<SmallStr<32>>,
        name: SmallStr<64>,
        archetype_id: ObjectArchetypeId,
        pos: WorldPosSpec,
        rotation_ypr_deg: [f32; 3],       // Canonical EulerRot::YXZ [yaw, pitch, roll] deg
        scale: [f32; 3],
        parent: Option<(EntityRef, Option<SocketHash>)>,
        volume_id: Option<VolumeId>,
        overrides: BTreeMap<SmallStr<64>, serde_json::Value>,
        tags: Vec<SmallStr<32>>,
        persistent: bool,
    },
    SpawnBulkSoA { archetype_id: ObjectArchetypeId, count: u32, payload: BulkPayloadRef },
    DespawnEntity { entity_id: EntityId },
    SetTransform { entity_id: EntityId, pos: Option<WorldPosSpec>, rotation_ypr_deg: Option<[f32; 3]>, scale: Option<[f32; 3]> },
    PatchComponent { entity_id: EntityId, component: SmallStr<64>, fields: BTreeMap<SmallStr<64>, serde_json::Value> },
    RemoveComponent { entity_id: EntityId, component: SmallStr<64> },
    SetParent { child: EntityRef, parent: Option<(EntityRef, Option<SocketHash>)> },
    AddTag { entity_id: EntityRef, tag: SmallStr<32> },
    RemoveTag { entity_id: EntityRef, tag: SmallStr<32> },
    SetEntityLocks { entity_id: EntityId, transform_locked: Option<bool>, instance_locked: Option<bool> },
    SetGameMode { level_id: SmallStr<64>, rules: GameModeRules },
    SetConfig { config_id: SmallStr<64>, field: SmallStr<64>, value: ConfigValue },
    UpsertBlueprint { path: SmallStr<128>, ron_source: String },
    DeleteBlueprint { path: SmallStr<128> },
    UpsertVolume { volume: InformativeVolume, brief_markdown: Option<String> },
    DeleteVolume { volume_id: VolumeId },
    CreateReviser { ticket: ReviserTicket },
    UpdateReviserStatus { reviser_id: ReviserId, status: ReviserStatus, note: Option<String> },
    DeleteReviser { reviser_id: ReviserId },
    SculptTerrainOrFoliage { cell: [i32; 2], op_kind: TerrainBusOpKind, payload: BulkPayloadRef },
}
```

### Reconciled `sag-bus` Memory Budget (Aligned With Master 6-Column Table)

*(Note: Tier-1 Blueprint Bytecode (`8 MB`) is budgeted under `sag-blueprints` in `TDD-004`, and Offscreen Vision Staging (`48 MB` VRAM/readback) is budgeted under `sag-render` in `TDD-005`—zero double counting.)*

| Allocation Pool | PC Dev | PC / Console / Mobile Ship | 250p Standard Server | 1,000p Mesh Node |
| :--- | :---: | :---: | :---: | :---: |
| **Bounded IPC Reactor & Filtered `watch` Rings (16 Sessions)** | `16 MB` | `0 MB` | `2 MB` *(Admin/Metrics)* | `4 MB` *(Mesh Telemetry)* |
| **Message Board Folded In-Memory Tail Cache (2,000 msgs)** | `8 MB` | `0 MB` | `0 MB` | `0 MB` |
| **Schema, `ObjectArchetype` & Trigram Discovery Cache** | `8 MB` | `0 MB` | `2 MB` | `4 MB` |
| **OS Shared-Memory Bulk Arena (`.sag_cache/shm/`)** | `64 MB` | `0 MB` | `0 MB` | `0 MB` |
| **Change-Ledger Ring & Reversible Delta Index** | `32 MB` | `0 MB` | `0 MB` | `0 MB` |
| **Total `sag-bus` CPU Overhead** | **`128 MB`** | **`0 MB` *(Stripped)*** | **`4 MB`** | **`8 MB`** |

## 4. Networking & Replication

`sag-bus` is strictly a **local-host authoring, diagnostics, and verification control plane** and never exposes editor mutation RPCs over WAN/LAN gameplay sockets:

- **Strict Loopback & Zero-Credential Boundary:** Binds exclusively to `127.0.0.1:0` (never `0.0.0.0`) only while **Open Engine for Connect** is enabled. Every JSON-RPC request carries `auth: session_token` matched in constant time against owner-ACL `.sag_cache/daemon.json`. Because `Sagittarius.exe` delegates code/blueprint generation to external CLI agents (`ureq` removed), **zero cloud LLM API keys ever touch engine memory, logs, or project files**.
- **Multi-Instance PIE & Server-Mesh Inspection (`--instance`):**
  - During Multi-Window PIE or local multi-node `sag-net-mesh` testing, every active `WorldInstance` (`editor`, `pie-standalone`, `pie-server`, `pie-client-0..3`, `mesh-node-0..N`) publishes its own `ArcSwap<PublishedWorldView>`.
  - Agents run `sag --instance pie-client-2 world query` or `sag --instance mesh-node-1 status` to compare client-predicted / interpolated state against authoritative server shards in real time without pausing gameplay.
- **Automated `SimNetBus` & Server-Mesh Verification (`sag net verify`):**
  - `sag net verify --topology standard --clients 16 --duration 30s --rtt-ms 120 --loss 0.08` and `sag net verify --topology mesh --nodes 4 --clients 64 --verify-cell-handoffs` execute deterministically on `SimNetBus` and append a structured `BoardMessage::VerificationReport` to `.sag/board.jsonl`.

## 5. Performance & Profiling Targets

| Operation | Target Latency (p95) | Hard Ceiling | Scale & Concurrency Guarantee |
| :--- | :---: | :---: | :--- |
| **`sag connect` Token Auth & `90s` Lease Registration** | `< 2.0 ms` | `10.0 ms` | Bounded non-blocking reactor (`<= 16` concurrent local sessions) |
| **`sag board post` -> Append `.sag/board.jsonl` & `watch` Push** | `< 1.5 ms` | `8.0 ms` | Immutable O(1) line append + topic-bitmask filtered ring push |
| **`sag discover` / `sag schema` / `sag archetype inspect`** | `< 1.0 ms` | `5.0 ms` | Served wait-free from `ArcSwap<PublishedWorldView>` (`0.00 ms` sim lock) |
| **`sag world query --volume <id>` (`1,000,000`-Entity World)** | `< 1.5 ms` | `8.0 ms` | Loose-octree / BVH leaf traversal (`O(log N + K)`) + `--cursor` pagination |
| **Bulk `SpawnBulkSoA` (`50,000` Instances via `memmap2` SHM)** | `< 4.0 ms` | `15.0 ms` | Zero JSON text parsing; direct `Pod` slice validation off-thread |
| **Tier-1 Blueprint v2 Validate & Flat Bytecode Compile** | `< 0.8 ms` | `3.0 ms` | Single-pass RON schema check + flat `Vec<BpInstruction>` emit |
| **Symbolic Spatial Probe (`reachability` / `clipping` / `sightline`)** | `< 5.0 ms` | `20.0 ms` | Runs on `SharedStaticPhysics` BVH + tiled `NavMesh` snapshot |
| **Speculative `sag world tx` + 300-Tick Full Verify** | `< 180.0 ms` | `750.0 ms` | Off-thread CoW fork running Blueprints + WASM + Rapier + `GameMode` |
| **Stage 1 Main-Thread `BusAndNetIngest` SPSC Commit Drain** | `<= 0.25 ms` | `0.50 ms` | Concurrent CLI query floods add **`< 0.05 ms`** to main simulation thread |

## 6. Tooling & Pipeline Integration

### Canonical On-Disk & Build Pipelines Managed by `sag-bus` / `sag-cli`

- **Conflict-Free `.sag/board.jsonl` & `.sag_cache/ledger.jsonl`:** Both logs use strictly append-only single-line UTF-8 JSON records (`AcknowledgeBatch` and `RevertBatch` append state-transition records to `ledger.jsonl` and `BoardAck` to `board.jsonl`), ensuring project reloads and git merges preserve 100% of review states.
- **Coalesced Atomic Manifest Writer:** Committed mutations to `world/levels/*.ron`, `world/levels/<id>/cells/*.ron`, `objects/*/archetype.ron`, `volumes/*/volume.ron`, `world/revisers/*.ron`, and `configs/*.ron` serialize canonically sorted keys/IDs on a dedicated persistence worker to `<file>.ron.tmp` followed by atomic `std::fs::rename`, suppressing self-triggered `notify` reloads via content-hash stamps.
- **Zero-Config CLI Agent Onboarding (`.sag/AGENT_QUICKSTART.md`):** Every scaffolded project includes a `< 400`-token v2.0 cheat sheet teaching `sag connect`, `sag board watch`, `sag discover`, `sag world query`, `sag world tx --verify`, and `sag net verify` on turn one.
- **Compiler Diagnostic Translator (`sag plugin check`) & Standalone Cooker (`sag build`):** Distills `cargo check --message-format=json` into compact agent-actionable Rust spans, auto-discovers Windows MSVC `link.exe` via `vswhere`, and orchestrates `sag build --release` static AOT + `.sagpak` CAS packaging for external user projects.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Offline `sag.exe` Split-Brain Overwrite When GUI Has Connect `Closed`** | **Critical** | `Sagittarius.exe` writes `.sag_cache/editor.lock` (`{ pid, host_alive, connect_open }`). If `pid` is alive with `connect_open: false`, `sag.exe` aborts offline fallback with `SAG_E001_CONNECT_CLOSED` unless `--force-offline` is explicitly passed. |
| **2** | **Stateless One-Shot CLI Agent Dropping to `Disconnected` During LLM Thinking** | **High** | `sag connect --agent <id>` grants a **`90s` renewable Session Lease** refreshed on every authenticated CLI command; open `sag board watch` streams run separate `5s` keepalives (`15s` drop detection) with disabled socket read timeouts. |
| **3** | **Live IPC `world.tx` Edits Lost on Engine Exit or Crash** | **Critical** | Every committed `CommitTicket` enqueues dirty level/cell/ledger snapshots to the background atomic `temp + rename` persistence worker (flushed deterministically on graceful shutdown and within `250 ms` during live editing). |
| **4** | **Slow or Paused `sag board watch` Terminal Backpressuring Engine Ticks** | **High** | Per-subscriber bounded 256-slot rings with topic-bitmask filtering and drop-oldest conflation (`lagged_seq` watermark) on high-rate `AgentStatus`/`PerfDigest` events guarantee `0.00 ms` backpressure on simulation threads. |
| **5** | **Concurrent Human Gizmo Edit vs. Off-Thread Speculative `world.tx`** | **High** | Speculative `CommitTicket`s record touched `(EntityId, ComponentId)` / `ObjectArchetypeId` sets against `base_world_rev`; if `world_rev` advanced, Stage 1 fast-rebases disjoint edits or rejects overlapping targets with `SAG_E019_REV_CONFLICT`. |
| **6** | **Agent Bypassing `TransformLocked`, `InstanceLocked`, or `human_tuned` Locks** | **High** | `LockGuard` blocks layout moves/deletes on `FLAG_TRANSFORM_LOCKED` entities (while allowing archetype component propagation) and blocks overridden field edits on `FLAG_INSTANCE_LOCKED` / `human_tuned` targets unless an open `ReviserId` or `ObjectComponentRequest` seq authorizes override. |
| **7** | **Mock / Loopback TCP Listener Hanging CI Tests on Early Client Failure** | **Medium** | All `sag-bus` listeners and test harnesses use non-blocking `polling`/poll-timeout accept loops paired with explicit `Arc<AtomicBool>` shutdown wakeups—eliminating unbounded thread-per-socket spawns and infinite `accept()` hangs. |
