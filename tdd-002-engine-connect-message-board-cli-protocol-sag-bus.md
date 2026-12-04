# [TDD-002] Engine Connect, Message Board & CLI Protocol (sag-bus)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-002` |
| **Status** | Draft |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | AIGameEngine / sag-bus |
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

**`sag-bus`** is the native local control plane, connection handshake layer, and asynchronous collaboration bus of **Sagittarius Engine v2.0**. It replaces both brittle third-party MCP wrappers bolted onto legacy engines and abandoned single-shot API-key chatboxes.

Instead of forcing credentials or half-baked chat prompts inside the 3D engine, `sag-bus` empowers creators to click **Open Engine for Connect** in `Sagittarius.exe` and connect **any CLI coding agent** (Antigravity, Claude Code, Codex, Gemini CLI, or a local open-weight CLI agent) cleanly over loopback IPC. Once connected, human creative direction and autonomous agent engineering synchronize seamlessly through the shared **Engine Message Board** (`.sag/board.jsonl` + live IPC stream), backed by Progressive Schema Discovery, Two-Tier Authoring (with 100% real, human-editable Rust underneath), Dual-Mode Perception, and atomic CoW-verified transactions.

### Core Design Pillars Upheld
- **Open Engine for Connect Handshake (`sag connect`):** Opt-in, zero-FFI cross-platform **loopback-only TCP JSON-RPC 2.0** listener (`127.0.0.1:0`, advertised via `.sag_cache/daemon.json` with a per-session bearer token), 1-click copyable attach command in `Sagittarius.exe`, live connection health/heartbeat, and seamless disconnect/reconnect.
- **Shared Engine Message Board (`.sag/board.jsonl` + Live IPC):** Durable, append-only structured collaboration channel readable both as git-friendly JSONL on disk and as a real-time IPC stream (`sag board watch`, `sag board post`, `sag board ack`, `sag board list`). Carries `LevelBlockoutPrompt`, `ReviserNotification`, `ObjectComponentRequest`, `VolumeUpdated`, `AgentStatus`, and `BatchCommitted`.
- **Progressive Schema Discovery:** Never floods an agent's context window with a 100K-token manual. Agents fetch a `< 1 KB` root capability index (`sag discover`) and pull only exact component, archetype, blueprint, gameplay-framework, or config schemas on demand (`sag schema`).
- **Two-Tier Authoring (100% Real, Human-Editable Code Underneath):**
  - **Tier-1 Declarative Logic Blueprints (RON/JSON):** Schema-validated finite state machines, abilities, triggers, wave spawners, and HUD rules—zero Rust compilation, `< 1 ms` validation, ideal for fast iteration and compact local agents.
  - **Tier-2 Lifetime-Free Macro Rust/WASM SDK (`plugins/<name>/`):** Clean, idiomatic Rust crates compiled to sandboxed WASM during dev and statically linked AOT for shipping—equally editable by CLI coding agents and human Rust engineers.
- **Dual-Mode Perception:** Universal **Symbolic/Spatial Probes** (reachability, sightlines, clearances, clipping, elevation slices) paired with on-demand **Multi-Pass Vision Captures** (`RGB`, `Depth`, `Semantic ID`, `Navmesh`) and reference-image captions.
- **Atomic `CommandBatch`, `LockGuard` & Auto-Resolving Revisers:** Every mutation executes atomically on a CoW fork, verifies via headless simulation (including `GameMode`/`PlayerStart`/`Possess` checks), enforces `HumanLocked` and `human_tuned` locks, supports deterministic `DeleteVolume`/`DeleteReviser` cleanup, and auto-resolves linked Revisers when a human acknowledges a batch.

## 2. System Architecture & Ownership

### Control Plane & Engine Message Board Topology

```mermaid
flowchart LR
  subgraph Callers["External CLI Coding Agents"]
    CliAgent["CLI Agent (Antigravity / Claude Code / Codex / Local CLI)"]
    SagCli["sag.exe CLI (connect, board, discover, probe, world tx)"]
  end

  subgraph SagBus["sag-bus Daemon (127.0.0.1:0 JSON-RPC 2.0)"]
    ConnectGate["Open Engine for Connect Gate & Session Registry"]
    BoardSvc["Shared Engine Message Board (.sag/board.jsonl + IPC PubSub)"]
    Disc["Progressive Schema & Archetype Registry"]
    LockGuard["HumanLocked & human_tuned Policy Gate"]
    TxMgr["Atomic CommandBus & Change-Ledger"]
    Probes["Symbolic Spatial Probe Engine"]
    VisReq["Multi-Pass Vision Capture Broker"]
  end

  subgraph Engine["Runtime Subsystems"]
    World["sag-world (Authored World, Archetypes & CoW PIE Forks)"]
    BP["sag-blueprints (Tier-1 VM)"]
    Plug["sag-plugins (Tier-2 Real Rust/WASM Builder)"]
    Cfg["sag-config (Shared Config Store)"]
    Dir["sag-director (Dockable Board, Object Editor & Highlights)"]
  end

  CliAgent <--> SagCli
  SagCli <-->|"Loopback TCP + Session Token"| ConnectGate
  ConnectGate <--> BoardSvc
  ConnectGate --> Disc
  ConnectGate --> LockGuard
  ConnectGate --> Probes
  ConnectGate --> VisReq
  Dir <-->|"Prompts, Revisers, Component Requests, Ack"| BoardSvc
  Dir -->|"Transform Mode / Lock Events"| TxMgr
  LockGuard --> TxMgr
  TxMgr --> World
  TxMgr --> BP
  TxMgr --> Plug
  TxMgr --> Cfg
  TxMgr -->|"BatchCommitted + Diff"| BoardSvc
  Probes --> World
```

### "Open Engine for Connect" & Engine Message Board Handshake

When `Sagittarius.exe` opens a project, the connect gate starts `Closed` (or optionally auto-opens per user preference). Clicking **Open Engine for Connect** binds `std::net::TcpListener` to `127.0.0.1:0`, generates a cryptographically random `session_token`, writes `.sag_cache/daemon.json`, and displays a **1-click Copy Attach Command** button (e.g., `sag connect --project "C:/Projects/my_game"`). Pasting or running that command inside any CLI coding agent completes the handshake, flips the viewport badge to green **`Connected: <agent_name>`**, and streams unread Engine Message Board items immediately:

```mermaid
sequenceDiagram
  participant Creator as Creator (Sagittarius.exe)
  participant Bus as sag-bus Connect & Message Board
  participant Disk as .sag/board.jsonl & daemon.json
  participant Agent as CLI Coding Agent (sag.exe)

  Creator->>Bus: Click Open Engine for Connect
  Bus->>Disk: Write .sag_cache/daemon.json (127.0.0.1:port, pid, token)
  Bus-->>Creator: Show Listening badge and 1-click copyable attach command
  Agent->>Bus: sag connect --agent antigravity --project path
  Bus->>Disk: Verify token and register active session
  Bus-->>Agent: Handshake OK (protocol v2, world_rev, board_head_seq)
  Bus-->>Creator: Update status badge to Connected (live heartbeat)
  Creator->>Bus: Post LevelBlockoutPrompt or ObjectComponentRequest
  Bus->>Disk: Append JSONL envelope (seq N) to .sag/board.jsonl
  Bus-->>Agent: Push board event N over sag board watch stream
  Agent->>Bus: sag board post AgentStatus (Editing / Verifying)
  Bus-->>Creator: Render live agent activity inside Message Board dock
  Agent->>Bus: sag world tx --file patch.ron --verify 300
  alt Verification Passed
    Bus->>Disk: Append BatchCommitted (seq N+1) and update world manifests
    Bus-->>Creator: Show BatchCommitted card with Acknowledge and Revert
    Creator->>Bus: Click Acknowledge (auto-resolves linked Revisers)
    Bus->>Disk: Record ack on seq N and N+1
  else Verification Failed
    Bus-->>Agent: Return StructuredDiagnostic JSON and CoW rollback
  end
```

### Wire Protocol & `sag.exe` CLI Verb Grammar

`sag-bus` speaks newline-delimited **JSON-RPC 2.0** over **loopback-only TCP (`127.0.0.1:0`)** using standard Rust `std::net::TcpListener` for zero-FFI cross-platform parity across Windows, Linux, and macOS. The `sag.exe` CLI wraps every endpoint cleanly so any shell-capable CLI agent operates the engine with **zero MCP boilerplate**:

| CLI Command | Purpose | Typical Response Size |
| :--- | :--- | :--- |
| `sag connect [--agent <name>] [--project <dir>]` | Completes Open-for-Connect handshake, validates token, returns `world_rev` & unread board count | `~350 bytes` |
| `sag status` | Returns connection health, active PIE state, `world_rev`, and Message Board head `seq` | `~300 bytes` |
| `sag board watch [--since <seq>] [--types <csv>]` | Streams live Engine Message Board events as NDJSON (wakes agent instantly on new human prompts/requests) | Streaming JSONL |
| `sag board list [--since <seq>] [--unacked]` | Lists historical or unacknowledged board messages from `.sag/board.jsonl` | `~250 bytes/msg` |
| `sag board post --type <Kind> --body <json>` | Posts `AgentStatus` or clarification replies directly onto the dockable Message Board | `~180 bytes` |
| `sag board ack <seq> [--note <text>]` | Marks a human prompt, Reviser notification, or component request acknowledged | `~160 bytes` |
| `sag discover` | Returns root capability index, active `GameMode`, archetypes, volumes, and open reviser count | `~700–950 bytes` |
| `sag schema <kind> <name>` | Fetches exact JSON Schema + 1 minimal example (`component`, `archetype`, `blueprint`, `config`, `gamemode`) | `~400–1,200 bytes` |
| `sag archetype inspect <id>` | Returns an `ObjectArchetype`'s component stack, owned asset slots, `config_refs`, and instance count | `~500–1,000 bytes` |
| `sag reviser list --open` | Lists open human Reviser pins & object notes with volume/entity IDs and rationale | `~300 bytes/ticket` |
| `sag world query --volume <id> --budget 1500tok` | Token-budgeted semantic summary of entities, archetypes, slots, and locks inside a Volume | `<= 1,500 tokens` |
| `sag probe <kind> [args]` | Runs deterministic spatial probe (`reachability`, `sightline`, `clearance`, `clipping`, `slice`) | `~500–2,000 bytes` |
| `sag blueprint check <path>` | Validates Tier-1 RON/JSON blueprint against schema in `< 1 ms` with typo fix hints | `~200–800 bytes` |
| `sag world tx --file patch.ron --verify 300` | Executes atomic patch on CoW fork, simulates 300 ticks, commits to Authored World or auto-rolls back | `~400–1,500 bytes` |
| `sag pie verify --from-start --ticks 300` | Forks headless PIE world, verifies `GameMode` → `PlayerStart` → `PlayerController::Possess` invariants | `~400–900 bytes` |
| `sag capture --camera <spec> --passes rgb,depth,seg` | Renders offscreen Multi-Pass Agent Vision PNGs + entity legend to `.sag_cache/captures/` | Paths + summary JSON |
| `sag plugin build <name> --hot` | Incremental WASM compile of real Rust crate + epoch/panic smoke test + live hot-swap | `~300–1,200 bytes` |

### Tier-1 Declarative Blueprints & Tier-2 Real Rust Plugins

Tier-1 Blueprints cover ~80% of rapid gameplay logic with `< 1 ms` validation and zero compilation latency, while Tier-2 Rust crates (`plugins/<name>/`) remain **100% clean, idiomatic, human-editable Rust** for complex mechanics:

```ron
// blueprints/turret_guard.bp.ron
Blueprint(
  id: "bp/turret_guard",
  schema_version: 2,
  target_archetype: "arch/turret_guard",
  state_machine: StateMachine(
    initial: "Idle",
    states: {
      "Idle": State(
        on_tick: [
          SenseRadius(tag: "Player", radius: "@cfg.detect_range", out: "target"),
          IfHas("target", Transition("Tracking")),
        ],
      ),
      "Tracking": State(
        on_tick: [
          RotateToward(target: "target", speed_deg: "@cfg.turn_speed"),
          IfLineOfSight("target", [
            CooldownGate(key: "fire", seconds: "@cfg.fire_cooldown", actions: [
              SpawnArchetype(archetype: "arch/plasma_bolt", socket: "muzzle", speed: "@cfg.bolt_speed"),
              PlayOwnedAudio(slot: "fire_sfx"),
            ]),
          ]),
          IfLostTarget("target", timeout: 2.0, Transition("Idle")),
        ],
      ),
    },
  ),
)
```

### Dual-Mode Perception Sequence (Symbolic Probes + Multi-Pass Vision)

```mermaid
sequenceDiagram
  participant Agent as Connected CLI Agent
  participant Bus as sag-bus Probe & Vision Broker
  participant World as sag-world & Rapier3D
  participant Render as wgpu Offscreen Capture

  Agent->>Bus: sag probe reachability --from player_start_01 --to boss_gate
  Bus->>World: Query NavMesh and Swept Capsule (r=0.4m, h=1.8m)
  World-->>Bus: Path found (len=24.6m, min_clearance=1.2m, 0 clips)
  Bus-->>Agent: Compact JSON plus optional 24x24 ASCII elevation slice
  opt Agent Requests Visual Verification
    Agent->>Bus: sag capture --volume arena_01 --passes rgb,depth,semantic_id,navmesh
    Bus->>Render: Render 1024x576 offscreen passes
    Render-->>Bus: PNGs plus EntityId color-legend JSON
    Bus-->>Agent: Image paths and semantic legend
  end
```

## 3. Data Structures & Memory Budget

### Open-for-Connect Descriptor (`.sag_cache/daemon.json`)

```json
{
  "protocol_version": 2,
  "addr": "127.0.0.1:54128",
  "pid": 18420,
  "session_token": "sag_sess_9f3c2a1e84b7d019...",
  "project_root": "C:/Projects/my_game",
  "connect_open": true,
  "opened_at_utc": "2026-12-01T15:10:00Z",
  "connected_agents": [
    { "agent_id": "antigravity-cli", "connected_at_utc": "2026-12-01T15:10:12Z", "last_heartbeat_utc": "2026-12-01T15:14:55Z" }
  ]
}
```

### Shared Engine Message Board Schemas (`.sag/board.jsonl`)

Every line in `.sag/board.jsonl` is a deterministic, self-contained `BoardEnvelope` carrying one of six typed collaboration payloads:

```rust
pub struct BoardEnvelope {
    pub seq: u64,                         // Monotonic sequence number (1, 2, 3...)
    pub timestamp_utc: u64,
    pub author: BoardAuthor,              // Human | CliAgent(SmallStr<48>) | EngineSystem
    pub acked_by: Vec<SmallStr<48>>,      // Populated by sag board ack or Viewport Acknowledge
    pub payload: BoardMessage,
}

pub enum BoardMessage {
    LevelBlockoutPrompt {
        level_id: SmallStr<64>,
        prompt_markdown: String,          // Plain-English Game / Level Direction brief
        target_game_mode: Option<SmallStr<64>>,
        volume_ids: Vec<VolumeId>,
        ref_images: Vec<String>,
    },
    ReviserNotification {
        reviser_id: ReviserId,
        action: ReviserEventKind,         // Created | Updated | Resolved | Deleted
        target: ReviserTarget,            // Entity | Archetype | Volume | WorldPoint
        summary: String,
        allow_lock_override: bool,
    },
    ObjectComponentRequest {
        archetype_id: ArchetypeId,        // Targeted object type from Object Editor Preview
        request_kind: ComponentReqKind,   // AddComponent | ModifyComponent | RemoveComponent | SwapOwnedAsset
        component_name: Option<SmallStr<64>>,
        description: String,              // Human plain-English behavior or asset request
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
        active_seq: Option<u64>,          // Board message seq currently being addressed
        summary: SmallStr<200>,
    },
    BatchCommitted {
        batch_id: ChangeBatchId,
        linked_seqs: Vec<u64>,            // Board messages fulfilled by this commit
        linked_reviser_id: Option<ReviserId>,
        files_touched: Vec<String>,
        entities_changed: u32,
        verify_ticks: u32,
        summary: SmallStr<200>,
    },
}
```

### Atomic Transaction & Diagnostic Structures

```rust
pub struct CommandBatch {
    pub batch_id: ChangeBatchId,
    pub actor: ActorKind,                 // CliAgent(SmallStr<48>) | Human
    pub linked_board_seqs: Vec<u64>,      // Auto-linked in BatchCommitted board event
    pub reviser_id: Option<ReviserId>,    // Auto-resolved when human acknowledges batch
    pub reason: SmallStr<160>,            // Shown in Viewport Change-Ledger highlight
    pub override_locks: bool,             // Permitted only when cited Reviser / Request authorizes it
    pub verify: VerifySpec,               // Headless ticks, GameMode/Possess invariants, max_tick_ms
    pub ops: Vec<BusOp>,                  // Spawn, PatchComponent, UpsertArchetype, UpsertBlueprint, SetConfig, DeleteVolume, DeleteReviser...
}

pub struct StructuredDiagnostic {
    pub severity: Severity,               // Error | Warning | PerfBudget
    pub code: SmallStr<24>,               // e.g., "SAG_E014_LOCKED_ENTITY"
    pub target: DiagnosticTarget,         // Entity | Archetype | Component | BlueprintNode | RustSpan
    pub message: String,
    pub expected_schema: Option<String>,  // Inline mini-schema snippet
    pub suggested_fix: Option<String>,
}
```

- **Lifecycle & Auto-Resolution Rules:** `BusOp` includes **`BusOp::DeleteVolume`** and **`BusOp::DeleteReviser`** for deterministic cleanup, plus **`BusOp::UpsertArchetype`** for propagating Object Editor component/asset updates cleanly across all instances. Executing **`AcknowledgeBatch`** transitions the batch to `Acknowledged`, records an ack on `linked_board_seqs`, and **automatically resolves any linked `ReviserTicket`**.

### Token-Budgeted Query Truncation Engine
To guarantee both frontier and compact local CLI agents operate fast without context bloat, `sag world query` computes an exact token estimate (`chars / 3.8`) as it serializes entities sorted by relevance (Reviser/Board target proximity → Volume center → `EntityId`):
- Level 0 (Default): `EntityId`, `SemanticName`, `ArchetypeId`, rounded `Position(0.01m)`, `Flags` (~18 tokens/entity).
- Level 1 (`--components`): Selected component diffs from archetype defaults only (omits default fields to save 60–80% tokens).
- Overflow behavior: Truncates cleanly at budget ceiling and returns `remaining_count` + cursor token for pagination.

### `sag-bus` Memory Budget (Dev Builds Only — `0 MB` in Shipping)

| Allocation Pool | Ceiling | Lifetime & Notes |
| :--- | :--- | :--- |
| **IPC Ring Buffers & Active Watch Streams** | 16 MB | Pre-allocated slab; supports simultaneous CLI sessions |
| **Engine Message Board In-Memory Tail Cache** | 8 MB | Last 2,000 `BoardEnvelope` entries; full history on `.sag/board.jsonl` |
| **Schema & Archetype Registry Cache** | 8 MB | Loaded at startup + refreshed on plugin/archetype hot-reload |
| **Tier-1 Blueprint Bytecode Store** | 16 MB | Compact flat instruction arrays (retained in shipping: `<= 8 MB`) |
| **Change-Ledger Ring & Index** | 32 MB | Last 1,000 `CommandBatch` records; older spilled to `.sag_cache/ledger.jsonl` |
| **Offscreen Vision Capture Staging** | 48 MB | Ring of 4x 1024x576 RGBA/Depth staging buffers (reused) |
| **Total `sag-bus` Dev Overhead** | **128 MB** | **Stripped cleanly in retail (`feature = "bus"` off)** |

## 4. Networking & Replication

`sag-bus` is strictly a **local-host authoring & collaboration bus** and never exposes gameplay or editor IPC over the network:

- **Strict Loopback & Opt-In Security Boundary:** The IPC daemon binds exclusively to `127.0.0.1:0` (never `0.0.0.0` / LAN / WAN) and only accepts connections when the user has explicitly toggled **Open Engine for Connect** on. Every JSON-RPC call must authenticate with the per-session `session_token` written to gitignored `.sag_cache/daemon.json`. Because `Sagittarius.exe` connects to external CLI coding agents instead of embedding cloud HTTP clients, **zero LLM API keys ever enter the engine or its repositories**.
- **Gameplay Framework & Multiplayer Verification Hooks (`TDD-006`):**
  - `sag schema component <Name>` exposes replication attributes (`UnreliableDelta`, `OwnerPredicted`, quantization ranges) alongside `GameMode`/`PlayerController`/`Pawn` authority rules.
  - `sag net verify --clients 16 --duration 30s --loss 0.08 --rtt-ms 120 --jitter-ms 25` runs `sag-net`'s single-process `SimNetBus` and returns a structured pass/fail digest (desync tick, `Possess` handoff latency, peak downstream KB/s, reconciliation count).
  - `sag pie launch --players 2 --net listen-server` allows an agent (with user consent) to spin up visual Multi-Window PIE for live creator inspection.

## 5. Performance & Profiling Targets

| Operation | Target Latency (p95) | Hard Ceiling | Notes |
| :--- | :--- | :--- | :--- |
| **`sag connect` Handshake & Session Auth** | `< 5 ms` | `20 ms` | Loopback TCP bind + token verification |
| **`sag board post` → Live `watch` Push** | `< 2 ms` | `10 ms` | Append `.sag/board.jsonl` + instant IPC fan-out |
| **`sag discover` / `sag schema` / `sag archetype`** | `< 2 ms` | `10 ms` | Served from in-memory registry cache |
| **`sag world query` (1,000 entities)** | `< 5 ms` | `20 ms` | Runs on read-only CoW snapshot without stalling Render Thread |
| **Tier-1 Blueprint Check & Hot-Swap** | `< 1 ms` | `5 ms` | Schema validate + flat bytecode compile + atomic pointer swap |
| **Symbolic Spatial Probe (`reachability` / `clipping`)** | `< 8 ms` | `30 ms` | Uses active `rapier3d` BVH + baked NavMesh |
| **Atomic `sag world tx` + 300-Tick Headless Verify** | `< 250 ms` | `1,000 ms` | Fork CoW snapshot + headless worker burst |
| **Multi-Pass Agent Vision Capture (4 passes)** | `< 35 ms` | `100 ms` | Async offscreen `wgpu` pass + worker PNG encode |
| **Main-Thread `BusIngest` Drain** | `<= 0.25 ms` | `0.50 ms` | Never blocks interactive 60/120 FPS viewport or PIE |

## 6. Tooling & Pipeline Integration

### Canonical On-Disk Contracts Managed by `sag-bus`

- **Engine Message Board Durability (`.sag/board.jsonl`):** Every message is appended atomically as single-line UTF-8 JSON with monotonic `seq` IDs so `git diff` stays clean, human/agent histories survive restarts, and archived sessions can be rotated cleanly into `.sag/archive/board_<date>.jsonl`.
- **Manifest Determinism:** Whenever `sag-bus` flushes approved world mutations, `ObjectArchetype` edits, or blueprints to disk (`world/levels/*.ron`, `objects/*/archetype.ron`, `blueprints/*.ron`), keys and entity lists are canonically sorted (`EntityId` ascending) so version control captures exact semantic changes with zero noise.
- **Zero-Config CLI Agent Onboarding (`.sag/AGENT_QUICKSTART.md`):** Every Sagittarius project includes a `< 400`-token quickstart file plus a **1-click Copy Attach Command** in `Sagittarius.exe` that teaches Antigravity, Claude Code, Codex, or any local CLI agent the connect + board + verify loop on turn one.
- **Compiler Diagnostic Translator (`sag plugin check`):** Wraps `cargo check --message-format=json` on `plugins/<name>/` and distills compiler output into concise, agent-actionable JSON spans—stripping noisy macro backtraces while preserving exact Rust source locations so both agents and human Rust engineers work on the exact same clean codebase.
- **Reference Image Captioner:** Dropping a `.png`/`.jpg` into a Volume or Level Direction Prompt optionally generates a sibling `refs/<hash>.caption.txt` so text-only CLI agents still grasp the visual mood and architectural intent.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Concurrent Edits (Connected CLI Agent + Human Director Simultaneously)** | **High** | Single-writer `BusIngest` serialization with optimistic revision numbers (`world_rev`). If a human locks, transforms, or edits an archetype while an agent is mid-patch, `sag-bus` rejects conflicting ops with `SAG_E019_REV_CONFLICT` and returns the fresh delta. |
| **2** | **CLI Agent Disconnect or Crash Mid-Task** | **High** | Sessions send `5s` heartbeats; after `15s` of silence, `sag-bus` flips the viewport indicator to `Disconnected` while preserving all unacknowledged `BoardEnvelope` items in `.sag/board.jsonl` so any reconnecting agent resumes seamlessly via `sag board list --unacked`. |
| **3** | **Agent Submitting World Edits While True PIE Is Active** | **High** | `sag-bus` transactions always target the **Authored Editor World** and never mutate running PIE forks unexpectedly; when a batch commits during PIE, the viewport displays a non-blocking `"Authored world updated — Restart PIE to test"` banner. |
| **4** | **Tier-1 Blueprint Infinite Loop / Event Cascade** | **High** | Blueprint VM enforces strict per-entity instruction budgets (`max_ops_per_tick = 256`) and max transition depth (`4` per tick); violations trap cleanly, emit a `StructuredDiagnostic`, and disable only the offending blueprint instance. |
| **5** | **Agent Hallucinating Non-Existent Components, Archetypes, or Slots** | **High** | Every `BusOp` validates against `SchemaRegistry` and `ArchetypeRegistry` before touching `sag-world`, returning Levenshtein closest-match suggestions in `suggested_fix`. |
| **6** | **Agent Bypassing `HumanLocked` or `human_tuned` Guards** | **High** | Enforced inside `sag-bus`'s `LockGuard` prior to commit. Overrides are permitted *only* when the batch cites an open human `ReviserId` or `ObjectComponentRequest` seq targeting that locked entity, archetype, or config. |
| **7** | **Stale `.sag_cache/daemon.json` or Unauthorized Local Process** | **Medium** | On bind, `sag-bus` probes TCP liveness on any existing descriptor and overwrites stale entries; every RPC requires the random `session_token` and is rejected immediately if **Open Engine for Connect** is closed. |
