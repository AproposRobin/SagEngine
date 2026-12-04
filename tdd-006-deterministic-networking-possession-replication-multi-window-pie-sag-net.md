# [TDD-006] Deterministic Networking, Possession Replication & Multi-Window PIE (sag-net)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-006` |
| **Status** | Draft |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | AIGameEngine / sag-net |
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

**`sag-net`** is Sagittarius Engine v2.0's modular multiplayer, Gameplay Framework replication, and Multi-Window PIE networking subsystem.

Multiplayer bugs—desyncs, broken possession handoffs, rubber-banding, bandwidth spikes, and hot-join stalls—are historically painful for solo creators and impossible for AI agents that cannot manually playtest across two PCs. `sag-net` v2.0 solves multiplayer for **both** human creators and connected CLI agents simultaneously:

1. **Zero Single-Player Overhead:** Implemented as a toggleable core plugin (`#[cfg(feature = "net")]`). Single-player shipping builds compile out `sag-net` completely.
2. **First-Class Gameplay Framework Replication:** Natively enforces AAA authority boundaries across **`GameMode`** (server-only ruleset & match lifecycle), **`PlayerStart`** (authoritative server spawn assignment & clearance check), **`PlayerController`** (owner-only replicated input/camera/session owner), and **`Pawn` / `Character`** (server-authoritative with owner-predicted control and atomic **`Possess` / `Unpossess`** handoff replication across characters, vehicles, turrets, drones, and spectators).
3. **Multi-Window Visual Multiplayer PIE (`sag-director`):** Directly from the PIE toolbar, creators choose **`Standalone`**, **`ListenServer + N Clients`**, or **`DedicatedServer + N Clients`** (`Players: 1..4`) and immediately test live multiplayer across multiple tiled `winit 0.30` windows over a real local loopback `NetTransport`—with optional synthetic latency/loss presets and zero external setup.
4. **Zero-Boilerplate Declarative Replication (`#[sag_component(replicate)]`):** Agents and human engineers tag ECS components with replication authority and quantization bounds; macro codegen emits deterministic bit-packed delta encoders, CoW prediction/reconciliation, and Informative-Volume-aware Spatial Interest Management automatically.
5. **Headless Single-Process N-Client Verification (`SimNetBus`):** Connected CLI agents run `sag net verify` across `1 Server + 16 Clients` inside a single headless process with synthetic RTT, jitter, packet loss, and reordering—catching desyncs, possession race conditions, and bandwidth regressions in seconds.

## 2. System Architecture & Ownership

### Replication, Gameplay Authority & Dual-Transport Architecture

```mermaid
flowchart TD
  subgraph SimLayer["Isolated WorldInstances (sag-world)"]
    GF["Gameplay Framework (GameMode, PlayerStart, PlayerController, Pawn)"]
    Dirty["Archetype Chunk dirty_mask & Schema Registry"]
    Snap["CoW Snapshot Ring (64-256 Ticks)"]
    Spatial["Spatial Index & Informative Volume Zones"]
  end

  subgraph NetCore["sag-net Core Plugin"]
    Auth["Authority & Possession Replicator (Possess/Unpossess Seq)"]
    Codegen["Macro Bit-Packer & Delta Quantizer"]
    Interest["Spatial Interest Manager & Priority Accumulator"]
    Pred["Client Prediction & Reconciliation Engine"]
    LagComp["Server Hitbox Rewind Buffer (250ms)"]
    HashChk["Dev State-Hash Desync Detector"]
  end

  subgraph Transport["Pluggable NetTransport Trait"]
    Quic["Shipping / LAN: QUIC & Encrypted UDP (quinn / console sockets)"]
    LoopPie["Multi-Window PIE: Local Loopback NetTransport (Optional RTT/Loss)"]
    SimBus["Headless CLI Verifier: In-Process SimNetBus (1 Server + N Clients)"]
  end

  GF --> Auth
  Dirty --> Codegen
  Spatial --> Interest
  Interest --> Codegen
  Auth --> Codegen
  Snap --> Pred
  Snap --> LagComp
  Codegen --> Quic
  Codegen --> LoopPie
  Codegen --> SimBus
  Pred --> Quic
  Pred --> LoopPie
  Pred --> SimBus
  HashChk --> SimBus
```

### Gameplay Framework Replication Authority Matrix

| Framework Primitive | Exists On | Authority | Replicated To | Prediction / Channel |
| :--- | :--- | :--- | :--- | :--- |
| **`GameMode` (`GameModeRules`)** | Server Only | Server | Never replicated directly (match summary replicated via `MatchState` component) | Channel `1` (Reliable Ordered) |
| **`PlayerStart` Markers** | Server (Editor Authored) | Server | Never replicated during play; server resolves spawn transform + clearance | Authoritative spawn only |
| **`PlayerController`** | Server + Owning Client | Server | **Owner Only** (`replicate = "OwnerOnly"`); hidden from other clients | Input over Channel `0`; state over Channel `1` |
| **`Pawn` / `Character` (Owned)** | Server + All Relevant Clients | Server | All clients inside Spatial Interest + guaranteed for owning client | **OwnerPredicted** via CoW rewind/replay (Channel `0`) |
| **`Pawn` / `Character` (Remote Proxy)** | Server + Relevant Clients | Server | Delta-quantized transform/animation/state interpolated on remote clients | Channel `0` (Interpolated `60–100 ms`) |
| **`Possess` / `Unpossess` Handoff** | Server → Clients | Server | Owning client (full control swap) + relevant clients (`Pawn.controller` badge/seat) | Channel `1` (Reliable Ordered + `possession_seq`) |

### Multi-Window Visual Multiplayer PIE Modes
Launched in one click from `sag-director`'s PIE toolbar with zero external executables or port configuration:
- **`Standalone`:** Forks `1 PieStandalone` `WorldInstance` rendered in the Main Viewport (`sag-net` bypassed or in single-peer loopback test mode).
- **`ListenServer + N Clients` (`N = 1..3`, 2–4 total windows):** Main Viewport hosts the **ListenServer** (`PieServer`, local `PlayerController 0` + authoritative `GameMode`), while `N` tiled secondary `winit 0.30` windows each run an isolated `PieClient(i)` `WorldInstance` connected over `LoopbackNetTransport`.
- **`DedicatedServer + N Clients` (`N = 1..4`):** Forks a headless `PieServer` `WorldInstance` in the background (with live Server Net-Stats & Ghost Hitbox inspector in the dock) and opens `N` pure client PIE windows so creators verify strict dedicated-server client parity without listen-server shortcuts.

### Authoritative Join, `PlayerStart` Spawn & `Possess` Handoff Flow

```mermaid
sequenceDiagram
  participant Client as PieClient Window
  participant Net as NetTransport (Loopback / QUIC)
  participant Server as Authoritative Server (GameMode)
  participant Pawn as Character / Vehicle Pawn

  Client->>Net: ConnectRequest(client_version, player_profile)
  Net->>Server: Deliver ConnectRequest
  Server->>Server: Spawn PlayerController(owner=Client) and select cleared PlayerStart
  Server->>Pawn: Spawn default_pawn_archetype at PlayerStart transform
  Server->>Server: Execute Possess(controller, pawn, seq=1)
  Server->>Net: ReliableSpawn(PlayerController, Pawn, PossessionHandoff seq=1)
  Net->>Client: Apply Spawn and bind local InputFrame + Camera to Pawn (seq=1)
  Note over Client,Pawn: Player walks to Vehicle and presses Interact
  Client->>Net: InputFrame(seq=1, action=Interact)
  Net->>Server: Validate proximity and Vehicle seat availability
  Server->>Server: Execute Unpossess(character) and Possess(controller, vehicle, seq=2)
  Server->>Net: ReliablePossessionHandoff(old=character, new=vehicle, seq=2)
  Net->>Client: Switch camera socket and input profile to Vehicle (seq=2)
```

### Client Prediction, Reconciliation & Lag Compensation Flow

```mermaid
sequenceDiagram
  participant Client as Client (OwnerPredicted Pawn)
  participant Net as NetTransport (QUIC / Loopback / SimNetBus)
  participant Server as Authoritative Server

  Note over Client: Tick 100: Apply local input (seq=1) and commit CoW Snapshot[100]
  Client->>Net: InputBundle(ticks 98..100 redundant, possession_seq=1, aim, actions)
  Note over Client: Ticks 101..103: Predict ahead smoothly
  Net->>Server: Deliver InputBundle(tick=100, possession_seq=1)
  Server->>Server: Validate possession_seq + simulate Tick 100 (+ 200ms max lag-comp hit check)
  Server->>Net: DeltaSnapshot(ack_tick=100, quantized dirty columns)
  Net->>Client: Receive DeltaSnapshot(ack_tick=100)
  alt Prediction Matches (within epsilon)
    Client->>Client: Release buffered Snapshot[100]
  else Misprediction Detected
    Client->>Client: Restore CoW Snapshot[100] with authoritative server state
    Client->>Client: Fast-replay buffered inputs 101..103 (under 0.4ms)
    Client->>Client: Smooth visual render proxy error over 80ms
  end
```

### Channel Multiplexing (Eliminating Head-of-Line Blocking)

| Channel ID | Mode | Payload |
| :--- | :--- | :--- |
| `0` | Unreliable Sequenced (Datagram) | `InputBundle` (client → server) & `DeltaSnapshot` (server → client) |
| `1` | Reliable Ordered | Entity spawn/despawn manifests, `ArchetypeId` bindings, `GameMode` `MatchState`, `Possess`/`Unpossess` handoffs |
| `2` | Reliable Unordered | One-shot gameplay events (damage confirms, pickups, ability triggers) |
| `3` | Reliable Bulk Stream (Low Priority) | Compressed Hot-Join baseline CoW world snapshot chunks |

## 3. Data Structures & Memory Budget

### Declarative Replication, Possession Wire Structs & PIE Config

```rust
#[sag_component(replicate = "DeltaQuantized", authority = "Server")]
pub struct KinematicState {
    #[quantize(bits = 20, range = -4096.0..4096.0)]
    pub position: Vec3,
    #[quantize(bits = 12, range = -200.0..200.0)]
    pub velocity: Vec3,
    #[quantize(smallest_three = 10)]
    pub rotation: Quat,
}

#[sag_component(replicate = "OwnerOnly", authority = "Server")]
pub struct PlayerControllerNetState {
    pub possessed_pawn: Option<NetEntityId>,
    pub possession_seq: u32,
    pub respawn_timer_ms: u16,
    pub team_id: u8,
}

#[repr(C)]
pub struct InputFrame {
    pub tick: u32,
    pub possession_seq: u32,    // Rejects stale inputs across mid-flight Possess/Unpossess
    pub action_bits: u32,       // Jump, Dash, PrimaryFire, Interact...
    pub move_x_i8: i8,          // Quantized [-1.0, 1.0]
    pub move_z_i8: i8,
    pub aim_yaw_u16: u16,       // 0.0055 deg precision
    pub aim_pitch_i16: i16,
    pub _pad: u16,
} // 20 bytes total; 3-frame redundant bundle = 60 bytes

pub struct PieNetLaunchConfig {
    pub mode: PieNetMode,                     // Standalone | ListenServer | DedicatedServer
    pub player_count: u8,                     // 1..=4 simultaneous visual PIE players
    pub spawn_mode: PieSpawnMode,             // FromPlayerStart | FromHere
    pub emulation: Option<SyntheticNetProfile>, // None (0ms) | LAN | GoodWifi | Lossy4G
}
```

### Interest Management Priority Accumulator
For each `(ClientId, NetEntityId)` pair inside active spatial radius or connected Informative Volume portals:
- A client's own `PlayerController` and currently possessed `Pawn` receive **guaranteed top-priority inclusion** on every snapshot tick regardless of world crowd density.
- All other relevant entities accumulate `accumulator += base_priority * distance_falloff(dist) * velocity_boost(speed)` every tick and pack into the `<= 1,200 byte` MTU packet in descending order before resetting `accumulator = 0.0`, guaranteeing **zero starvation**.

### `sag-net` Memory Budget (0 MB When Stripped for Single-Player)

| Allocation Pool | Client Budget | Multi-Window PIE (1 Server + 3 Clients) | Dedicated Server (64 Players) |
| :--- | :--- | :--- | :--- |
| **Packet & Bit-Writer Slab Pools** | 8 MB | 24 MB | 64 MB |
| **Per-Client Baseline & Delta Ack Buffers** | 12 MB | 36 MB | 192 MB |
| **Input History & Jitter Ring** | 4 MB | 16 MB | 32 MB |
| **Server Lag-Comp Hitbox History (250 ms)** | 0 MB | 12 MB | 64 MB |
| **Interest Management Priority Tables** | 0 MB | 8 MB | 48 MB |
| **Total `sag-net` Resident Ceiling** | **24 MB** | **96 MB** | **400 MB** |

## 4. Networking & Replication

### Bandwidth Budgets & Simulation Rates

| Genre Profile | Sim Tick | Snapshot Rate | Downstream / Client | Upstream / Client | Hard Alert Ceiling |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Competitive Action / Shooter (64p)** | `60 Hz` | `30–60 Hz` | `24–48 KB/s` | `4–10 KB/s` | `> 96 KB/s` down |
| **Co-op Action / RPG (4–16p)** | `30–60 Hz` | `20–30 Hz` | `10–24 KB/s` | `2–6 KB/s` | `> 48 KB/s` down |
| **Deterministic Rollback (2–8p)** | `60 Hz` | `60 Hz Inputs` | `2–8 KB/s` | `2–6 KB/s` | `> 16 KB/s` |

### Anti-Cheat, Ownership & Server Authority Rules
- Clients **never** execute `GameMode` rules, choose `PlayerStart` locations, force `Possess`/`Unpossess`, or mutate health/inventory directly—they send only `InputFrame` intentions and validated interaction requests.
- Server validates `InputFrame.possession_seq` against the `PlayerController`'s current authoritative `possession_seq`, verifies timestamps against sliding drift windows (rejecting speed-hack clock acceleration), and clamps lag-compensation rewind to `<= 200 ms`.
- All live transport payloads are authenticated & encrypted (TLS 1.3 via QUIC or ChaCha20-Poly1305 UDP framing for console sockets); local Multi-Window PIE loopback bypasses TLS handshake overhead for `< 150 ms` playtest startup while executing the exact same packet framing, MTU splitting, and delta bit-packing code paths.

## 5. Performance & Profiling Targets

| Operation | Target | Hard Ceiling | Notes |
| :--- | :--- | :--- | :--- |
| **Multi-Window PIE Launch (`ListenServer + 3 Clients`)** | `<= 150 ms` | `400 ms` | CoW fork + 4 windows + loopback join + initial `Possess` |
| **Possession Handoff End-to-End Transition** | `1 RTT` (`<= 5 ms` PIE) | `1 RTT + 1 tick` | Zero dropped input frames across vehicle/turret swap |
| **Server Delta Encode (64 Clients, Parallel)** | `<= 1.8 ms` | `3.5 ms` | Parallelized per-client across worker threads |
| **Client Snapshot Decode + Apply** | `<= 0.4 ms` | `1.0 ms` | Zero heap allocs; writes directly to SoA columns |
| **Client Misprediction Rewind + 6-Tick Replay** | `<= 0.6 ms` | `1.5 ms` | CoW snapshot restore + deterministic mini-step |
| **Hot-Join Baseline Serialization (10k Entities)** | `<= 8 ms` *(async)* | `20 ms` | Serialized off frozen CoW snapshot on worker thread |
| **Headless 16-Client `SimNetBus` (30s Match)** | `<= 1.5 s` wall time | `4.0 s` | Runs 1,800 ticks x 17 peers in single process |

## 6. Tooling & Pipeline Integration

### Creator Visual Multi-Window PIE & AI Headless Verification

#### 1. Creator Workflow: Multi-Window Multiplayer PIE (`sag-director` Toolbar)
1. In the PIE toolbar, select **`Net Mode`** (`Standalone`, `ListenServer`, or `DedicatedServer`), **`Players` (`1..4`)**, and optional **Network Emulation** (`Instant Loopback`, `Good Wi-Fi 45ms`, `Lossy 4G 120ms / 5% loss`).
2. Click **Play from Player Start** (or **Play from Here**): `WorldManager` forks the isolated PIE worlds, binds them over `LoopbackNetTransport`, and auto-tiles the secondary `winit 0.30` client windows across the monitor.
3. Click any window to drive its `PlayerController` and possessed `Pawn` directly—testing spawn distribution across `PlayerStart` markers, vehicle/turret `Possess`/`Unpossess` handoffs, damage sync, and client prediction live. Press `F4` in any window to toggle server ghost hitboxes, interest zones, and live KB/s + RTT sparklines.
4. Click **Stop PIE**: all secondary windows close cleanly, PIE worlds drop, and the Authored Editor World remains untouched.

#### 2. CLI Agent Workflow: Headless N-Client Verification (`sag net verify`)
Connected CLI agents automatically verify multiplayer gameplay without opening GUI windows via `SimNetBus`, posting structured pass/fail reports to the **Engine Message Board**:

```bash
sag net verify \
  --level world/levels/arena_01.ron \
  --mode dedicated \
  --clients 16 \
  --duration 30s \
  --rtt-ms 120 --jitter-ms 25 --loss 0.08 --reorder 0.02 \
  --verify-possession-handoffs \
  --bot-policy bots/arena_stress.bp.ron
```

1. **Automated Bot & Possession Stress:** Drives 16 headless clients + 1 server inside one process, exercising `PlayerStart` spawn clearance, combat prediction, and vehicle/turret `Possess`/`Unpossess` transitions under harsh packet loss.
2. **Continuous Determinism & Bandwidth Audit:** Samples full ECS state hashes (Rollback mode) or authoritative convergence deltas (Client-Server mode) plus per-client peak KB/s and misprediction counts.
3. **Structured AI Diagnostics:** Emits exact failure payloads (`desync_tick`, offending `ComponentType`, failed `possession_seq`, top-3 bandwidth archetypes, max reconciliation spike ms) so the connected agent fixes quantization bounds or plugin non-determinism autonomously.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Stale `InputFrame`s Arriving Mid-Flight Across `Possess`/`Unpossess` Handoff** | **High** | Every `InputFrame` carries `possession_seq: u32`. When the server switches a `PlayerController` from a `Character` to a `Vehicle` (incrementing `possession_seq`), in-flight datagrams tagged with the previous sequence are discarded cleanly so exiting or entering a vehicle never triggers stray fire or movement. |
| **2** | **Multi-Window PIE Input Focus & Stuck Keys on Window Switch** | **Medium** | Only the OS-focused PIE window reads live keyboard/mouse into its `PlayerController`; on `WindowEvent::Focused(false)`, transient movement/fire axes zero cleanly while the unfocused client continues simulating and replicating (with an optional per-window *"Idle / Test Patrol"* toggle). |
| **3** | **Silent Desyncs in Rollback / Prediction Replay** | **Critical** | Automated `SimNetBus` hash verification compares `EntityId`-sorted archetype checksums on every tick during `sag net verify`, isolating the exact tick and component that diverged. |
| **4** | **Hot-Join (Late Join) Server Hitching & Missing Possession State** | **High** | Server freezes a zero-copy CoW Snapshot on connect, compresses the baseline off-thread, streams over Channel 3, and sends the authoritative `PlayerControllerNetState` + `PossessionHandoff` reliably on Channel 1 before enabling live delta playback. |
| **5** | **Bandwidth Spike During Mass Spawns / Explosions** | **High** | Strict MTU packet cap (`1,200 bytes`) + Priority Accumulator spreads non-critical updates across 2–3 ticks instead of bursting UDP fragments while keeping every client's own `Pawn` guaranteed each tick. |
| **6** | **Packet Loss Dropping Critical One-Shot Events or Possession Swaps** | **High** | `Possess`/`Unpossess` and spawn manifests route over Channel 1 (reliable ordered), gameplay events route over Channel 2 (reliable unordered), and `InputFrame` bundles transmit 3 ticks redundantly to absorb isolated datagram loss. |
| **7** | **Client Clock Drift / Speed-Hack Exploits** | **Medium** | Server tracks client input buffer depth and nudges simulation rate by `+/- 2%` smoothly; excessive ahead-of-window inputs are dropped and rate-limited. |
| **8** | **Console Platform Socket / Relay Certification (PSN / Xbox Live / Switch)** | **Medium** | All replication logic sits cleanly above `NetTransport`; Phase 3 swaps `quinn`/UDP for platform-certified encrypted UDP/relay sockets without altering `sag-net` or Gameplay Framework code. |
