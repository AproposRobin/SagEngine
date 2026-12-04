# [TDD-006] Deterministic Networking, Possession Replication & Multi-Window PIE (sag-net)

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-006` |
| **Status** | Approved |
| **Version** | v2.0 |
| **Author** | Anthony Travis |
| **Project / Module** | Sagittarius Engine / sag-net, sag-net-standard & sag-net-mesh |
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

**`sag-net`**, **`sag-net-standard`**, and **`sag-net-mesh`** deliver **Sagittarius Engine v2.0**'s modular Gameplay Framework replication layer, visual Multi-Window PIE networking, deterministic single-process `SimNetBus` verifier, and **Dual-Plugin Multiplayer Server Architecture**—scaling cleanly from `0 MB` single-player builds to **`2–250` player low-latency servers (`sag-net-standard`)** and **`1,000+` player Star Citizen–style seamless dynamic server meshing (`sag-net-mesh`)**.

1. **Zero Single-Player Overhead & Unified `NetTopologyDriver`:** Gameplay plugins, `GameModeRules`, `PlayerStart`, `PlayerController`, `Pawn`, and `Possess`/`Unpossess` (`1-RTT` `possession_seq` handoffs) program once against core **`sag-net`**. Single-player builds disable `feature = "net"` (`0 MB` overhead), while multiplayer projects select **`sag-net-standard`** or **`sag-net-mesh`** in `project.sag.ron` with zero gameplay code changes.
2. **Plugin 1 — `sag-net-standard` (`2–250p` Single-Server Authoritative MP & Opt-In `2–8p` Lockstep):**
   - Zero-hop direct client-to-`sag-server` (or `ListenServer`) connection over QUIC RFC 9221 Unreliable Datagrams + streams (or `ChaCha20-Poly1305` UDP).
   - Pairs `NetDormancy` (`0` CPU for sleeping props), 2-level spatial grid + `InformativeVolume` portal visibility, and a starvation-free **4-Ring AOI Priority Accumulator** with scoped client **`PredictionIsland` rollback (`< 0.15 ms` in Stage 1)**, Cubic Hermite remote interpolation, sub-tick **`HitboxHistoryRing`** (`250 ms` buffer / `<= 200 ms` rewind clamp), and `.sag_state/` `EmbeddedWalPersistence`. Also supports opt-in **`DeterministicLockstep`** (`2–8p` full-world CoW `WorldSnapshot` rollback).
3. **Plugin 2 — `sag-net-mesh` (`1,000+p` Star Citizen–Style Seamless Dynamic Server Meshing):**
   - **Persistent `sag-gateway` Edge & Decoupled Replication Layer (`MeshReplicationGraph`):** Clients hold **one persistent QUIC session** to an edge `sag-gateway` node across their entire session—walking, flying, or firing across simulation server boundaries incurs **zero socket reconnects, zero loading screens, and zero `NetEntityId(u64)` churn**.
   - **Dynamic `256m` Cell Clustering, `64m` Hot-Cell Sub-Splitting & Nested Object Containers:** Partition orchestrator assigns contiguous **`256m` `WorldCell` clusters** across `1..M` `sag-server --mesh-worker` nodes, dynamically splitting crowded hot cells down to **`64m` octants** (and isolating multi-crew capital ships/interiors as nested child authority containers).
   - **`256m` Boundary Ghost Halo & 1-Tick Fenced Authority Handoff:** Adjacent mesh workers exchange a `60 Hz` **`256m` Ghost Halo** (`MeshHaloProxy` sightlines, kinematic colliders, projectiles, and `HitboxHistoryRing` slices) and transfer crossing pawns/vehicles in **`<= 1` tick** guarded by monotonic **`AuthorityLeaseEpoch(u64)`** split-brain fencing tokens and `AsyncClusterPersistence`.
4. **Multi-Window & Local-Mesh Visual PIE (`sag-director`):** One click launches `Standalone`, `ListenServer + 1..3 Clients`, `DedicatedServer + 1..4 Clients`, or `LocalMesh (2..4 Nodes + Gateway)` across shared-GPU `winit` windows (`Mailbox` unfocused swapchains) with live Server-Mesh Zone & Hitbox overlays.
5. **Virtual-Clock `SimNetBus` CLI Verifier (`sag net verify`):** Simulates `16–64` clients + multi-node server meshes under synthetic RTT, jitter, packet loss, and reordering on a deterministic `BinaryHeap` virtual clock (`0` OS sockets, `0` `sleep`, `< 1.5 s` wall time for a `30 s` match).

## 2. System Architecture & Ownership

### Core Replication Layer & Dual-Plugin (`sag-net-standard` + `sag-net-mesh`) Topology

```mermaid
flowchart TD
  subgraph CoreNet["sag-net Core Replication & Client Prediction Layer"]
    Header["16-Byte PacketHeader, 2-RTT Cookie + SchemaHash Gate & QUIC RFC 9221 / UDP / Loopback / SimNetBus"]
    Codec["NetIdMap (EntityId <-> NetEntityId u64), 256m CellRelativeTransform (0.976mm) & #[quantize] Bit-Packers"]
    ClientPred["Stage 1 Scoped PredictionIsland (<0.15ms), VisualSmoothingTable & Hermite InterpolationBuffer"]
    LagComp["Sub-Tick HitboxHistoryRing (250ms Buffer / <=200ms Rewind Clamp) & 1-RTT possession_seq Handoffs"]
    TopoTrait["pub trait NetTopologyDriver (Stage 1 Ingress & Stage 7 Parallel Egress)"]
  end

  subgraph StdPlugin["Plugin A: sag-net-standard (2-250p Direct & 2-8p Lockstep)"]
    DirectConn["Zero-Hop Client <-> sag-server / ListenServer Connection"]
    FourRing["NetDormancy + 4-Ring Spatial/Portal AOI Priority Accumulator"]
    Lockstep["Opt-In 2-8p DeterministicLockstep (Full-World CoW WorldSnapshot Rollback)"]
  end

  subgraph MeshPlugin["Plugin B: sag-net-mesh (1,000+p Dynamic Server Meshing)"]
    Gateway["sag-gateway Edge Router (Persistent Client QUIC + Merged Replication Stream)"]
    RepLayer["Decoupled Replication Layer (MeshReplicationGraph & Global NetEntityId Directory)"]
    Shards["Dynamic 256m Cell Clusters, 64m Hot-Cell Splits & Nested Object-Container Shards"]
    Halo["256m Boundary Ghost Halo (60Hz Cross-Node Proxies, Projectiles & Hitboxes) + 1-Tick Epoch Handoff"]
  end

  subgraph Persist["sag-world WorldPersistenceBackend"]
    Wal[".sag_state/ Embedded Cell-Delta WAL (Standard) & Fenced Async MMO DB Adapter (Mesh)"]
  end

  Header --> TopoTrait
  Codec --> TopoTrait
  ClientPred --> TopoTrait
  LagComp --> TopoTrait
  TopoTrait --> DirectConn
  DirectConn --> FourRing
  DirectConn --> Lockstep
  TopoTrait --> Gateway
  Gateway <--> RepLayer
  RepLayer <--> Shards
  Shards <-->|"Intra-Mesh 60Hz Halo & 1-Tick Handoff"| Halo
  FourRing --> Wal
  Shards --> Wal
```

### Tick DAG Split (`XDRIFT-07` Resolved) & QUIC RFC 9221 Channel Mapping
- **Stage 1 (`BusAndNetIngest`):** Drains `NetTransport` ingress *before* simulation advances. Servers ingest `InputFrame`s (and intra-mesh `AuthorityHandoffBundle`s); Clients apply reliable Channel `1/2/3` spawns/possession swaps, check `DeltaSnapshot(ack_tick)`, and—on misprediction—rewind and replay **only** the local player's **`PredictionIsland`** (`possessed_pawn` + child socket turrets + predicted abilities) across `ack_tick + 1 ..= client_tick` in **`< 0.15 ms`** regardless of `200,000` world entities!
- **Stage 7 (`ReplicationAndObs`):** Freezes read-only `&World` + `&QuantizedBaselineRing`, runs parallel per-client AOI (`sag-net-standard`) or `MeshReplicationGraph` + `256m` Ghost Halo (`sag-net-mesh`) bit-packing across `JobPool` workers, and flushes transport queues.
- **Zero Head-of-Line Blocking on `QuicNetTransport` (`quinn`):**
  - **Channel `0` (Unreliable Sequenced):** Uses **RFC 9221 QUIC Unreliable Datagrams** (`<= 1,184 B` payload + `16 B` `PacketHeader` = `<= 1,200 B` wire cap) for `InputBundle` and `DeltaSnapshot`.
  - **Channel `1` (Reliable Ordered Stream):** Spawns/despawns, `ArchetypeNetIndex` bindings, `MatchState`, `Possess`/`Unpossess` (`possession_seq`), and `ConfigPatch` dev reloads.
  - **Channel `2` (Reliable Unordered Unidirectional Streams):** One-shot gameplay cues (damage confirms, audio/VFX cues, terrain crater ops).
  - **Channel `3` (Low-Priority Compressed Bulk Stream):** `lz4_flex`-compressed Hot-Join / streamed `WorldCell` CoW baselines.

### Seamless `sag-net-mesh` Boundary Crossing & 1-Tick Authority Handoff Sequence

```mermaid
sequenceDiagram
  participant Client as Client (Persistent QUIC)
  participant GW as sag-gateway + Replication Layer
  participant NodeA as Mesh Worker A (Cell 0,0)
  participant NodeB as Mesh Worker B (Cell 1,0)

  Note over NodeA,NodeB: Pawn approaches within 256m of Cell (1,0) border
  NodeA->>NodeB: Stream 60Hz MeshHaloProxy(NetEntityId, Transform, Collider, Hitbox)
  Note over Client,NodeB: Client already sees Node B entities seamlessly via GW Replication Layer
  Note over NodeA: Tick T: Pawn local.x >= +128.0m -> crosses into Cell (1,0)
  NodeA->>NodeB: AuthorityHandoffBundle(NetEntityId, Epoch=E+1, ECS Columns, Velocity, BpRuntime)
  NodeA->>GW: CommitRouteSwitch(PlayerController, Target=NodeB, EffectiveTick=T+1, Epoch=E+1)
  NodeB->>NodeB: Promote GhostProxy to Authoritative Pawn (Epoch=E+1) as NodeA demotes to GhostProxy
  Client->>GW: InputBundle(Tick T+1, possession_seq) — same QUIC socket, 0 reconnect!
  GW->>NodeB: Forward InputBundle(Tick T+1) -> NodeB simulates Tick T+1 seamlessly
```

## 3. Data Structures & Memory Budget

### 16-Byte Wire Header, `256m` `CellRelativeTransform`, Unified `PlayerController` & `InputFrame`

All `XDRIFT-05` and `XDRIFT-14` schema conflicts are resolved into these canonical structs (`sag-sdk` / `sag-world` / `sag-net`):

```rust
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PacketHeader {
    pub magic_ver: u16,      // 0x5347 ("SG") | v2
    pub flags: u8,           // BIT_COMPRESSED | BIT_FRAGMENT | BIT_HANDSHAKE | BIT_MESH_INTERNAL
    pub channel_id: u8,      // 0..=3
    pub packet_seq: u32,
    pub ack_seq: u32,
    pub ack_bits: u32,       // 32-packet sliding ack mask driving RTT/loss & QuantizedBaselineRing ack
} // Exact 16 bytes LE; datagram payload <= 1,184 B (<= 1,200 B total MTU)

// Closed ReplicationMode enum: None | ServerOnly | OwnerOnly | OwnerPredicted | ServerAuthoritative
#[sag_component(version = 1, replicate = OwnerPredicted)]
pub struct CellRelativeTransform {
    pub cell: [i32; 3],                        // 256m WorldCell (omitted in 35-bit <1.024m fast-delta path!)
    #[quantize(bits = 18, range = -128.0..128.0)]
    pub local_pos: Vec3,                       // 0.976 mm precision across 16,000+ km worlds!
    #[quantize(smallest_three = 10)]
    pub rotation: Quat,                        // 29-bit Quat (or 13-bit yaw-only character fast path)
    #[quantize(bits = 12, range = -200.0..200.0)]
    pub linear_vel: Vec3,
    pub teleport_count: u8,                    // 2-bit wrapping counter: snaps Hermite buffer on teleport
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct InputFrame {
    pub client_tick: u32,
    pub interp_server_tick: u32, // Exact remote view tick for server <=200ms HitboxHistoryRing rewind
    pub possession_seq: u32,     // Discards stale mid-flight inputs across Possess/Unpossess swaps
    pub action_bits: u32,
    pub move_x_i8: i8,
    pub move_z_i8: i8,
    pub aim_yaw_u16: u16,        // 0.0055 deg precision
    pub aim_pitch_i16: i16,
    pub ability_slot: u8,
    pub _pad: u8,
} // Exact 24 bytes; 3-tick redundant bundle = 72 bytes

pub trait NetTopologyDriver: Send + Sync {
    fn ingest_stage1(&mut self, world: &mut WorldInstance, transport: &mut dyn NetTransport);
    fn replicate_stage7(&mut self, world: &WorldInstance, pool: &JobPool, transport: &mut dyn NetTransport);
    fn authority_epoch(&self, cell: [i32; 3]) -> AuthorityLeaseEpoch;
}
```

### Multi-Crew Vehicles & `AuthorityLeaseEpoch` Split-Brain Fencing
- **Multi-Crew Pawns:** Root `VehiclePawn` is `OwnerPredicted` by Driver (`PlayerController A`), while child socket `TurretPawn`s (`ParentSocket("turret_top")`) are `OwnerPredicted` in local rotation/fire by Gunners (`PlayerController B`), composed lock-free during `HierarchyAndAnimSync`.
- **Monotonic Mesh Fencing (`AuthorityLeaseEpoch(u64)`):** Every `256m` cell cluster, `64m` sub-cell, or nested object container carries a strictly increasing `AuthorityLeaseEpoch`. Both `MeshReplicationGraph` and `WorldPersistenceBackend` reject any stale mutation or WAL write carrying `epoch < current_epoch`, mathematically preventing split-brain item duplication or double-damage during node failover.

### Reconciled 6-Column `sag-net*` Memory Budget (`0 MB` When Stripped for Single-Player)

Matches `TDD-001`'s Master Table (`96 / 24 / 24 / 16 / 512 / 768 MB`) across all 6 platform profiles:

| Networking Pool | PC Dev (4-PIE / LocalMesh) | PC Ship Client | Console Client | Mobile Client | 250p `sag-net-standard` | 1,000p `sag-net-mesh` Node |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Packet, Bit-Writer & QUIC/UDP Framing Slabs** | `24 MB` | `8 MB` | `8 MB` | `6 MB` | `96 MB` | `128 MB` |
| **`QuantizedBaselineRing` (`64` Ticks) & Ack State** | `36 MB` | `8 MB` | `8 MB` | `4 MB` | `224 MB` | `256 MB` |
| **`PredictionIsland`, Hermite Interp & Input Rings** | `16 MB` | `8 MB` | `8 MB` | `6 MB` | `48 MB` | `64 MB` |
| **Sub-Tick `HitboxHistoryRing` (`250 ms` Retention)** | `12 MB` | `0 MB` | `0 MB` | `0 MB` | `80 MB` | `96 MB` |
| **4-Ring AOI Tables (`standard`) / `256m` Ghost Halo & RepLayer (`mesh`)** | `8 MB` | `0 MB` | `0 MB` | `0 MB` | `64 MB` | `224 MB` |
| **Total `sag-net*` Resident Ceiling** | **`96 MB`** | **`24 MB`** | **`24 MB`** | **`16 MB`** | **`512 MB`** | **`768 MB`** |

## 4. Networking & Replication

### Bandwidth, Tick Rates & Authority Topologies

| Topology & Genre Profile | Plugin | Sim / Snap Rate | Downstream / Client | Upstream / Client | Authority & Lag-Comp Rules |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Deterministic Lockstep (`2–8p`)** | `sag-net-standard` | `60 / 60 Hz` | `2–8 KB/s` | `2–6 KB/s` | Peer/relay inputs + full-world CoW `WorldSnapshot` rollback |
| **Competitive Action / Survival (`64–250p`)** | `sag-net-standard` | `60 / 30–60 Hz` | `24–48 KB/s` (`96 KB/s` cap) | `4–10 KB/s` | Zero-hop direct server; 4-Ring AOI; `250 ms` ring / `<= 200 ms` rewind clamp |
| **Seamless Open-World MMO (`1,000+p`)** | `sag-net-mesh` | `60 / 20–60 Hz` | `32–64 KB/s` (`112 KB/s` cap) | `4–12 KB/s` | Persistent `sag-gateway` QUIC; `256m`/`64m` cell shards; `256m` Ghost Halo |

### Anti-Cheat, Clock Drift Nudging & Defender-Favoring Lag-Comp
- **Strict Server Authority:** Clients never spawn replicated entities, select `PlayerStart`s, force `Possess` (resolved in deterministic `PeerId` order on server), or forge `AuthorityLeaseEpoch` tokens.
- **2-RTT Cookie & Schema Hash Gate:** Handshake validates stateless HMAC cookies plus `schema_registry_hash` and `config_bake_hash`, immediately rejecting mismatched dev/modded clients with `DisconnectReason::SchemaMismatch`.
- **Smooth `ppm_adjust` Pacing & Sub-Tick Hit Validation:** Server monitors client input queue depth and nudges client `FixedClock.ppm_adjust` within `±2%`. Lag-comp raycasts sub-tick interpolate recorded `HitboxHistoryRing` poses (`<= 200 ms` max rewind out of the `250 ms` ring) with static BVH occlusion checks and a **"Dash/Teleport Break"** rule (`teleport_count` change invalidates stale pre-dash hitboxes).

## 5. Performance & Profiling Targets

| Operation | Target | Hard Ceiling | Architecture & Threading Notes |
| :--- | :---: | :---: | :--- |
| **4-Window Multiplayer PIE Launch (`Tier 3`)** | `<= 150 ms` | `400 ms` | `< 0.5 ms` CoW fork + `Mailbox` unfocused swapchains + loopback join |
| **Scoped Client `PredictionIsland` 6-Tick Replay (Stage 1)** | `< 0.15 ms` | `0.40 ms` | Replays possessed pawn + child sockets only (`O(1)` vs `200k` world entities) |
| **Client Snapshot Decode + `VisualSmoothingTable` Update** | `<= 0.35 ms` | `0.80 ms` | Zero heap allocs; direct `Pod` column writes |
| **Server Parallel Delta Encode (`64p` / `250p` `sag-net-standard`)** | `<= 1.8 ms` / `3.2 ms` | `3.5 ms` / `5.5 ms` | Shared `&World` + `&QuantizedBaselineRing` across `JobPool` workers |
| **`sag-net-mesh` Cross-Node Authority Handoff** | `<= 1 tick` (`16.6 ms`) | `2 ticks` | `0` client reconnects; `0` dropped `InputFrame`s via `sag-gateway` epoch switch |
| **Crashed Mesh Worker Cell Recovery (`WorldPersistenceBackend`)** | `< 500 ms` | `1,500 ms` | Warm standby loads `.sagcell` + fenced `.sag_state` cell-delta tail |
| **`SimNetBus` 16-Client Stress (`30s` @ `120ms` RTT, `8%` Loss)** | `<= 1.5 s` wall | `3.5 s` wall | Virtual-clock `BinaryHeap` (`30,600` peer-ticks, `0` `sleep`, `0` desyncs) |

## 6. Tooling & Pipeline Integration

1. **Visual Multi-Window & Local-Mesh PIE (`sag-director` Toolbar):** Creators pick `Standalone`, `ListenServer`, `DedicatedServer`, or `LocalMesh (2..4 Nodes)`, set `Players: 1..4`, choose optional network emulation (`Instant`, `GoodWifi45ms`, `Lossy4G120ms`), and toggle `ServerMeshInspector` (`F4`) to inspect `256m`/`64m` authority zones, `256m` Ghost Halos, server hitboxes, and per-archetype KB/s sparklines live.
2. **CLI Agent Single-Server & Mesh Stress Verification (`sag net verify`):**
```bash
# Standard 16-client lossy combat & possession verification (<1.5s wall time)
sag net verify --topology standard --clients 16 --duration 30s --rtt-ms 120 --jitter-ms 25 --loss 0.08 --verify-possession-handoffs

# Seamless 4-node dynamic server-mesh boundary, hot-cell split & ghost-halo verification
sag net verify --topology mesh --nodes 4 --clients 64 --duration 30s --rtt-ms 60 --loss 0.03 --verify-cell-handoffs --verify-hot-split
```
   Both commands execute deterministically from `--seed <u64>` inside one headless process and append a `BoardMessage::VerificationReport` to `.sag/board.jsonl`.
3. **Production Deployment Binaries (`sag build`):** Produces stripped `< 64 MB` `sag-server` (configurable as standalone `sag-net-standard` host or `sag-net-mesh` simulation worker) and `sag-gateway` Linux/Windows container-ready binaries.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Server-Mesh Boundary Oscillation ("Ping-Ponging" Across a `256m` Line)** | **Critical** | Applies a **`8.0 m` spatial hysteresis band** on authority handoffs: a pawn crossing `x = +128.0 m` into Node B only transfers back to Node A if it retreats past `x = +120.0 m`, while the `256m` Ghost Halo keeps physics and combat continuous throughout. |
| **2** | **Split-Brain Double-Mutation or Crash During Mesh Handoff** | **Critical** | Source Node freezes the migrating entity and bumps `AuthorityLeaseEpoch(E + 1)` *before* emitting `AuthorityHandoffBundle`; `sag-gateway`, peer nodes, and `WorldPersistenceBackend` drop any packet/WAL record with `< E + 1`. |
| **3** | **300 Players Converging on One `256m` Plaza Overloading a Single Mesh Worker** | **High** | Orchestrator monitors per-cell tick ms; when a `256m` cell exceeds `10 ms` CPU for `3` consecutive seconds, `sag-net-mesh` dynamically sub-splits that cell into **`64m` octant shards** and assigns warm worker nodes seamlessly. |
| **4** | **Projectiles or Sightlines Clipping Invisible Server Borders** | **High** | Every mesh node replicates a **`256m` Boundary Ghost Halo** (`60 Hz` kinematic colliders, pawns, `HitboxHistoryRing` poses, and cross-border projectile handoff tickets) so cross-node sniper shots and explosions resolve identically to single-server play. |
| **5** | **Stale `InputFrame`s Arriving Across `Possess`/`Unpossess` Vehicle Entry** | **High** | `InputFrame.possession_seq` must match `PlayerController.possession_seq`; stale pre-handoff datagrams are discarded cleanly so entering a vehicle never triggers unintended weapon fire. |
| **6** | **Full-World Rewind Stalling `100k`-Entity Client Frames on Misprediction** | **Critical** | Default `ClientServer` mode never rewinds the whole world: Stage 1 rewinds and replays **only** the local `PredictionIsland` (`< 0.15 ms`), decaying visual error via `VisualSmoothingTable` (`(-dt / 0.030).exp()`). |
| **7** | **QUIC Stream Head-of-Line Blocking on Lossy Wi-Fi / Cellular** | **High** | Channel `0` (`InputBundle` & `DeltaSnapshot`) uses **RFC 9221 QUIC Unreliable Datagrams** exclusively—dropped snapshots never stall newer ticks. |
| **8** | **Phase 4 Console Socket & Relay Certification (PSN / Xbox GDK / Switch)** | **Medium** | All replication and mesh/standard drivers sit above `NetTransport`; **Phase 4** swaps `quinn`/UDP for platform-certified encrypted datagram/relay sockets with zero Gameplay Framework changes. |
