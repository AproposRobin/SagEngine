# [TDD-007] Terrain & GPU Foliage, Skeletal Animation, Kira Spatial Audio, GPU VFX & Runtime HUD

| Field | Value |
| :--- | :--- |
| **Document ID** | `TDD-007` |
| **Status** | Approved |
| **Version** | v2.1 |
| **Author** | Anthony Travis |
| **Project / Module** | Sagittarius Engine / sag-terrain, sag-anim, sag-audio, sag-vfx & sag-ui |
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

**`TDD-007`** specifies **Sagittarius Engine v2.0**'s five foundational large-world presentation, character fidelity, acoustic, effects, and player-facing UI crates—**`sag-terrain`**, **`sag-anim`**, **`sag-audio`**, **`sag-vfx`**, and **`sag-ui`**.

Without first-class open-world terrain/foliage, skeletal animation, spatial audio, GPU particles, and a zero-editor-dependency runtime HUD, an engine either caps out at greybox rigid-body arenas or forces creators into tangled third-party plugins. `TDD-007` delivers all five pillars natively—100% unified with **Zero-Content-Browser `objects/<archetype_id>/` ownership**, **`256m` Cell-Relative `WorldPos` coordinates**, **`BLAKE3` CAS deduplication (`TDD-005`)**, **deterministic simulation (`TDD-004`)**, and **Dual-Plugin Multiplayer (`TDD-006`)**:

1. **`sag-terrain` — GPU Geometry Clipmap Terrain, Height-Blended Splatmaps & Voxel-Nanite Foliage Scatter:** Renders multi-kilometer landscapes aligned 1:1 with **`256m x 256m` `WorldCell`s** using GPU clipmap rings (`R16Unorm` / `R32Float` height pyramids + **4–8 layer height-modulated triplanar PBR splatmaps**, `0` CPU index-stitching hitches), live `BusOp::SculptTerrainOrFoliage` sculpting, `Rapier` heightfield collider sync, and deterministic procedural + painted biome scatter (slope/altitude/moisture rules + road/clearing exclusion masks) feeding near-field 3D LODs and **UE5.6 Witcher-4-style Voxel-Nanite `4x4x4`/`8x8x8` micro-voxel tree clusters with 6-Byte SGGX aggregate canopy shading**.
2. **`sag-anim` — Esoterica-Inspired Data-Oriented Skeletal Animation, Pose Task Queues & Procedural Creature Locomotion:** Modeled on **Bobby Anguelov's Esoterica Engine**, strictly separating authoring-time `GraphDefinition` schemas from immutable runtime `Pod`/SoA data (`SkeletonAsset` `.sagskel`, compressed SoA `AnimClip` `.saganim`, and flat compiled bytecode `AnimGraphDef`). During Stage 6 (`HierarchyAndAnimSync`), the bytecode VM evaluates parameter/state transitions, phase-matches locomotion strides via normalized **`SyncTrack`s**, and emits deferred **`PoseTaskQueue`** commands (`SampleClip`, `BlendLinear`, `BlendInertial`, `BoneMaskBlend`, `TwoBoneIk`, `LookAtIk`, `SynthesizeProceduralGait`) executed over pre-allocated `FrameArena` **`PoseBuffer`** scratchpads—supporting deterministic transition root-motion blending, **dual-quaternion & `3x4` (`48 B/bone`) matrix palette skinning**, procedural **quadruped/avian/biped gait & idle-breathing synthesizers** for wildlife and FPS pawns, and `16 MB` on-demand server hitbox reconstruction.
3. **`sag-audio` — `kira` 3D Spatial Audio, Acoustic Volumes & Multi-PIE Focus Mute:** Wraps `kira` behind `pub trait AudioBackend` (`KiraAudioBackend` on client/PIE; `NullAudioBackend` on `sag-server`), binds the 3D spatial `AudioListener` to the active `PlayerController` camera, streams Opus/WAV from `objects/<id>/` audio slots (with built-in procedural synth fallbacks so greybox levels sound alive on frame one!), applies distance attenuation, Doppler, `PhysicsBackend` raycast occlusion low-pass filters, and `InformativeVolume` reverb zones, and enforces **focused-window-only master gain (`1.0` focused / `0.0` unfocused)** in Multi-Window PIE.
4. **`sag-vfx` — GPU Compute Particle, Ribbon & Decal Systems:** Declarative RON VFX emitters (`*.vfx.ron`) attached directly to `objects/<id>/` slots (`muzzle_flash`, `thruster_ribbon`, `impact_sparks`, `ambient_rain`). Executes persistent GPU compute spawn/simulate/compact pipelines (`<= 250,000` active particles), samples `TDD-005`'s **`16x9x24` 3D Froxel light grid** + Reverse-Z depth soft collisions, and seeds spawns via `DeterministicRng` for replay parity.
5. **`sag-ui` — Zero-Editor-Dependency Shipping Runtime HUD & In-Game UI:** Cleanly decoupled from dev-only `sag-director`/`egui` (which strips to `0 MB` in shipping builds). Provides declarative responsive anchor/flex HUD schemas (`ui/*.hud.ron` + Rust widget hooks), crisp multi-channel SDF text, 1–4 draw-call instanced SDF rounded-rect/sprite batching in `sag-render` post-tonemap sRGB space, camera-projected world-space healthbars/objective markers, reactive `@pawn.*` / `@controller.*` / `@cfg.*` bindings, and full Gamepad/Keyboard/Mouse/Touch navigation.

## 2. System Architecture & Ownership

### Five-Pillar Integration Across ECS, Physics, RenderGraph & Audio Threads

```mermaid
flowchart TD
  subgraph WorldSim["CPU Worker Pool: Stages 2..6 (sag-world & TDD-007)"]
    Cells["256m WorldCell Streamer (.sagter Height/Splat Tiles & Foliage Seeds)"]
    PhysHF["PhysicsBackend Heightfield Colliders + Deterministic Root-Motion KCC"]
    AnimEval["Stage 6 sag-anim Parallel SIMD Pose Eval (Blend Trees, IK, Bone SocketTransform)"]
    ServerHB["On-Demand Server Hitbox Bone Evaluator (<=200ms HitboxHistoryRing)"]
  end

  subgraph Extract["Stage 8 RenderAndAudioExtract (<1.0ms)"]
    AudioCmd["sag-audio Command Queue + Focused-Window Multi-PIE Gain Router"]
    UiBind["sag-ui Reactive Layout & @pawn/@controller/@cfg Binding Solver"]
    GpuUpload["Camera-Relative Upload: 3x4 Bone Palettes, Terrain Clipmap Toroidal Deltas & VFX Spawns"]
  end

  subgraph KiraThread["Dedicated Audio Thread (sag-audio / kira)"]
    KiraDSP["Kira 3D Spatial Mixer: Opus Streamer, Raycast Occlusion LPF & Volume Reverb"]
  end

  subgraph GpuGraph["sag-render Declarative RenderGraph (SharedGpuContext)"]
    TerClip["sag-terrain GPU Clipmap Rings + GPU Compute Foliage Scatter -> Hi-Z Indirect"]
    Skinning["sag-anim Vertex/Compute 3x4 Skinning inside Clustered Forward+ Pass"]
    VfxSim["sag-vfx GPU Compute Alive/Dead Ping-Pong + 3D Froxel Lit Billboards/Ribbons"]
    HudPass["sag-ui Post-Tonemap sRGB Batched SDF Text, Flex HUD & World-Space Markers"]
  end

  Cells --> PhysHF
  Cells --> GpuUpload
  AnimEval --> PhysHF
  AnimEval --> ServerHB
  AnimEval --> GpuUpload
  AudioCmd --> KiraDSP
  GpuUpload --> TerClip
  GpuUpload --> Skinning
  GpuUpload --> VfxSim
  UiBind --> HudPass
  TerClip --> Skinning
  Skinning --> VfxSim
  VfxSim --> HudPass
```

### Subsystem Execution & Ownership Rules

1. **`sag-terrain` (Clipmaps, Triplanar Splatting & GPU Foliage):**
   - Each streamed `256m x 256m` `WorldCell` optionally references a `TerrainCellTile` (`257 x 257` `R16Unorm` height samples with a 1-sample shared border + 4-channel `Rgba8Unorm` material weight map + hole mask).
   - **GPU Toroidal Clipmaps:** `6–8` nested clipmap rings (`0.5m` inner vertex spacing out to `64m` horizon rings) update toroidally as the camera moves, morphing smoothly across ring transitions in the vertex shader (`0` T-junction cracks, `0` CPU mesh generation).
   - **GPU Indirect Foliage Scatter & 4-Band Voxel-Nanite Tree Handoff:** Evaluates biome scatter rules (slope, altitude, moisture, 4–8 layer height-blended splat weights, road/clearing exclusion masks, and deterministic `blake3(world_seed, cell_xz, idx)` jitter), frustum + `Hi-Z` culls `100,000+` trees, and drives `VoxelDistanceConfig` (`Low / Medium / High / Ultra` older-GPU profiles): **Band 0** (`0..38m` opaque `meshopt` 3D hero crowns) -> complementary **`IGN` screen-door crossfade** (`30..38m`) -> **Band 1** (`30..1,500m+` `4x4x4` `u64`-bitmask DDA + `1x`-per-pixel 6-Byte SGGX sun-transmissive canopy bricks with pixel-clamped wind flutter) -> **Band 2** (`> 1,500m` `256m` `WorldCell` horizon HLOD).
2. **`sag-anim` (Esoterica-Inspired Bytecode `AnimGraph`, `PoseTaskQueue`, `SyncTrack` & Procedural Wildlife Gaits):**
   - **Strict Runtime vs. Tooling Split:** Authoring tools (`GraphDefinition`) compile state machines, `1D/2D` blend spaces, and bone masks into flat immutable bytecode (`AnimGraphDef`) with zero virtual node pointers or heap allocations per frame.
   - **Deferred `PoseTaskQueue` & `PoseBuffer` Scratchpad:** Evaluating an entity's `AnimGraphInstance` records lightweight Pod `PoseTask` ops into a thread-local queue, then executes SoA clip decompression, `SyncTrack`-aligned stride blending, explicit source/target transition root-motion blending, procedural quadruped/avian/biped gait & idle-breathing synthesis, and **2-bone foot + look-at IK** inside recycled `FrameArena` `PoseBuffer`s with **Update Rate Optimization (`URO`)** (`60/30/15 Hz`).
   - **Dual-Quaternion & `3x4` Skinning + Zero-Lag Bone Sockets:** Outputs volume-preserving dual-quaternions or `48 B/bone` `GpuBoneMat3x4` palettes and resolves `ParentSocket(SocketHash)` (`"hand_r"`, `"muzzle"`, `"head"`) on the exact simulation tick.
3. **`sag-audio` (`kira` Spatial DSP & Acoustic Informative Volumes):**
   - `InformativeVolume`s optionally carry `AcousticZone { reverb_preset, wet_mix, wall_absorption }`. Each frame, `sag-audio` amortizes up to `8` asynchronous `PhysicsBackend::cast_ray` listener-to-emitter occlusion checks across active 3D voices, driving smooth `kira` low-pass filter cutoffs.
   - **Multi-Window PIE Focus Rule:** Only the OS-focused PIE window's `AudioListener` outputs `1.0` master gain; unfocused PIE windows advance virtual voice cursors at `0.0` gain so switching focus (`Alt+Tab` / click) restores spatial audio instantaneously without 4-window echo chaos.
4. **`sag-vfx` & `sag-ui`:**
   - `sag-vfx` simulates particles entirely in GPU storage buffers (`DeadIndices`, `AliveCurr`, `AliveNext`, `DrawIndirectArgs`), lighting translucent smoke/sparks directly from `TDD-005`'s `16x9x24` 3D Froxel grid and fading softly against `Depth32Float`.
   - `sag-ui` compiles `ui/*.hud.ron` anchor/flex trees into flat GPU primitive batches (`UiPrimitive`: rounded SDF rects, progress arcs, atlas icons, MSDF glyphs) rendered in sRGB space after `AgX` tonemapping.

### Synchronized Weapon Fire Across All Five `TDD-007` Pillars

```mermaid
sequenceDiagram
  participant Sim as Stage 4 FixedSimPlugins
  participant Anim as Stage 6 sag-anim
  participant Net as Stage 7 sag-net Channel 2
  participant Extract as Stage 8 RenderAndAudioExtract
  participant GPU as RenderGraph + kira Thread

  Sim->>Sim: Validate PawnInputState(PrimaryFire) & decrement Ammo component
  Sim->>Anim: Trigger upper-body additive montage ("rifle_fire_recoil")
  Sim->>Net: Emit reliable-unordered NetGameplayCue(FireWeapon, socket="muzzle")
  Anim->>Anim: Evaluate SIMD pose & resolve animated world SocketTransform("muzzle")
  Extract->>GPU: Enqueue sag-vfx SpawnBurst("muzzle_flash") at camera-relative muzzle pose
  Extract->>GPU: Enqueue sag-audio PlayOwnedSlot("fire_sfx", pos, raycast_occlusion)
  Extract->>GPU: Reactive sag-ui @pawn.ammo binding updates HUD counter & hitmarker
```

## 3. Data Structures & Memory Budget

### Core Schemas Across `sag-terrain`, `sag-anim`, `sag-audio`, `sag-vfx` & `sag-ui`

```rust
// 1. sag-terrain: 256m x 256m Cell-Aligned Terrain & Foliage Scatter Contract
pub struct TerrainCellManifest {
    pub cell_xz: [i32; 2],                   // Exact match with sag-world 256m WorldCell
    pub min_height_m: f32,
    pub max_height_m: f32,
    pub height_cas_id: AssetId,              // 257x257 R16Unorm (1-texel shared border for crack-free clipmaps & Rapier HF)
    pub splat_cas_id: AssetId,               // Rgba8Unorm material weights + hole mask
    pub foliage_layers: SmallVec<[FoliageLayerSpec; 8]>,
}

// 2. sag-anim: 48-Byte GPU Skinning Matrix & Compact 8-Byte Replicated Anim State
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GpuBoneMat3x4(pub [[f32; 4]; 3]); // 48 bytes/bone (transpose affine; saves 25% bandwidth vs Mat4)

#[sag_component(version = 1, replicate = ServerAuthoritative)]
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct AnimSyncState {
    pub state_id: u16,
    pub normalized_time_unorm16: u16,
    pub move_blend_x_i8: i8,
    pub move_blend_y_i8: i8,
    pub aim_pitch_i8: i8,
    pub montage_trigger_seq: u8,             // Exact 8 bytes total!
}

// 3. sag-audio: Platform-Agnostic AudioBackend Trait
pub trait AudioBackend: Send + Sync {
    fn set_listener(&mut self, listener_pose: WorldTransform, master_gain: f32);
    fn play_spatial(&mut self, clip: AssetId, synth_fallback: SynthPreset, params: SpatialVoiceParams) -> VoiceHandle;
    fn update_occlusion_and_zones(&mut self, ray_occlusions: &[(VoiceHandle, f32)], active_reverb: Option<ReverbSpec>);
}

// 4. Esoterica-Inspired Deferred PoseTask & 6-Byte SGGX Voxel-Nanite Canopy Payload (v2.1)
#[repr(C)]
#[derive(Copy, Clone)]
pub enum PoseTaskOp {
    SampleClip { clip_idx: u16, norm_time: f32, sync_phase: f32 },
    SynthesizeGait { archetype: ProceduralGaitKind, speed_norm: f32, phase: f32 },
    BlendPoses { dst: u8, src_a: u8, src_b: u8, weight: f32, mask_idx: u8 },
    SolveTwoBoneIk { root: u16, mid: u16, end: u16, target_model: [f32; 3], pole: [f32; 3] },
    SolveLookAtIk { bone: u16, target_model: [f32; 3], weight: f32 },
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct SggxMicroflake6B {
    pub sigma_xyz_unorm8: [u8; 3],           // Projected-area scales sqrt(S_xx, S_yy, S_zz) in [0, 1]
    pub corr_xy_xz_yz_snorm8: [i8; 3],       // Off-diagonal correlations r_xy, r_xz, r_yz in [-1, 1]
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct VoxelDistanceConfig {
    pub transition_start_m: f32,             // e.g. 12m (Low/Older GPU) .. 30m (High) .. 48m (Ultra)
    pub near_mesh_end_m: f32,                // e.g. 16m (Low/Older GPU) .. 38m (High) .. 60m (Ultra)
    pub coarse_brick_start_m: f32,           // FineCrownBricks -> CoarseMacroBricks DAG cut
    pub horizon_hlod_start_m: f32,           // Band 1 Voxel Bricks -> Band 2 256m WorldCell HLOD
}
```

```ron
// 4. sag-ui: Declarative Shipping Runtime HUD (ui/combat.hud.ron — Zero egui Dependency)
HudLayoutManifest(
  schema_version: 1,
  id: "ui/combat_hud",
  safe_area_margin_pct: 0.03,
  root_nodes: [
    HudNode(
      id: "health_cluster",
      anchor: BottomLeft(offset_px: (32.0, -32.0)),
      layout: Row(gap_px: 12.0, align: Center),
      children: [
        ProgressBar(bind_ratio: "@pawn.Health.current / @pawn.Health.max", size_px: (240.0, 18.0), fill_rgba: (0.18, 0.85, 0.52, 1.0), corner_radius: 4.0),
        Text(bind_text: "{@pawn.Health.current:0}", font_size_px: 20.0),
      ],
    ),
    HudNode(id: "crosshair", anchor: Center(offset_px: (0.0, 0.0)), widget: Reticle(spread_bind: "@pawn.WeaponSpread.deg")),
  ],
)
```

### Reconciled 6-Column Memory Budgets (`TDD-007` CPU & Shared VRAM Pools)

- **CPU Resident Pool (`192 / 192 / 256 / 64 / 16 / 16 MB`):** Matches Row 4 of `TDD-001`'s Master Table (`Spatial Audio & Skeletal Anim Pools`) 100%.
- **GPU VRAM Sub-Pools (`384 / 352 / 736 / 96 / 0 / 0 MB`):** Accounted directly inside Row 2 of `TDD-001` & `TDD-005`'s `2,304 / 1,536 / 4,096 / 512 MB` GPU ceiling (`256/224/512/64 MB` Terrain/Foliage + `128/128/224/32 MB` VFX/HUD, plus `sag-anim` GPU bone palettes inside `TDD-005`'s MegaBuffer row, and terrain heightfield colliders inside `TDD-004`'s `PhysicsBackend` row—**zero double counting**):

| `TDD-007` Allocation Pool | PC Dev (4-PIE) | PC Shipping | Consoles | Mobile | 250p Standard Server | 1,000p Mesh Node |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sag-audio` (`kira` Opus Ring Buffers & Spatial/Reverb DSP)** | `128 MB` | `128 MB` | `176 MB` | `44 MB` | `0 MB` *(Null)* | `0 MB` *(Null)* |
| **`sag-anim` (`.sagskel`/`.saganim` Clips, SIMD Scratch & Server Hitbox Cache)** | `64 MB` | `64 MB` | `80 MB` | `20 MB` | `16 MB` *(Hitbox/RM)* | `16 MB` *(Hitbox/RM)* |
| **Total `TDD-007` CPU Resident Pool (Master Table Row 4)** | **`192 MB`** | **`192 MB`** | **`256 MB`** | **`64 MB`** | **`16 MB`** | **`16 MB`** |
| *`sag-terrain` Clipmaps & Indirect Foliage *(in `TDD-005` VRAM)*** | *`256 MB`* | *`224 MB`* | *`512 MB`* | *`64 MB`* | *`0 MB`* | *`0 MB`* |
| *`sag-vfx` GPU Particle Pools & `sag-ui` SDF/HUD Atlases *(in `TDD-005` VRAM)*** | *`128 MB`* | *`128 MB`* | *`224 MB`* | *`32 MB`* | *`0 MB`* | *`0 MB`* |

## 4. Networking & Replication

Every `TDD-007` subsystem is engineered for minimal wire bandwidth and seamless compatibility with both `sag-net-standard` and `sag-net-mesh`:

- **Terrain Deformation Deltas & `256m` Mesh Alignment:** Static terrain streams locally from cooked `256m` `.sagter` CAS cells (`0` wire bytes). Runtime destruction/craters replicate via Channel `2` as `12-byte` `TerrainDeformOp { cell_xz: [i16; 2], local_xz_cm: [u16; 2], radius_cm: u16, depth_cm: i16 }`, persist into `.sag_state/` via `WorldPersistenceBackend`, and mirror across `sag-net-mesh` `256m` Boundary Ghost Halos so physics heightfields never diverge at server borders.
- **8-Byte `AnimSyncState` & On-Demand Server Hitbox Reconstruction:** Never replicates bone arrays! Clients blend smoothly from `8-byte` `AnimSyncState`; root-motion displacement executes deterministically inside `FixedSimPhysics` on both `OwnerPredicted` client `PredictionIsland` and server; and servers reconstruct exact skeletal hitbox capsules **lazily** from the `16 MB` `.sagskel`/`.saganim` cache *only* for entities intersected by a broadphase lag-compensated weapon ray (`<= 200 ms` `HitboxHistoryRing`).
- **Event-Driven Audio & VFX Cues (`0` Particle/Audio Stream Bytes):** Continuous ambient/looping emitters (`thruster_ribbon`, `campfire_sfx`) derive locally from replicated entity state; one-shot combat effects replicate as `8–16 byte` `NetGameplayCue` events on Channel `2`.
- **100% Client-Local `sag-ui` Runtime HUD:** `sag-ui` reads local `PlayerController` (`OwnerOnly`), possessed `Pawn`, and `MatchState` ECS components directly—zero widget trees or layout messages ever cross the network.

## 5. Performance & Profiling Targets

| Subsystem & Workload | PC High (`120 FPS`) | PC Base / Console (`60 FPS`) | Mobile (`60 / 30 FPS`) | Dedicated / Mesh Server (`60 Hz`) |
| :--- | :---: | :---: | :---: | :--- |
| **`sag-terrain` GPU Clipmaps + `1M` Indirect Foliage Cull & Draw** | `<= 0.90 ms` GPU | `<= 1.60 ms` GPU | `<= 1.80 ms` GPU | `0.00 ms` GPU (`< 2 us` HF raycast) |
| **`sag-anim` Parallel SIMD Pose Eval (`1,000` Characters w/ URO)** | `<= 0.45 ms` CPU | `<= 0.70 ms` CPU | `<= 0.60 ms` CPU *(250 chars)* | `<= 0.15 ms` CPU *(on-demand hitboxes)* |
| **`sag-anim` GPU `3x4` Palette Upload & Skinning Overhead** | `<= 0.20 ms` GPU | `<= 0.35 ms` GPU | `<= 0.40 ms` GPU | `0.00 ms` |
| **`sag-audio` `kira` 3D Mix (`64` Voices + `8` Async Occlusion Rays)** | `<= 0.35 ms` *(Audio Thread)* | `<= 0.45 ms` *(Audio Thread)* | `<= 0.60 ms` *(32 Voices)* | `0.00 ms` (`NullAudioBackend`) |
| **`sag-vfx` GPU Compute Sim + Froxel-Lit Draw (`250k` Particles)** | `<= 0.55 ms` GPU | `<= 0.95 ms` GPU | `<= 0.80 ms` GPU *(32k)* | `0.00 ms` (`< 0.02 ms` cue emit) |
| **`sag-ui` Layout + Batched SDF HUD (`<= 4` Draw Calls + `64` Markers)** | `<= 0.15 ms` CPU / `0.20 ms` GPU | `<= 0.20 ms` CPU / `0.30 ms` GPU | `<= 0.25 ms` CPU / `0.35 ms` GPU | `0.00 ms` *(stripped)* |

## 6. Tooling & Pipeline Integration

1. **Viewport & Object Editor Authoring (`sag-director`):**
   - Summon `DockTab::TerrainBrush` to sculpt heightmaps, paint PBR splat layers, or brush procedural foliage exclusions directly in the 3D viewport (coalesced into reversible `EditorDelta::TerrainPatch` undo steps).
   - Inside **Object Editor Preview**, drop a rigged `.glb` onto `overrides/` to auto-extract its skeleton, animation clips, and bone sockets (`hand_r`, `muzzle`); scrub clips on a mini timeline, preview attached `.vfx.ron` emitters, and test `kira` 3D spatial falloff & procedural synth fallbacks (`Footstep`, `LaserZap`, `StoneThud`, `Explosion`) before custom `.wav`/`.ogg` audio is recorded.
2. **CLI Agent Authoring & Validation (`sag-cli` & `sag-bus`):**
   - Agents sculpt or generate terrain cells via `BusOp::SculptTerrainOrFoliage` (backed by `.sag_cache/shm/`), author declarative `.anim.ron`, `.vfx.ron`, and `ui/*.hud.ron` manifests with `< 1 ms` schema validation (`sag schema ui`, `sag blueprint check`), and verify responsive HUD layouts across aspect ratios (`16:9`, `21:9`, `32:9`, `4K` HiDPI).
3. **Offline Release Cooking (`sag build --release`):** Packs `.sagter` terrain mip pyramids, quantized `.sagskel`/`.saganim` tracks, streaming Opus banks, and pre-baked MSDF font atlases into deduplicated `.sagpak` CAS archives.

## 7. Edge Cases & Risks

| # | Risk / Edge Case | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **Clipmap Ring T-Junction Cracks or Physics vs. Visual Terrain Mismatch** | **High** | Every `256m` `TerrainCellTile` stores a `257x257` `R16Unorm` grid sharing exact border texels with neighbor cells; GPU clipmaps apply smooth vertex morph zones + vertical skirts, and `PhysicsBackend` samples the **identical** `R16Unorm` array for zero foot-floating or ground clipping. |
| **2** | **Multi-Window PIE 4-Listener Audio Echo & Phase Cancellation** | **High** | `AudioFocusRouter` sets `1.0` master gain strictly on the OS-focused PIE window and `0.0` mute on unfocused PIE windows while advancing virtual voice timelines so focus switches never desync looping audio. |
| **3** | **Client Visual Mesh vs. Server Lag-Comp Hitbox Pose Divergence** | **Critical** | Both client GPU skinning and server `HitboxHistoryRing` evaluate the exact same deterministic `libm`-backed `.saganim` sampler from `AnimSyncState` at `interp_server_tick`. |
| **4** | **`1,000,000+` Foliage & Dense Forest Trees Saturating Quad Overdraw or Popping** | **High** | 2-phase `Hi-Z` culling + stochastic phase-jittered crossfade from `LOD0..LOD2` 3D geometry (`0–48m`) into **Voxel-Nanite `4x4x4`/`8x8x8` Micro-Voxel Cluster-DAGs** with **6-Byte SGGX symmetric microflake canopy shading**, wind sway, and volumetric self-shadowing (`0` flat billboard pop-in). |
| **5** | **Root-Motion Desync Across Client Misprediction or `Possess` Swaps** | **High** | Root-motion deltas are extracted during deterministic simulation (`FixedSimPhysics` KCC velocity) inside `PredictionIsland`—never on the uncapped render thread—and zeroed cleanly on `Possess`/`Unpossess`. |
| **6** | **GPU VFX Particle Pool Overflow During Mass Multiplayer Explosions** | **Medium** | Fixed-size GPU ring buffers (`250k` PC / `32k` Mobile) use atomic wrap-around age-stealing for low-priority cosmetic sparks while reserving guaranteed quota for gameplay-critical telegraph/projectile emitters (`0` runtime GPU reallocations). |
| **7** | **Ultrawide (`32:9`), `4K` HiDPI, or Console Safe-Area HUD Clipping** | **Medium** | `sag-ui` enforces normalized anchor/flex layout with configurable `safe_area_margin_pct` (`3–5%`) and resolution-independent MSDF glyph rendering. |
| **8** | **Terrain Seam or Crater Missing Across `sag-net-mesh` Node Borders** | **High** | `256m` `TerrainCellTile`s align 1:1 with `WorldCell` authority boundaries, and `TerrainDeformOp` records replicate across the `256m` Ghost Halo + `.sag_state/` WAL. |
| **9** | **OOP Animation Graph Heap Churn & Foot-Sliding During Locomotion Blends** | **High** | `sag-anim` compiles authoring graphs into flat Pod bytecode (`AnimGraphDef`), executes deferred `PoseTaskQueue` batches over `FrameArena` `PoseBuffer`s (`0` heap allocs/frame), and phase-locks walk/run/canter strides via Esoterica-style normalized `SyncTrack` markers. |
