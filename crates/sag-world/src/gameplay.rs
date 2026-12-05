//! Classic Gameplay Framework (`GameModeRules`, `PlayerStart`, `PlayerController`, `Pawn`,
//! `Possess`/`Unpossess`, `InputFrame -> PawnInputState` routing, swept KCC locomotion) and
//! unified `PieLaunchConfig` (`TDD-003` §3, `TDD-004` §1–4, `XDRIFT-05`).

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::components::{hash_f32, ArchetypeInstance, DashState, Health, LocalTransform, SemanticMeta, Velocity};
use crate::entity::{EntityId, ObjectArchetypeId, SocketHash};
use crate::error::{WorldError, WorldResult};
use crate::world::World;

/// Network topology mode for Play-In-Editor (`XDRIFT-05`, `TDD-003` §3).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PieNetMode {
    #[default]
    Standalone,
    ListenServer,
    DedicatedServer,
    LocalMesh {
        nodes: u8,
    },
}

/// Player spawn origin policy when launching PIE (`XDRIFT-05`, `TDD-003` §3, `TDD-004` §2).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PieSpawnOrigin {
    #[default]
    PlayerStart,
    CameraHere,
}

/// Multi-Window PIE layout arrangement (`TDD-003` §3).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PieWindowLayout {
    #[default]
    SideBySide,
    Grid2x2,
    Cascaded,
    SecondMonitor,
}

/// Synthetic network impairment preset for Multi-PIE & `SimNetBus` testing (`TDD-003` §3).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SyntheticNetProfile {
    Lan2ms,
    GoodWifi45ms,
    Lossy4G120ms,
    Custom {
        rtt_ms: u16,
        jitter_ms: u16,
        loss_pct: f32,
    },
}

/// Unified canonical Play-In-Editor launch configuration (`XDRIFT-05` resolved across `sag-world`,
/// `sag-director`, and `sag-net`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PieLaunchConfig {
    pub net_mode: PieNetMode,
    pub player_count: u8,
    pub spawn_origin: PieSpawnOrigin,
    pub window_layout: PieWindowLayout,
    pub net_emulation: Option<SyntheticNetProfile>,
    /// Optional editor camera `(position, rotation)` used when `spawn_origin == PieSpawnOrigin::CameraHere`.
    #[serde(default)]
    pub camera_here_pose: Option<(Vec3, Quat)>,
}

impl Default for PieLaunchConfig {
    fn default() -> Self {
        Self {
            net_mode: PieNetMode::Standalone,
            player_count: 1,
            spawn_origin: PieSpawnOrigin::PlayerStart,
            window_layout: PieWindowLayout::SideBySide,
            net_emulation: None,
            camera_here_pose: None,
        }
    }
}

/// Genre-agnostic server-authoritative match & spawn rules (`TDD-004` §1, §2, §4).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GameModeRules {
    pub mode_id: String,
    pub default_pawn_archetype: String,
    pub player_count_min: u8,
    pub player_count_max: u8,
    pub respawn_delay_sec: f32,
    pub allow_spectator_fallback: bool,
}

impl Default for GameModeRules {
    fn default() -> Self {
        Self {
            mode_id: "arena_standard".to_string(),
            default_pawn_archetype: "player_avatar".to_string(),
            player_count_min: 1,
            player_count_max: 4,
            respawn_delay_sec: 2.5,
            allow_spectator_fallback: true,
        }
    }
}

/// Clearance-swept player spawn marker component (`16` bytes `Pod`, `COMP_ID_PLAYER_START`).
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Debug, Pod, Zeroable, Serialize, Deserialize)]
pub struct PlayerStart {
    pub clearance_radius: f32,
    pub clearance_height: f32,
    pub spawn_yaw_rad: f32,
    pub player_index: u8,
    pub team_id: u8,
    pub flags: u16,
}

impl Default for PlayerStart {
    fn default() -> Self {
        Self {
            clearance_radius: 0.42,
            clearance_height: 1.80,
            spawn_yaw_rad: 0.0,
            player_index: 0,
            team_id: 0,
            flags: 0,
        }
    }
}

impl PlayerStart {
    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hash_f32(hasher, self.clearance_radius);
        hash_f32(hasher, self.clearance_height);
        hash_f32(hasher, self.spawn_yaw_rad);
        hasher.update(&[self.player_index, self.team_id]);
        hasher.update(&self.flags.to_le_bytes());
    }
}

/// Server/Client player controller owning a `Pawn` via `possession_seq` (`32` bytes `Pod`, `COMP_ID_PLAYER_CONTROLLER`).
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Debug, Pod, Zeroable, Serialize, Deserialize)]
pub struct PlayerController {
    pub possessed_pawn: EntityId,
    pub possession_seq: u32,
    pub camera_socket: SocketHash,
    pub view_yaw_rad: f32,
    pub view_pitch_rad: f32,
    pub player_index: u8,
    pub team_id: u8,
    pub is_local: u8,
    pub is_spectator: u8,
    pub _pad: u32,
}

impl Default for PlayerController {
    fn default() -> Self {
        Self {
            possessed_pawn: EntityId::INVALID,
            possession_seq: 0,
            camera_socket: SocketHash::from_name("head"),
            view_yaw_rad: 0.0,
            view_pitch_rad: 0.0,
            player_index: 0,
            team_id: 0,
            is_local: 1,
            is_spectator: 0,
            _pad: 0,
        }
    }
}

impl PlayerController {
    #[inline]
    pub const fn has_pawn(&self) -> bool {
        !self.possessed_pawn.is_invalid()
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hasher.update(&self.possessed_pawn.raw().to_le_bytes());
        hasher.update(&self.possession_seq.to_le_bytes());
        hasher.update(&self.camera_socket.0.to_le_bytes());
        hash_f32(hasher, self.view_yaw_rad);
        hash_f32(hasher, self.view_pitch_rad);
        hasher.update(&[
            self.player_index,
            self.team_id,
            self.is_local,
            self.is_spectator,
        ]);
    }
}

/// Possessable gameplay character/vehicle entity (`40` bytes `Pod`, `COMP_ID_PAWN`, `TDD-004` §2).
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Debug, Pod, Zeroable, Serialize, Deserialize)]
pub struct Pawn {
    pub controller: EntityId,
    pub possession_seq: u32,
    pub capsule_radius: f32,
    pub capsule_half_height: f32,
    pub step_offset: f32,
    pub move_speed: f32,
    pub jump_speed: f32,
    pub grounded: u8,
    pub is_spectator: u8,
    pub _pad: [u8; 6],
}

impl Default for Pawn {
    fn default() -> Self {
        Self {
            controller: EntityId::INVALID,
            possession_seq: 0,
            capsule_radius: 0.40,
            capsule_half_height: 0.50,
            step_offset: 0.35,
            move_speed: 7.5,
            jump_speed: 8.4,
            grounded: 0,
            is_spectator: 0,
            _pad: [0; 6],
        }
    }
}

impl Pawn {
    #[inline]
    pub const fn is_possessed(&self) -> bool {
        !self.controller.is_invalid()
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hasher.update(&self.controller.raw().to_le_bytes());
        hasher.update(&self.possession_seq.to_le_bytes());
        hash_f32(hasher, self.capsule_radius);
        hash_f32(hasher, self.capsule_half_height);
        hash_f32(hasher, self.step_offset);
        hash_f32(hasher, self.move_speed);
        hash_f32(hasher, self.jump_speed);
        hasher.update(&[self.grounded, self.is_spectator]);
    }
}

const _: () = assert!(std::mem::size_of::<PlayerStart>() == 16);
const _: () = assert!(std::mem::size_of::<PlayerController>() == 32);
const _: () = assert!(std::mem::size_of::<Pawn>() == 40);

/// Summary produced when `GameModeRules` spawns and possesses players at PIE start.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PieSpawnSummary {
    pub controllers: Vec<EntityId>,
    pub pawns: Vec<EntityId>,
    pub spectator_fallbacks: u32,
    pub warnings: Vec<String>,
}

/// Spawns `player_count` (`1..=4`) `PlayerController`s and `Pawn`s into `world` according to
/// `rules` and `config`, performing swept capsule clearance checks (`1.8m` ring in `CameraHere`
/// mode, falling back cleanly to `Spectator` if obstructed per `TDD-004` §2 & §7 Risk #6).
pub fn spawn_and_possess_pie_players(
    world: &mut World,
    rules: &GameModeRules,
    config: &PieLaunchConfig,
) -> WorldResult<PieSpawnSummary> {
    let count = config.player_count.clamp(1, 4) as usize;
    let mut summary = PieSpawnSummary::default();

    // Collect explicit `PlayerStart` markers (falling back to `"spawn"` tagged entities).
    let mut start_markers: Vec<(u8, Vec3, f32, f32, f32)> = Vec::new();
    for eid in world.entities_with_component(crate::components::COMP_ID_PLAYER_START) {
        if let Some(&ps) = world.get_player_start(eid) {
            let pos = world
                .get_local_transform(eid)
                .map(|lt| lt.position)
                .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
            start_markers.push((
                ps.player_index,
                pos,
                ps.spawn_yaw_rad,
                ps.clearance_radius.max(0.2),
                ps.clearance_height.max(1.0),
            ));
        }
    }
    if start_markers.is_empty() {
        for eid in world.sparse().entities_with_tag("spawn") {
            let pos = world
                .get_local_transform(eid)
                .map(|lt| lt.position + Vec3::new(0.0, 0.95, 0.0))
                .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
            start_markers.push((0, pos, 0.0, 0.40, 1.80));
        }
    }
    start_markers.sort_by_key(|m| m.0);

    // If an authored single-player `Player` entity already exists in the level and `player_count == 1`
    // in `PlayerStart` mode, upgrade/possess it cleanly or spawn fresh pawns around markers!
    let existing_players = world.sparse().entities_with_tag("Player");

    // Compute anchor for `CameraHere` mode via downward physics raycast.
    let camera_anchor: (Vec3, f32) = if let Some((cam_pos, cam_rot)) = config.camera_here_pose {
        let ground_y = world
            .physics()
            .raycast(cam_pos, Vec3::NEG_Y, 100.0)
            .map(|hit| hit.point.y + 0.95)
            .unwrap_or_else(|| cam_pos.y.max(1.0));
        let (yaw, _, _) = cam_rot.to_euler(glam::EulerRot::YXZ);
        (Vec3::new(cam_pos.x, ground_y, cam_pos.z), yaw)
    } else if let Some(&(_, p0, yaw0, _, _)) = start_markers.first() {
        (p0, yaw0)
    } else {
        (Vec3::new(0.0, 1.0, 0.0), 0.0)
    };

    let pawn_arch_id = ObjectArchetypeId::from_slug(&rules.default_pawn_archetype);
    let slot_id = format!("slot://char/{}", rules.default_pawn_archetype);

    for p_idx in 0..count {
        let ctrl_id = world.spawn_in_partition(1, crate::entity::FLAG_REPLICATED);
        let ctrl = PlayerController {
            possessed_pawn: EntityId::INVALID,
            possession_seq: 0,
            camera_socket: SocketHash::from_name("head"),
            view_yaw_rad: camera_anchor.1,
            view_pitch_rad: 0.0,
            player_index: p_idx as u8,
            team_id: (p_idx as u8) % 2,
            is_local: u8::from(p_idx == 0 || matches!(config.net_mode, PieNetMode::Standalone)),
            is_spectator: 0,
            _pad: 0,
        };
        world.set_player_controller(ctrl_id, ctrl)?;

        // Reuse existing authored `Player` for Player 0 in `PlayerStart` mode when available & clear!
        if p_idx == 0
            && config.spawn_origin == PieSpawnOrigin::PlayerStart
            && !existing_players.is_empty()
        {
            let existing_pawn = existing_players[0];
            if world.get_pawn(existing_pawn).is_none() {
                world.set_pawn(existing_pawn, Pawn::default())?;
            }
            if world.get_pawn_input(existing_pawn).is_none() {
                world.set_pawn_input(existing_pawn, sag_sdk::PawnInputState::default())?;
            }
            world.possess(ctrl_id, existing_pawn)?;
            summary.controllers.push(ctrl_id);
            summary.pawns.push(existing_pawn);
            continue;
        }

        // Candidate positions: Player 0 at marker/anchor; Players 1..3 on `1.8m` ring!
        let mut candidates: Vec<(Vec3, f32)> = Vec::with_capacity(6);
        match config.spawn_origin {
            PieSpawnOrigin::CameraHere => {
                if p_idx == 0 {
                    candidates.push(camera_anchor);
                } else {
                    let base_angle =
                        ((p_idx - 1) as f32) * (core::f32::consts::TAU / 3.0);
                    for attempt in 0..6 {
                        let angle = base_angle + (attempt as f32) * (core::f32::consts::PI / 3.0);
                        let offset = Vec3::new(
                            sag_kernel::math::cos_f32(angle) * 1.8,
                            0.0,
                            sag_kernel::math::sin_f32(angle) * 1.8,
                        );
                        let cand_xz = camera_anchor.0 + offset;
                        let gy = world
                            .physics()
                            .raycast(cand_xz + Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y, 12.0)
                            .map(|h| h.point.y + 0.95)
                            .unwrap_or(camera_anchor.0.y);
                        candidates.push((Vec3::new(cand_xz.x, gy, cand_xz.z), camera_anchor.1));
                    }
                }
            }
            PieSpawnOrigin::PlayerStart => {
                if let Some(&(_, mpos, myaw, _, _)) = start_markers.get(p_idx) {
                    candidates.push((Vec3::new(mpos.x, mpos.y.max(0.95), mpos.z), myaw));
                }
                for &(_, mpos, myaw, _, _) in &start_markers {
                    let ring_angle = (p_idx as f32) * (core::f32::consts::FRAC_PI_2);
                    let ring_off = if p_idx == 0 {
                        Vec3::ZERO
                    } else {
                        Vec3::new(
                            sag_kernel::math::cos_f32(ring_angle) * 1.8,
                            0.0,
                            sag_kernel::math::sin_f32(ring_angle) * 1.8,
                        )
                    };
                    candidates.push((
                        Vec3::new(mpos.x + ring_off.x, mpos.y.max(0.95), mpos.z + ring_off.z),
                        myaw,
                    ));
                }
                if candidates.is_empty() {
                    let ring_angle = (p_idx as f32) * (core::f32::consts::FRAC_PI_2);
                    let off = if p_idx == 0 {
                        Vec3::ZERO
                    } else {
                        Vec3::new(
                            sag_kernel::math::cos_f32(ring_angle) * 1.8,
                            0.0,
                            sag_kernel::math::sin_f32(ring_angle) * 1.8,
                        )
                    };
                    candidates.push((Vec3::new(off.x, 1.0, off.z), 0.0));
                }
            }
        }

        let chosen = candidates
            .iter()
            .copied()
            .find(|&(pos, _)| world.physics().has_capsule_clearance(pos, 0.38, 0.48));

        match chosen {
            Some((spawn_pos, spawn_yaw)) => {
                let pawn_id = world.spawn_in_partition(1, crate::entity::FLAG_REPLICATED);
                let rot = Quat::from_rotation_y(spawn_yaw);
                world.set_local_transform(
                    pawn_id,
                    LocalTransform {
                        position: spawn_pos,
                        rotation: rot,
                        scale: Vec3::ONE,
                    },
                )?;
                world.set_velocity(pawn_id, Velocity::default())?;
                world.set_health(pawn_id, Health::new(100.0))?;
                world.set_dash_state(pawn_id, DashState::default())?;
                world.set_pawn(pawn_id, Pawn::default())?;
                world.set_pawn_input(pawn_id, sag_sdk::PawnInputState::default())?;
                world.set_archetype_instance(
                    pawn_id,
                    ArchetypeInstance {
                        archetype_id: pawn_arch_id,
                        override_mask: 0,
                    },
                )?;
                world.set_semantic_meta(
                    pawn_id,
                    SemanticMeta {
                        name: format!("PlayerPawn_{p_idx}"),
                        role: "player".to_string(),
                        slot_id: slot_id.clone(),
                        volume_id: None,
                        blueprint_id: None,
                        config_refs: vec!["movement".to_string(), "dash".to_string()],
                    },
                )?;
                world.add_tag(pawn_id, "Player")?;
                world.possess(ctrl_id, pawn_id)?;
                summary.controllers.push(ctrl_id);
                summary.pawns.push(pawn_id);
            }
            None if rules.allow_spectator_fallback => {
                if let Some(pc) = world.get_player_controller_mut(ctrl_id) {
                    pc.is_spectator = 1;
                }
                summary.spectator_fallbacks += 1;
                summary.warnings.push(format!(
                    "All spawn candidates for Player {p_idx} were obstructed; entered Spectator fallback"
                ));
                summary.controllers.push(ctrl_id);
            }
            None => {
                return Err(WorldError::InvalidOperation(format!(
                    "all PlayerStart candidates obstructed for Player {p_idx}"
                )));
            }
        }
    }

    world.sync_hierarchy();
    Ok(summary)
}
