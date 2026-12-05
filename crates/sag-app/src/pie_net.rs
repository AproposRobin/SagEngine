//! Multi-Window & Local-Mesh PIE Network Runtime (`LoopbackNetHub` + `sag-net-standard` &
//! `sag-net-mesh`, `TDD-006` §2, §6).
//!
//! Coordinates zero-socket in-memory PIE topologies inside `Sagittarius.exe`:
//! - `PieNetMode::ListenServer`: `PieServer` hosts Player 0 + `StandardServerDriver` while `PieClient(1..N)` run `StandardClientDriver`.
//! - `PieNetMode::DedicatedServer`: Headless `PieServer` hosts `StandardServerDriver` while `PieClient(0..N)` run `StandardClientDriver`.
//! - `PieNetMode::LocalMesh { nodes }`: `MeshGatewayRouter` + `MeshNode(0..M)` `MeshWorkerDriver`s + `PieClient(0..N)` `MeshClientDriver`s!

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::Vec3;
use parking_lot::RwLock;
use sag_blueprints::BlueprintVm;
use sag_config::ConfigStore;
use sag_kernel::JobPool;
use sag_net::{
    LoopbackNetHub, LoopbackNetTransport, MeshZoneInspectorSnapshot, NetTopologyDriver, PeerId,
    TopologyTelemetry,
};
use sag_net_mesh::{
    worker_peer_id, MeshClientDriver, MeshGatewayRouter, MeshPartitionOrchestrator,
    MeshWorkerDriver,
};
use sag_net_standard::{StandardClientDriver, StandardServerDriver};
use sag_sdk::{ACTION_DASH, ACTION_FIRE, ACTION_JUMP};
use sag_world::{
    BodyKind, EntityId, PhysicsWorld, PieLaunchConfig, PieNetMode, World, WorldInstance,
    WorldInstanceId, WorldManager, COMP_ID_PAWN, COMP_ID_PLAYER_CONTROLLER, FLAG_REPLICATED,
};

use crate::engine::InputFrame;

/// Encodes world-space `InputFrame` + camera `(aim_yaw_rad, aim_pitch_rad)` into a 24-byte
/// `sag_sdk::InputFrame` such that `PawnInputState::wish_dir_3d()` reproduces `input.move_dir`
/// while preserving full 3D camera aim for hitscan lag-compensation and child turret aiming.
fn encode_focused_sdk_input(
    tick: u32,
    possession_seq: u32,
    input: &InputFrame,
    aim_yaw_rad: f32,
    aim_pitch_rad: f32,
) -> sag_sdk::InputFrame {
    let mut action_bits = 0u32;
    if input.dash_pressed {
        action_bits |= ACTION_DASH;
    }
    if input.jump_pressed {
        action_bits |= ACTION_JUMP;
    }
    if input.fire_pressed {
        action_bits |= ACTION_FIRE;
    }
    let horiz = Vec3::new(input.move_dir.x, 0.0, input.move_dir.z);
    let (lx, lz) = if horiz.length_squared() > 1e-6 {
        let dir = horiz.clamp_length_max(1.0);
        let (sy, cy) = sag_sdk::math::sin_cos_f32(aim_yaw_rad);
        (dir.x * cy - dir.z * sy, dir.x * sy + dir.z * cy)
    } else {
        (0.0, 0.0)
    };
    sag_sdk::InputFrame::from_move_and_aim(
        tick,
        possession_seq,
        action_bits,
        [lx, 0.0, lz],
        aim_yaw_rad.to_degrees(),
        aim_pitch_rad.to_degrees(),
    )
}

/// Steps `DashState` (`OwnerPredicted` ability) on all possessed `Pawn`s on an authoritative
/// PIE server or mesh worker using the exact deterministic constants of `PredictionIsland`.
fn step_authoritative_pawn_dashes(world: &mut World, dt: f32) {
    let pawns = world.entities_with_component(COMP_ID_PAWN);
    for pawn_id in pawns {
        let Some(pawn) = world.get_pawn(pawn_id).copied() else {
            continue;
        };
        if !pawn.is_possessed() || pawn.is_spectator != 0 {
            continue;
        }
        let inp = world.get_pawn_input(pawn_id).copied().unwrap_or_default();
        if let Some(mut dash) = world.get_dash_state(pawn_id).copied() {
            dash.remaining_cd = (dash.remaining_cd - dt).max(0.0);
            dash.active_timer = (dash.active_timer - dt).max(0.0);
            if inp.is_pressed(ACTION_DASH) && dash.remaining_cd <= 0.0 {
                dash.remaining_cd = 1.1;
                dash.active_timer = 0.18;
            }
            let active = dash.active_timer > 0.0;
            let _ = world.set_dash_state(pawn_id, dash);
            if active {
                let wish = if inp.move_axis[0].abs() > 1e-4 || inp.move_axis[2].abs() > 1e-4 {
                    inp.wish_dir_3d()
                } else {
                    Vec3::ZERO
                };
                if let Some(vel_mut) = world.get_velocity_mut(pawn_id) {
                    vel_mut.linear.x = wish.x * pawn.move_speed * 2.6;
                    vel_mut.linear.z = wish.z * pawn.move_speed * 2.6;
                }
            }
        }
    }
}

fn sanitize_kcc_pawns_for_net(world: &mut World) {
    let pawns = world.entities_with_component(COMP_ID_PAWN);
    for pawn_id in pawns {
        let _ = world.set_flag(pawn_id, FLAG_REPLICATED);
        if let Some(mut pb) = world.get_physics_body(pawn_id).copied() {
            if pb.kind == BodyKind::Dynamic {
                pb.kind = BodyKind::Kinematic;
                let _ = world.set_physics_body(pawn_id, pb);
            }
        }
    }
}

/// Active in-process Multi-PIE networking runtime (`Standard` or `LocalMesh`).
#[allow(clippy::large_enum_variant)]
pub enum PieNetClusterRuntime {
    Standard {
        #[allow(dead_code)]
        hub: LoopbackNetHub,
        server_instance_id: WorldInstanceId,
        server_driver: StandardServerDriver,
        server_tp: LoopbackNetTransport,
        clients: Vec<(WorldInstanceId, StandardClientDriver, LoopbackNetTransport)>,
    },
    LocalMesh {
        #[allow(dead_code)]
        wan_hub: LoopbackNetHub,
        #[allow(dead_code)]
        cluster_hub: LoopbackNetHub,
        gateway: MeshGatewayRouter,
        gw_wan_tp: LoopbackNetTransport,
        gw_cluster_tp: LoopbackNetTransport,
        workers: Vec<(WorldInstanceId, MeshWorkerDriver, LoopbackNetTransport)>,
        clients: Vec<(WorldInstanceId, MeshClientDriver, LoopbackNetTransport)>,
    },
}

impl PieNetClusterRuntime {
    pub fn from_launch_config(
        cfg: &PieLaunchConfig,
        schema_hash: u64,
        config_hash: u64,
    ) -> Option<Self> {
        let players = cfg.player_count.clamp(1, 4);
        match cfg.net_mode {
            PieNetMode::Standalone => None,
            PieNetMode::ListenServer => {
                let hub = LoopbackNetHub::new(cfg.net_emulation);
                let server_driver =
                    StandardServerDriver::new(schema_hash, config_hash, 2026, 8)
                        .with_local_listen_host();
                let server_tp = hub.create_transport(PeerId::SERVER);
                let mut clients = Vec::new();
                for p in 1..players {
                    let drv = StandardClientDriver::new(
                        schema_hash,
                        config_hash,
                        format!("PIE_P{}", p + 1),
                    );
                    // PeerId(p) maps via `(peer.0 - 1) + local_host_player_offset(1)` -> `player_index = p`!
                    let tp = hub.create_transport(PeerId(u32::from(p)));
                    clients.push((WorldInstanceId::PieClient(p), drv, tp));
                }
                Some(Self::Standard {
                    hub,
                    server_instance_id: WorldInstanceId::PieServer,
                    server_driver,
                    server_tp,
                    clients,
                })
            }
            PieNetMode::DedicatedServer => {
                let hub = LoopbackNetHub::new(cfg.net_emulation);
                let server_driver = StandardServerDriver::new(schema_hash, config_hash, 2026, 8);
                let server_tp = hub.create_transport(PeerId::SERVER);
                let mut clients = Vec::new();
                for p in 0..players {
                    let drv = StandardClientDriver::new(
                        schema_hash,
                        config_hash,
                        format!("PIE_P{}", p + 1),
                    );
                    let tp = hub.create_transport(PeerId(u32::from(p) + 1));
                    clients.push((WorldInstanceId::PieClient(p), drv, tp));
                }
                Some(Self::Standard {
                    hub,
                    server_instance_id: WorldInstanceId::PieServer,
                    server_driver,
                    server_tp,
                    clients,
                })
            }
            PieNetMode::LocalMesh { nodes } => {
                let num_nodes = (nodes.clamp(2, 8)) as u16;
                let wan_hub = LoopbackNetHub::new(cfg.net_emulation);
                let cluster_hub = LoopbackNetHub::new(None);
                let orch = Arc::new(RwLock::new(MeshPartitionOrchestrator::new(num_nodes)));
                let gateway = MeshGatewayRouter::new(
                    num_nodes,
                    schema_hash,
                    config_hash,
                    2026,
                    16,
                    Arc::clone(&orch),
                );
                let gw_wan_tp = wan_hub.create_transport(PeerId::SERVER);
                let gw_cluster_tp = cluster_hub.create_transport(PeerId::SERVER);

                let mut workers = Vec::with_capacity(num_nodes as usize);
                for n in 0..num_nodes {
                    let w_drv = MeshWorkerDriver::new(n, num_nodes, Arc::clone(&orch));
                    let w_tp = cluster_hub.create_transport(worker_peer_id(n));
                    workers.push((WorldInstanceId::MeshNode(n as u8), w_drv, w_tp));
                }

                let mut clients = Vec::with_capacity(players as usize);
                for p in 0..players {
                    let c_drv = MeshClientDriver::new(
                        schema_hash,
                        config_hash,
                        format!("MeshPIE_P{}", p + 1),
                    );
                    let c_tp = wan_hub.create_transport(PeerId(u32::from(p) + 1));
                    clients.push((WorldInstanceId::PieClient(p), c_drv, c_tp));
                }

                Some(Self::LocalMesh {
                    wan_hub,
                    cluster_hub,
                    gateway,
                    gw_wan_tp,
                    gw_cluster_tp,
                    workers,
                    clients,
                })
            }
        }
    }

    /// Synchronizes initial forked CoW PIE world entities with `NetIdMap`s before handshake warmup
    /// so pre-spawned `FLAG_REPLICATED` entities and `Pawn`s never duplicate on `PieClient`s.
    pub fn seed_from_world_manager(&mut self, wm: &mut WorldManager) {
        match self {
            Self::Standard {
                server_instance_id,
                server_driver,
                clients,
                ..
            } => {
                let mut seeded = Vec::new();
                if let Some(mut pw) = wm.pie_mut(*server_instance_id) {
                    sanitize_kcc_pawns_for_net(pw.world_mut());
                    seeded = server_driver.seed_existing_replicated_entities(pw.world_mut());
                }
                for (cid, c_drv, _) in clients.iter_mut() {
                    if let Some(mut cpw) = wm.pie_mut(*cid) {
                        sanitize_kcc_pawns_for_net(cpw.world_mut());
                    }
                    for &(eid, nid) in &seeded {
                        c_drv.net_ids.bind(eid, nid);
                    }
                }
            }
            Self::LocalMesh {
                workers, clients, ..
            } => {
                // `MeshGatewayRouter` spawns authoritative `NetEntityId(10_000 + peer.0)` pawns across
                // `MeshNode(0..M)` on handshake completion; clear offline pre-spawned pawns/controllers first!
                let strip_offline_players = |world: &mut World| {
                    let mut to_remove = world.entities_with_component(COMP_ID_PLAYER_CONTROLLER);
                    to_remove.extend(world.entities_with_component(COMP_ID_PAWN));
                    to_remove.extend(world.sparse().entities_with_tag("Player"));
                    to_remove.sort_unstable();
                    to_remove.dedup();
                    for eid in to_remove {
                        let _ = world.despawn(eid);
                    }
                };
                for (wid, _, _) in workers.iter() {
                    if let Some(mut pw) = wm.pie_mut(*wid) {
                        strip_offline_players(pw.world_mut());
                    }
                }
                for (cid, _, _) in clients.iter() {
                    if let Some(mut pw) = wm.pie_mut(*cid) {
                        strip_offline_players(pw.world_mut());
                    }
                }
            }
        }
    }

    /// Returns the locally possessed `Pawn` entity inside `inst_id` for camera & HUD binding.
    pub fn possessed_pawn_for_instance(
        &self,
        inst_id: WorldInstanceId,
        wm: &WorldManager,
    ) -> Option<EntityId> {
        match self {
            Self::Standard {
                server_instance_id,
                clients,
                ..
            } => {
                if inst_id == *server_instance_id {
                    let world = wm.instance(inst_id)?;
                    for ctrl_id in world.entities_with_component(COMP_ID_PLAYER_CONTROLLER) {
                        if let Some(pc) = world.get_player_controller(ctrl_id) {
                            if pc.player_index == 0
                                && !pc.possessed_pawn.is_invalid()
                                && world.is_alive(pc.possessed_pawn)
                            {
                                return Some(pc.possessed_pawn);
                            }
                        }
                    }
                    None
                } else {
                    clients
                        .iter()
                        .find(|(cid, _, _)| *cid == inst_id)
                        .and_then(|(_, c_drv, _)| c_drv.prediction.possessed_pawn())
                }
            }
            Self::LocalMesh { clients, .. } => clients
                .iter()
                .find(|(cid, _, _)| *cid == inst_id)
                .and_then(|(_, c_drv, _)| c_drv.prediction.possessed_pawn()),
        }
    }

    /// Steps all networked PIE instances (`PieServer` / `MeshGatewayRouter` + `MeshNode(0..M)` +
    /// `PieClient(0..N)`) cleanly once per `60 Hz` tick with zero double-stepping!
    #[allow(clippy::too_many_arguments)]
    pub fn step_cluster_tick(
        &mut self,
        wm: &mut WorldManager,
        pie_runtimes: &mut BTreeMap<WorldInstanceId, (PhysicsWorld, BlueprintVm)>,
        configs: &ConfigStore,
        focused_instance: WorldInstanceId,
        focused_input: &InputFrame,
        aim_yaw_rad: f32,
        aim_pitch_rad: f32,
        pool: &JobPool,
        dt: f32,
        gravity: f32,
    ) {
        match self {
            Self::Standard {
                server_instance_id,
                server_driver,
                server_tp,
                clients,
                ..
            } => {
                // 1. Authoritative `PieServer` Stage 1 -> Sim -> Stage 7
                if let Some(mut pw) = wm.pie_mut(*server_instance_id) {
                    let mut inst = WorldInstance {
                        id: *server_instance_id,
                        world: std::mem::take(pw.world_mut()),
                    };
                    server_driver.ingest_stage1(&mut inst, server_tp);
                    let srv_tick = inst.world.advance_tick() as u32;

                    // Route local ListenServer host input (`player_index == 0`) when `PieServer` is focused!
                    if *server_instance_id == focused_instance {
                        let host_seq = inst
                            .world
                            .entities_with_component(COMP_ID_PLAYER_CONTROLLER)
                            .into_iter()
                            .find_map(|cid| {
                                inst.world
                                    .get_player_controller(cid)
                                    .filter(|pc| pc.player_index == 0)
                                    .map(|pc| pc.possession_seq)
                            })
                            .unwrap_or(0);
                        let host_inp = encode_focused_sdk_input(
                            srv_tick,
                            host_seq,
                            focused_input,
                            aim_yaw_rad,
                            aim_pitch_rad,
                        );
                        inst.world.route_controller_inputs(&[(0, host_inp)]);
                    } else if server_driver.local_host_player_offset() > 0 {
                        let idle_inp = sag_sdk::InputFrame {
                            tick: srv_tick,
                            ..sag_sdk::InputFrame::default()
                        };
                        inst.world.route_controller_inputs(&[(0, idle_inp)]);
                    }

                    step_authoritative_pawn_dashes(&mut inst.world, dt);
                    inst.world.step_kcc_pawns(dt, gravity);
                    if let Some((phys, bp)) = pie_runtimes.get_mut(server_instance_id) {
                        phys.gravity = Vec3::new(0.0, -gravity, 0.0);
                        let _ = bp.tick_all(&mut inst.world, phys, configs, dt);
                        phys.step(&mut inst.world, dt);
                    }
                    inst.world.sync_hierarchy_with_pool(pool);
                    server_driver.post_sim_handoffs(&mut inst, server_tp);
                    server_driver.replicate_stage7(&inst, pool, server_tp);
                    *pw.world_mut() = inst.world;
                }

                // 2. Client Stage 1 -> Scoped `PredictionIsland` -> Stage 7 across all `PieClient`s
                for (cid, c_drv, c_tp) in clients.iter_mut() {
                    if let Some(mut pw) = wm.pie_mut(*cid) {
                        let mut inst = WorldInstance {
                            id: *cid,
                            world: std::mem::take(pw.world_mut()),
                        };
                        let phys_opt = pie_runtimes.get(cid).map(|(p, _)| p);
                        c_drv.ingest_stage1(&mut inst, c_tp);
                        let c_tick = inst.world.advance_tick() as u32;
                        let sdk_inp = if *cid == focused_instance {
                            encode_focused_sdk_input(
                                c_tick,
                                c_drv.prediction.possession_seq(),
                                focused_input,
                                aim_yaw_rad,
                                aim_pitch_rad,
                            )
                        } else {
                            sag_sdk::InputFrame {
                                tick: c_tick,
                                possession_seq: c_drv.prediction.possession_seq(),
                                ..sag_sdk::InputFrame::default()
                            }
                        };
                        c_drv.prediction.predict_local_tick(
                            c_tick,
                            sdk_inp,
                            &mut inst.world,
                            phys_opt,
                            dt,
                            gravity,
                        );
                        c_drv.smoothing.decay_frame(dt);
                        inst.world.sync_hierarchy_with_pool(pool);
                        c_drv.queue_local_input(sdk_inp);
                        c_drv.replicate_stage7(&inst, pool, c_tp);
                        *pw.world_mut() = inst.world;
                    }
                }
            }

            Self::LocalMesh {
                gateway,
                gw_wan_tp,
                gw_cluster_tp,
                workers,
                clients,
                ..
            } => {
                // 1. Gateway routes incoming client handshakes/inputs to workers
                gateway.step_gateway_tick(pool, gw_wan_tp, gw_cluster_tp);

                // 2. Step all `MeshNode(0..M)` workers (`256m` Ghost Halo + `<= 1` tick fenced handoffs!)
                for (wid, w_drv, w_tp) in workers.iter_mut() {
                    if let Some(mut pw) = wm.pie_mut(*wid) {
                        let mut inst = WorldInstance {
                            id: *wid,
                            world: std::mem::take(pw.world_mut()),
                        };
                        w_drv.ingest_stage1(&mut inst, w_tp);
                        inst.world.advance_tick();
                        step_authoritative_pawn_dashes(&mut inst.world, dt);
                        inst.world.step_kcc_pawns(dt, gravity);
                        if let Some((phys, bp)) = pie_runtimes.get_mut(wid) {
                            phys.gravity = Vec3::new(0.0, -gravity, 0.0);
                            let _ = bp.tick_all(&mut inst.world, phys, configs, dt);
                            phys.step(&mut inst.world, dt);
                        }
                        inst.world.sync_hierarchy_with_pool(pool);
                        w_drv.post_sim_handoffs(&mut inst, w_tp);
                        w_drv.replicate_stage7(&inst, pool, w_tp);
                        *pw.world_mut() = inst.world;
                    }
                }

                // 3. Gateway fans out worker spawns, fenced handoffs, and quantized state batches to clients
                gateway.step_gateway_tick(pool, gw_wan_tp, gw_cluster_tp);

                // 4. Step all `PieClient(0..N)` windows connected persistently to `MeshGatewayRouter`
                for (cid, c_drv, c_tp) in clients.iter_mut() {
                    if let Some(mut pw) = wm.pie_mut(*cid) {
                        let mut inst = WorldInstance {
                            id: *cid,
                            world: std::mem::take(pw.world_mut()),
                        };
                        let phys_opt = pie_runtimes.get(cid).map(|(p, _)| p);
                        c_drv.ingest_stage1(&mut inst, c_tp);
                        let c_tick = inst.world.advance_tick() as u32;
                        let sdk_inp = if *cid == focused_instance {
                            encode_focused_sdk_input(
                                c_tick,
                                c_drv.prediction.possession_seq(),
                                focused_input,
                                aim_yaw_rad,
                                aim_pitch_rad,
                            )
                        } else {
                            sag_sdk::InputFrame {
                                tick: c_tick,
                                possession_seq: c_drv.prediction.possession_seq(),
                                ..sag_sdk::InputFrame::default()
                            }
                        };
                        c_drv.prediction.predict_local_tick(
                            c_tick,
                            sdk_inp,
                            &mut inst.world,
                            phys_opt,
                            dt,
                            gravity,
                        );
                        c_drv.smoothing.decay_frame(dt);
                        inst.world.sync_hierarchy_with_pool(pool);
                        c_drv.queue_local_input(sdk_inp);
                        c_drv.replicate_stage7(&inst, pool, c_tp);
                        *pw.world_mut() = inst.world;
                    }
                }
            }
        }
    }

    pub fn telemetry(&self) -> TopologyTelemetry {
        match self {
            Self::Standard { server_driver, .. } => server_driver.telemetry(),
            Self::LocalMesh { gateway, .. } => {
                let snap = gateway.inspector_snapshot();
                TopologyTelemetry {
                    topology_name: "sag-net-mesh (LocalMesh)".into(),
                    connected_peers: snap.connected_clients as usize,
                    replicated_entities: gateway.graph.entity_count(),
                    dormant_entities: 0,
                    downstream_kbps_per_client: gateway.avg_downstream_kbps(),
                    upstream_kbps_per_client: 0.0,
                    peak_downstream_kbps: gateway.peak_downstream_kbps(),
                    avg_rtt_ms: 0.0,
                    loss_rate: 0.0,
                    misprediction_replays: 0,
                    possession_swaps_completed: snap.total_fenced_handoffs,
                }
            }
        }
    }

    pub fn mesh_inspector(&self) -> Option<MeshZoneInspectorSnapshot> {
        match self {
            Self::Standard { .. } => None,
            Self::LocalMesh { gateway, .. } => Some(gateway.inspector_snapshot()),
        }
    }
}
