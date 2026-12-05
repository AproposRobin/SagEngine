//! Deterministic `SimNetBus` Multi-Peer Stress Verifier for `sag-net-standard` (`TDD-006` §5, §6):
//! `sag net verify --topology standard --clients 16 --duration 30s --rtt-ms 120 --jitter-ms 25 --loss 0.08 --reorder 0.02 --verify-possession-handoffs`

use std::time::Instant;

use glam::Vec3;
use sag_kernel::{DeterministicRng, JobPool};
use sag_net::{
    DisconnectReason, NetTopologyDriver, PeerId, SimNetBus, SimNetConfig, SimNetEndpoint,
};
use sag_sdk::{InputFrame, ACTION_DASH, ACTION_FIRE};
use sag_world::{
    LocalTransform, Pawn, SchemaRegistry, SocketHash, Velocity, World, WorldInstance,
    WorldInstanceId, FLAG_REPLICATED,
};
use serde::{Deserialize, Serialize};

use crate::driver::{ClientConnState, StandardClientDriver, StandardServerDriver};

/// Configuration options for [`run_standard_net_verify`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StandardVerifyOptions {
    pub clients: u16,
    pub ticks: u32,
    pub rtt_ms: u32,
    pub jitter_ms: u32,
    pub loss_rate: f32,
    pub reorder_rate: f32,
    pub verify_possession_handoffs: bool,
    pub seed: u64,
}

impl Default for StandardVerifyOptions {
    fn default() -> Self {
        Self {
            clients: 16,
            ticks: 1_800, // 30s @ 60 Hz
            rtt_ms: 120,
            jitter_ms: 25,
            loss_rate: 0.08,
            reorder_rate: 0.02,
            verify_possession_handoffs: false,
            seed: 0x5341_4732_3032_3600,
        }
    }
}

/// Structured verification report returned by [`run_standard_net_verify`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StandardVerifyReport {
    pub passed: bool,
    pub clients: u16,
    pub ticks: u32,
    pub total_peer_ticks: u64,
    pub elapsed_ms: f64,
    pub desyncs: usize,
    pub possession_swaps_issued: u64,
    pub possession_swaps_acked: u64,
    pub dropped_possession_swaps: u64,
    pub stale_inputs_discarded: u64,
    pub avg_down_kbps: f32,
    pub peak_down_kbps: f32,
    pub schema_mismatch_gate_verified: bool,
    pub packets_dropped_sim: u64,
    pub packets_reordered_sim: u64,
    pub state_hash_u64: u64,
    pub diagnostics: Vec<String>,
}

/// Executes a full deterministic `SimNetBus` simulation (`1` `StandardServerDriver` + `N` `StandardClientDriver`s)
/// across `opts.ticks` (`0` OS sockets, `0` `sleep`), stepping isolated client worlds in parallel via `JobPool`!
pub fn run_standard_net_verify(
    base_world: &World,
    opts: &StandardVerifyOptions,
) -> StandardVerifyReport {
    let wall_start = Instant::now();
    let pool = JobPool::global();
    let num_clients = opts.clients.clamp(1, 250) as usize;
    let total_ticks = opts.ticks.max(1);
    let schema_hash = SchemaRegistry::with_core_schemas().registry_hash();
    let config_hash = 0x5347_434F_4E46_4947_u64;

    let bus = SimNetBus::new(SimNetConfig {
        seed: opts.seed,
        rtt_ms: opts.rtt_ms,
        jitter_ms: opts.jitter_ms,
        loss_rate: opts.loss_rate,
        reorder_rate: opts.reorder_rate,
    });

    let mut srv_world = WorldInstance {
        id: WorldInstanceId::PieServer,
        world: base_world.fork_for_pie(),
    };

    // Spawn dormant sleeping props (`NetDormancy` = 0 bits/tick!) + multi-crew vehicles when testing possession swaps
    let mut server_driver =
        StandardServerDriver::new(schema_hash, config_hash, opts.seed, (num_clients + 4) as u16)
            .with_downstream_kbps_cap(46.0);

    for p in 0..32 {
        let prop = srv_world.world.spawn_in_partition(0, FLAG_REPLICATED);
        let _ = srv_world.world.set_local_transform(
            prop,
            LocalTransform::from_position(Vec3::new((p % 8) as f32 * 6.0 - 20.0, 0.5, -30.0)),
        );
        server_driver.set_entity_dormant(&mut srv_world.world, prop, true);
    }

    let mut vehicle_seats: Vec<(sag_world::EntityId, sag_world::EntityId)> = Vec::new();
    if opts.verify_possession_handoffs {
        for v_idx in 0..(num_clients.div_ceil(2).max(1)) {
            let veh = srv_world.world.spawn_in_partition(1, FLAG_REPLICATED);
            let vx = (v_idx as f32) * 8.0 - 16.0;
            let _ = srv_world
                .world
                .set_local_transform(veh, LocalTransform::from_position(Vec3::new(vx, 1.0, 8.0)));
            let _ = srv_world.world.set_velocity(veh, Velocity::default());
            let _ = srv_world.world.set_pawn(veh, Pawn::default());

            let turret = srv_world.world.spawn_in_partition(1, FLAG_REPLICATED);
            let _ = srv_world
                .world
                .set_local_transform(turret, LocalTransform::from_position(Vec3::ZERO));
            let _ = srv_world.world.set_pawn(turret, Pawn::default());
            let sock = SocketHash::from_name("turret_top");
            let _ = srv_world.world.set_parent_with_socket(turret, veh, sock);
            let _ = server_driver.net_ids.allocate_server_id(veh, 3);
            let _ = server_driver.net_ids.allocate_server_id(turret, 4);
            server_driver.register_vehicle(veh, &[(turret, sock, Vec3::new(0.0, 1.5, 0.0))]);
            vehicle_seats.push((veh, turret));
        }
    }

    let mut srv_transport = bus.create_endpoint(PeerId::SERVER);

    // Spawn `num_clients` valid clients + 1 rogue mismatched-schema client to prove `SchemaMismatch` gate!
    let mut clients: Vec<(WorldInstance, StandardClientDriver, SimNetEndpoint)> = (0..num_clients)
        .map(|i| {
            let inst = WorldInstance {
                id: WorldInstanceId::PieClient((i.min(254)) as u8),
                world: base_world.fork_for_pie(),
            };
            let drv = StandardClientDriver::new(schema_hash, config_hash, format!("Bot_{i}"));
            let ep = bus.create_endpoint(PeerId((i + 1) as u32));
            (inst, drv, ep)
        })
        .collect();

    let mut rogue_inst = WorldInstance {
        id: WorldInstanceId::PieClient(255),
        world: World::new(),
    };
    let mut rogue_drv =
        StandardClientDriver::new(schema_hash ^ 0xDEAD, config_hash, "RogueModded");
    let mut rogue_ep = bus.create_endpoint(PeerId(9_999));

    // Record each client's original infantry pawn so we can cleanly swap Infantry -> Vehicle/Turret -> Infantry!
    let mut original_pawns = vec![None; num_clients];

    let dt = 1.0 / 60.0;
    // Leave final 36 ticks (~600ms > 3x 120ms RTT + RTO) quiet of new swaps so all in-flight reliable Channel 1 swaps settle & ack!
    let swap_cutoff_tick = total_ticks.saturating_sub(36);

    for t in 1..=total_ticks {
        bus.advance_virtual_time_us(16_667);

        // 1. Server Stage 1 -> Sim -> Stage 7
        server_driver.ingest_stage1_with_physics(&mut srv_world.world, None, &mut srv_transport);
        srv_world.world.advance_tick();

        if opts.verify_possession_handoffs && t >= 24 && t <= swap_cutoff_tick && t.is_multiple_of(60) {
            for c_idx in 0..num_clients {
                let auth_peer = PeerId((c_idx + 1) as u32);
                if let Some(ctrl_id) = server_driver.possession.controller_of(auth_peer) {
                    if let Some(pc) = srv_world.world.get_player_controller(ctrl_id).copied() {
                        if original_pawns[c_idx].is_none() && !pc.possessed_pawn.is_invalid() {
                            original_pawns[c_idx] = Some(pc.possessed_pawn);
                        }
                        let (veh, turret) = vehicle_seats[c_idx / 2];
                        let target_seat = if c_idx.is_multiple_of(2) { veh } else { turret };
                        let parent_spec = if !c_idx.is_multiple_of(2) {
                            Some((veh, SocketHash::from_name("turret_top"), Vec3::new(0.0, 1.5, 0.0)))
                        } else {
                            None
                        };
                        if pc.possessed_pawn == target_seat {
                            if let Some(inf_pawn) = original_pawns[c_idx] {
                                let _ = server_driver.force_possess_pawn(
                                    auth_peer,
                                    inf_pawn,
                                    None,
                                    &mut srv_world.world,
                                );
                            }
                        } else {
                            let _ = server_driver.force_possess_pawn(
                                auth_peer,
                                target_seat,
                                parent_spec,
                                &mut srv_world.world,
                            );
                        }
                    }
                }
            }
        }

        srv_world.world.step_kcc_pawns(dt, 22.0);
        srv_world.world.sync_hierarchy_with_pool(pool);
        server_driver.replicate_stage7(&srv_world, pool, &mut srv_transport);

        // Step rogue schema-mismatch probe until its 2-RTT `SchemaMismatch` rejection settles (even under packet loss/RTO!)
        if !matches!(rogue_drv.state, ClientConnState::Rejected(_)) {
            rogue_drv.ingest_stage1(&mut rogue_inst, &mut rogue_ep);
            rogue_drv.replicate_stage7(&rogue_inst, pool, &mut rogue_ep);
        }

        // 2. Parallel Client Stage 1 -> Local Prediction -> Stage 7 across `JobPool` (`30,600` peer-ticks in < 1.5s!)
        let clients_ptr = clients.as_mut_ptr() as usize;
        let seed = opts.seed;
        pool.execute_tasks(num_clients, |_worker, idx| {
            // SAFETY: Each `idx` in `0..num_clients` exclusively accesses `clients[idx]`.
            let (c_inst, c_drv, c_ep) = unsafe {
                &mut *(clients_ptr as *mut (WorldInstance, StandardClientDriver, SimNetEndpoint))
                    .add(idx)
            };
            c_drv.ingest_stage1(c_inst, c_ep);
            let c_tick = c_inst.world.advance_tick() as u32;

            let mut rng = DeterministicRng::from_seed(seed, c_tick as u64, (idx + 1) as u64);
            let angle = ((c_tick as f32) * 0.04) + (idx as f32) * 0.7;
            let mx = sag_kernel::math::cos_f32(angle);
            let mz = sag_kernel::math::sin_f32(angle);
            let mut actions = 0u32;
            if rng.range_u32(45) == 0 {
                actions |= ACTION_DASH;
            }
            if rng.range_u32(30) == 0 {
                actions |= ACTION_FIRE;
            }
            let inp = InputFrame::from_move_and_aim(
                c_tick,
                c_drv.prediction.possession_seq(),
                actions,
                [mx, 0.0, mz],
                (angle.to_degrees()).rem_euclid(360.0),
                0.0,
            );
            c_drv
                .prediction
                .predict_local_tick(c_tick, inp, &mut c_inst.world, None, dt, 22.0);
            c_drv.smoothing.decay_frame(dt);
            c_drv.queue_local_input(inp);
            c_drv.replicate_stage7(c_inst, pool, c_ep);
        });
    }

    let elapsed_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let tel = server_driver.telemetry();
    let issued_swaps = server_driver.possession.issued_swaps();
    let acked_swaps = server_driver.possession.acked_swaps();
    let dropped_swaps = server_driver.possession.unacked_swaps();
    let schema_gate_ok = matches!(
        rogue_drv.state,
        ClientConnState::Rejected(DisconnectReason::SchemaMismatch { .. })
    );

    let mut diagnostics = Vec::new();
    let mut desyncs = 0usize;

    if !schema_gate_ok && total_ticks >= 20 {
        diagnostics.push("Rogue client was not rejected with DisconnectReason::SchemaMismatch".into());
    }

    // Verify all valid clients connected and converged without missing spawns or broken state!
    let min_ticks_for_full_join = ((opts.rtt_ms * 3) / 16).max(12);
    if total_ticks > min_ticks_for_full_join {
        for (i, (_inst, drv, _ep)) in clients.iter().enumerate() {
            if !matches!(drv.state, ClientConnState::Connected { .. }) {
                desyncs += 1;
                diagnostics.push(format!("Client {i} failed to complete 2-RTT handshake"));
                continue;
            }
            if drv.latest_replicated.is_empty() {
                desyncs += 1;
                diagnostics.push(format!("Client {i} received 0 replicated entities"));
            }
        }
    }

    if opts.verify_possession_handoffs && total_ticks >= 90 {
        if issued_swaps == 0 {
            diagnostics.push("Expected possession handoffs to be issued, got 0".into());
        }
        if dropped_swaps > 0 || acked_swaps != issued_swaps {
            diagnostics.push(format!(
                "Possession handoff mismatch: dropped={dropped_swaps} (issued={issued_swaps}, acked={acked_swaps})"
            ));
        }
    }

    if tel.peak_downstream_kbps > 48.0 {
        diagnostics.push(format!(
            "Peak downstream {:.2} KB/s exceeded 48.0 KB/s ceiling",
            tel.peak_downstream_kbps
        ));
    }

    let srv_hash = srv_world.world.state_hash_with_pool(pool);
    let hash_u64 = u64::from_le_bytes(srv_hash[..8].try_into().unwrap_or([0; 8]));
    let (sim_dropped, sim_reordered) = bus.dropped_and_reordered_counts();
    let total_peer_ticks = ((num_clients + 1) as u64) * (total_ticks as u64);

    StandardVerifyReport {
        passed: desyncs == 0 && diagnostics.is_empty(),
        clients: num_clients as u16,
        ticks: total_ticks,
        total_peer_ticks,
        elapsed_ms,
        desyncs,
        possession_swaps_issued: issued_swaps,
        possession_swaps_acked: acked_swaps,
        dropped_possession_swaps: dropped_swaps,
        stale_inputs_discarded: server_driver.possession.stale_inputs_discarded(),
        avg_down_kbps: tel.downstream_kbps_per_client,
        peak_down_kbps: tel.peak_downstream_kbps,
        schema_mismatch_gate_verified: schema_gate_ok || total_ticks < 20,
        packets_dropped_sim: sim_dropped,
        packets_reordered_sim: sim_reordered,
        state_hash_u64: hash_u64,
        diagnostics,
    }
}
