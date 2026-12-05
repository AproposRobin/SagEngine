//! Deterministic `SimNetBus` Cluster Stress Verifier for `sag-net-mesh` (`TDD-006` §5, §6):
//! `sag net verify --topology mesh --nodes 4 --clients 64 --duration 30s --rtt-ms 60 --loss 0.03 --verify-cell-handoffs --verify-hot-split`

use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use parking_lot::RwLock;
use sag_kernel::{DeterministicRng, JobPool};
use sag_net::{
    NetEntityId, NetTopologyDriver, PeerId, QuantizedEntityRecord, SimNetBus, SimNetConfig,
    SimNetEndpoint,
};
use sag_sdk::{InputFrame, ACTION_DASH, ACTION_FIRE};
use sag_world::{LocalTransform, SchemaRegistry, World, WorldInstance, WorldInstanceId};
use serde::{Deserialize, Serialize};

use crate::gateway::{worker_peer_id, MeshClientDriver, MeshGatewayRouter, MeshWorkerDriver};
use crate::partition::{resolve_hysteresis_cell_256m, MeshPartitionOrchestrator};

/// Configuration options for [`run_mesh_net_verify`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshVerifyOptions {
    pub nodes: u16,
    pub clients: u16,
    pub ticks: u32,
    pub rtt_ms: u32,
    pub jitter_ms: u32,
    pub loss_rate: f32,
    pub reorder_rate: f32,
    pub verify_cell_handoffs: bool,
    pub verify_hot_split: bool,
    pub seed: u64,
}

impl Default for MeshVerifyOptions {
    fn default() -> Self {
        Self {
            nodes: 4,
            clients: 64,
            ticks: 1_800, // 30s @ 60 Hz
            rtt_ms: 60,
            jitter_ms: 10,
            loss_rate: 0.03,
            reorder_rate: 0.01,
            verify_cell_handoffs: true,
            verify_hot_split: true,
            seed: 0x4D45_5348_3230_3236,
        }
    }
}

/// Structured verification report returned by [`run_mesh_net_verify`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshVerifyReport {
    pub passed: bool,
    pub nodes: u16,
    pub clients: u16,
    pub ticks: u32,
    pub total_peer_ticks: u64,
    pub elapsed_ms: f64,
    pub desyncs: usize,
    pub fenced_handoffs_completed: u64,
    pub max_handoff_ticks: u32,
    pub hysteresis_oscillations: u64,
    pub hot_splits_triggered: u64,
    pub active_64m_subcells: usize,
    pub ghost_halo_proxies: usize,
    pub stale_epoch_ops_rejected: u64,
    pub socket_reconnects: u64,
    pub net_id_churn_events: u64,
    pub avg_down_kbps: f32,
    pub peak_down_kbps: f32,
    pub state_hash_u64: u64,
    pub diagnostics: Vec<String>,
}

/// Executes a full multi-node `sag-net-mesh` cluster simulation (`1` `MeshGatewayRouter` + `M`
/// `MeshWorkerDriver`s + `N` `MeshClientDriver`s) over `SimNetBus` (`0` OS sockets, `0` `sleep`)!
pub fn run_mesh_net_verify(base_world: &World, opts: &MeshVerifyOptions) -> MeshVerifyReport {
    let wall_start = Instant::now();
    let pool = JobPool::global();
    let num_nodes = opts.nodes.clamp(2, 32);
    let num_clients = opts.clients.clamp(1, 512) as usize;
    let total_ticks = opts.ticks.max(1);
    let schema_hash = SchemaRegistry::with_core_schemas().registry_hash();
    let config_hash = 0x5347_4346_475F_5632_u64;

    // External WAN bus (`sag-gateway <-> N clients` with configured RTT, jitter, loss & reorder)
    let wan_bus = SimNetBus::new(SimNetConfig {
        seed: opts.seed,
        rtt_ms: opts.rtt_ms,
        jitter_ms: opts.jitter_ms,
        loss_rate: opts.loss_rate,
        reorder_rate: opts.reorder_rate,
    });

    // Intra-datacenter cluster bus (`sag-gateway <-> M workers` & `worker <-> worker` 256m Ghost Halo)
    let cluster_bus = SimNetBus::new(SimNetConfig {
        seed: opts.seed ^ 0xABCD_EF01,
        rtt_ms: 0,
        jitter_ms: 0,
        loss_rate: 0.0,
        reorder_rate: 0.0,
    });

    let mut orch_inner = MeshPartitionOrchestrator::new(num_nodes);
    orch_inner.hot_split_entity_threshold = (num_clients as u32 / 3).clamp(4, 24);
    let orchestrator = Arc::new(RwLock::new(orch_inner));

    let mut gateway = MeshGatewayRouter::new(
        num_nodes,
        schema_hash,
        config_hash,
        opts.seed,
        (num_clients + 8) as u16,
        Arc::clone(&orchestrator),
    );
    let mut gw_wan_ep = wan_bus.create_endpoint(PeerId::SERVER);
    let mut gw_cluster_ep = cluster_bus.create_endpoint(PeerId::SERVER);

    let mut workers: Vec<(WorldInstance, MeshWorkerDriver, SimNetEndpoint)> = (0..num_nodes)
        .map(|n| {
            let inst = WorldInstance {
                id: WorldInstanceId::MeshNode((n.min(255)) as u8),
                world: base_world.fork_for_pie(),
            };
            let drv = MeshWorkerDriver::new(n, num_nodes, Arc::clone(&orchestrator));
            let ep = cluster_bus.create_endpoint(worker_peer_id(n));
            (inst, drv, ep)
        })
        .collect();

    let mut clients: Vec<(WorldInstance, MeshClientDriver, SimNetEndpoint)> = (0..num_clients)
        .map(|i| {
            let inst = WorldInstance {
                id: WorldInstanceId::PieClient((i.min(254)) as u8),
                world: base_world.fork_for_pie(),
            };
            let drv = MeshClientDriver::new(schema_hash, config_hash, format!("MeshBot_{i}"));
            let ep = wan_bus.create_endpoint(PeerId((i + 1) as u32));
            (inst, drv, ep)
        })
        .collect();

    // Verify `8.0 m` hysteresis stability directly across 120 jitter steps inside `[+120.2 m, +127.9 m]`!
    let mut hysteresis_oscillations = 0u64;
    {
        // Cross forward Cell `0 -> 1` at `+128.4 m`, then jitter 120 times across `[+120.2 m, +129.5 m]`
        let mut cell = resolve_hysteresis_cell_256m([0, 0, 0], Vec3::new(128.4, 1.0, 0.0));
        if cell != [1, 0, 0] {
            hysteresis_oscillations += 1;
        }
        for step in 0..120u32 {
            let jitter_x = if step.is_multiple_of(2) { 120.25 } else { 129.25 };
            let next_c = resolve_hysteresis_cell_256m(cell, Vec3::new(jitter_x, 1.0, 0.0));
            if next_c != [1, 0, 0] {
                hysteresis_oscillations += 1;
            }
            cell = next_c;
        }
        // Retreat past `+120.0 m` (`119.5 m`) -> must cleanly transition back `1 -> 0`!
        let retreated = resolve_hysteresis_cell_256m(cell, Vec3::new(119.5, 1.0, 0.0));
        if retreated != [0, 0, 0] {
            hysteresis_oscillations += 1;
        }
    }

    let dt = 1.0 / 60.0;
    let mut injected_stale_split_brain_probe = false;

    for t in 1..=total_ticks {
        wan_bus.advance_virtual_time_us(16_667);

        // 1. Gateway routes client handshakes & inputs onto `cluster_bus`
        cluster_bus.advance_virtual_time_us(1_000);
        gateway.step_gateway_tick(pool, &mut gw_wan_ep, &mut gw_cluster_ep);
        cluster_bus.advance_virtual_time_us(1_000);

        // If `--verify-hot-split` is requested, simulate dense combat CPU surge on Node 0 around mid-run
        if opts.verify_hot_split && t == (total_ticks / 3).max(16) {
            if let Some((_, w_drv, _)) = workers.get_mut(0) {
                w_drv.set_simulated_extra_cpu_ms(7.5);
            }
        }

        // 2. Parallel Worker Stage 1 -> Authoritative KCC Physics -> Border Handoff Check -> Stage 7
        let workers_ptr = workers.as_mut_ptr() as usize;
        let verify_handoffs = opts.verify_cell_handoffs;
        pool.execute_tasks(workers.len(), |_w_thread, n_idx| {
            // SAFETY: Each `n_idx` in `0..workers.len()` exclusively owns `workers[n_idx]`.
            let (w_inst, w_drv, w_ep) = unsafe {
                &mut *(workers_ptr as *mut (WorldInstance, MeshWorkerDriver, SimNetEndpoint))
                    .add(n_idx)
            };
            w_drv.ingest_stage1(w_inst, w_ep);
            w_inst.world.advance_tick();
            w_inst.world.step_kcc_pawns(dt, 22.0);

            // Ensure deterministic border traversal when `--verify-cell-handoffs` is active even on short runs
            if verify_handoffs && t >= 12 {
                let dir_x = if (t / 240).is_multiple_of(2) { 16.0 } else { -16.0 };
                w_inst
                    .world
                    .for_each_local_transform_velocity_mut(|_ids, lts, _vels| {
                        for lt in lts {
                            lt.position.x += dir_x * dt;
                        }
                    });
            }

            w_inst.world.sync_hierarchy();
            w_drv.evaluate_and_emit_border_handoffs(&mut w_inst.world, w_ep);
            w_drv.replicate_stage7(w_inst, pool, w_ep);
        });

        // Deliver same-tick (`<= 1` tick!) `AuthorityHandoffBundle` & `CommitRouteSwitch` across `cluster_bus`!
        cluster_bus.advance_virtual_time_us(1_000);

        // Inject synthetic stale-epoch split-brain write once at least 1 handoff has bumped `lease_epoch >= 2`
        if !injected_stale_split_brain_probe && gateway.total_route_switches() > 0 {
            let stale_rec = QuantizedEntityRecord::from_ecs(
                NetEntityId::new(2, 1, 2),
                &LocalTransform::from_position(Vec3::new(-999.0, 1.0, 0.0)),
                None,
                None,
                None,
                0,
                t,
            );
            let accepted = gateway.inject_worker_entity_publish(0, 0, stale_rec);
            if !accepted {
                injected_stale_split_brain_probe = true;
            }
        }

        // 3. Parallel Client Stage 1 -> Scoped `PredictionIsland` -> Stage 7 across `JobPool`
        let clients_ptr = clients.as_mut_ptr() as usize;
        let seed = opts.seed;
        pool.execute_tasks(num_clients, |_worker, c_idx| {
            // SAFETY: Each `c_idx` in `0..num_clients` exclusively owns `clients[c_idx]`.
            let (c_inst, c_drv, c_ep) = unsafe {
                &mut *(clients_ptr as *mut (WorldInstance, MeshClientDriver, SimNetEndpoint))
                    .add(c_idx)
            };
            c_drv.ingest_stage1(c_inst, c_ep);
            let c_tick = c_inst.world.advance_tick() as u32;

            let mut rng = DeterministicRng::from_seed(seed, c_tick as u64, (c_idx + 1) as u64);
            // Drive east/west across `x = +128m` cell border while weaving in Z!
            let mx = if (c_tick / 240).is_multiple_of(2) { 1.0 } else { -1.0 };
            let mz = sag_kernel::math::sin_f32((c_tick as f32) * 0.05 + (c_idx as f32));
            let mut actions = 0u32;
            if rng.range_u32(50) == 0 {
                actions |= ACTION_DASH;
            }
            if rng.range_u32(40) == 0 {
                actions |= ACTION_FIRE;
            }
            let inp = InputFrame::from_move_and_aim(
                c_tick,
                c_drv.prediction.possession_seq(),
                actions,
                [mx, 0.0, mz],
                90.0,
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

    // Final cluster flush so any final-tick `AuthorityHandoffBundle` settles cleanly
    cluster_bus.advance_virtual_time_us(1_000);
    for (w_inst, w_drv, w_ep) in &mut workers {
        w_drv.ingest_stage1(w_inst, w_ep);
    }
    gateway.step_gateway_tick(pool, &mut gw_wan_ep, &mut gw_cluster_ep);

    let elapsed_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let snap = gateway.inspector_snapshot();
    let hot_splits_triggered = orchestrator.read().total_hot_splits_triggered();

    let total_reconnects: u64 = clients.iter().map(|(_, d, _)| d.socket_reconnect_count).sum();
    let total_id_churn: u64 = clients.iter().map(|(_, d, _)| d.net_id_churn_events).sum();

    // Check cluster-wide single-owner invariant: no `NetEntityId` may be authoritative on >1 worker simultaneously!
    let mut owner_seen = std::collections::BTreeSet::new();
    let mut duplicate_owners = 0usize;
    for (_, w_drv, _) in &workers {
        for nid in w_drv.net_ids_authoritative_snapshot() {
            if !owner_seen.insert(nid) {
                duplicate_owners += 1;
            }
        }
    }

    let mut desyncs = duplicate_owners;
    let mut diagnostics = Vec::new();

    if duplicate_owners > 0 {
        diagnostics.push(format!(
            "Split-brain detected: {duplicate_owners} entities simultaneously authoritative on multiple workers"
        ));
    }

    let min_join_ticks = ((opts.rtt_ms * 3) / 16).max(16);
    if total_ticks > min_join_ticks {
        for (i, (c_inst, drv, _)) in clients.iter().enumerate() {
            if drv.connected_peer.is_none() {
                desyncs += 1;
                diagnostics.push(format!("Mesh client {i} failed to connect to sag-gateway"));
                continue;
            }
            if num_clients >= 2 && total_ticks >= 45 {
                let mut observed_moving_remote = false;
                for &nid in drv.latest_replicated.keys() {
                    if Some(nid) == drv.possessed_net_id {
                        continue;
                    }
                    if let Some(le) = drv.net_ids.to_local(nid) {
                        if let Some(lt) = c_inst.world.get_local_transform(le) {
                            // Initial spawn X is `96.0 + col * 8.0` (exact multiple of 8.0) and Z is `row * 6.0 - 45.0`
                            let moved_from_grid = (lt.position.x - (lt.position.x / 8.0).round() * 8.0).abs() > 0.02
                                || (lt.position.z + 45.0 - ((lt.position.z + 45.0) / 6.0).round() * 6.0).abs() > 0.02;
                            if moved_from_grid {
                                observed_moving_remote = true;
                                break;
                            }
                        }
                    }
                }
                if !observed_moving_remote {
                    desyncs += 1;
                    diagnostics.push(format!(
                        "Mesh client {i} never applied interpolated movement to remote entities in World"
                    ));
                }
            }
        }
    }

    if total_reconnects > 0 {
        desyncs += total_reconnects as usize;
        diagnostics.push(format!(
            "Clients experienced {total_reconnects} socket reconnects (expected 0)"
        ));
    }
    if total_id_churn > 0 {
        desyncs += total_id_churn as usize;
        diagnostics.push(format!(
            "Clients experienced {total_id_churn} NetEntityId churn events across borders (expected 0)"
        ));
    }
    if hysteresis_oscillations > 0 {
        diagnostics.push(format!(
            "8.0m spatial hysteresis band permitted {hysteresis_oscillations} boundary oscillations"
        ));
    }
    if opts.verify_cell_handoffs && total_ticks >= 40 {
        if snap.total_fenced_handoffs == 0 {
            diagnostics.push("Expected >= 1 fenced AuthorityLeaseEpoch cell handoffs, got 0".into());
        }
        if snap.max_handoff_ticks > 1 {
            diagnostics.push(format!(
                "Authority handoff took {} ticks (exceeded <= 1 tick budget)",
                snap.max_handoff_ticks
            ));
        }
    }
    if opts.verify_hot_split && total_ticks >= 40 && hot_splits_triggered == 0 {
        diagnostics.push("Expected 64m hot-cell octant sub-splitting to trigger, got 0".into());
    }
    if gateway.peak_downstream_kbps() > 48.0 {
        diagnostics.push(format!(
            "Peak gateway downstream {:.2} KB/s exceeded 48.0 KB/s ceiling",
            gateway.peak_downstream_kbps()
        ));
    }

    // Deterministic cluster state hash combining all worker worlds
    let mut cluster_hasher = sag_world::World::new();
    let _ = &mut cluster_hasher;
    let mut combined_hash_u64 = 0x5347_4D45_5348_0001_u64;
    for (n_idx, (w_inst, _, _)) in workers.iter().enumerate() {
        let h = w_inst.world.state_hash_with_pool(pool);
        let lane = u64::from_le_bytes(h[..8].try_into().unwrap_or([0; 8]));
        combined_hash_u64 = combined_hash_u64
            .rotate_left(13)
            .wrapping_add(lane ^ (n_idx as u64));
    }

    let total_peer_ticks =
        ((num_clients + (num_nodes as usize) + 1) as u64) * (total_ticks as u64);

    MeshVerifyReport {
        passed: desyncs == 0 && diagnostics.is_empty(),
        nodes: num_nodes,
        clients: num_clients as u16,
        ticks: total_ticks,
        total_peer_ticks,
        elapsed_ms,
        desyncs,
        fenced_handoffs_completed: snap.total_fenced_handoffs,
        max_handoff_ticks: snap.max_handoff_ticks,
        hysteresis_oscillations,
        hot_splits_triggered,
        active_64m_subcells: snap.active_64m_hot_splits,
        ghost_halo_proxies: snap.ghost_halo_proxies,
        stale_epoch_ops_rejected: snap.rejected_stale_epoch_ops,
        socket_reconnects: total_reconnects,
        net_id_churn_events: total_id_churn,
        avg_down_kbps: gateway.avg_downstream_kbps(),
        peak_down_kbps: gateway.peak_downstream_kbps(),
        state_hash_u64: combined_hash_u64,
        diagnostics,
    }
}
