//! `sag-net-mesh` — Plugin B: `1,000+p` Seamless Dynamic Server Meshing (`sag-gateway` Edge
//! Router, Decoupled `MeshReplicationGraph`, `256m` `WorldCell` Clustering, `64m` Hot-Cell
//! Octant Sub-Splitting, `256m` Boundary Ghost Halo, and `<= 1` Tick `AuthorityLeaseEpoch`
//! Fenced Authority Handoffs, `TDD-006`).

pub mod gateway;
pub mod halo;
pub mod handoff;
pub mod partition;
pub mod verify;

pub use gateway::{
    worker_peer_id, MeshClientDriver, MeshGatewayRouter, MeshReplicationGraph, MeshWorkerDriver,
    MESH_WORKER_PEER_BASE,
};
pub use halo::{
    BoundaryGhostHaloBook, CrossBorderProjectileTicket, MeshHaloFrame, MeshHaloProxy,
};
pub use handoff::{
    AuthorityHandoffBundle, CommitRouteSwitch, MeshClusterMessage, WorkerEpochEntityPublish,
};
pub use partition::{
    cells_within_256m_halo, compute_subcell_64m, default_owner_for_cell,
    hot_split_owner_for_subcell, resolve_hysteresis_axis_256m, resolve_hysteresis_cell_256m,
    resolve_hysteresis_subcell_64m_axis, MeshPartitionOrchestrator, MeshZoneKey,
    ObjectContainerLease, CELL_HYSTERESIS_BAND_M, DEFAULT_HOT_SPLIT_CPU_THRESHOLD_MS,
    DEFAULT_HOT_SPLIT_ENTITY_THRESHOLD, HOT_SUBCELL_SIZE_M,
};
pub use verify::{run_mesh_net_verify, MeshVerifyOptions, MeshVerifyReport};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use sag_net::NetEntityId;
    use sag_world::{
        CellMutationKind, CellMutationRecord, EmbeddedWalPersistence, PersistError, World,
        WorldPersistenceBackend,
    };

    #[test]
    fn test_8m_spatial_hysteresis_hot_64m_split_and_nested_container_authority() {
        // 1. Exact `TDD-006` §7 Risk #1 check:
        //    Cell 0 -> Cell 1 triggers at `x >= +128.0 m`, and retreats ONLY at `x < +120.0 m`!
        let mut cell = [0, 0, 0];
        assert_eq!(
            resolve_hysteresis_cell_256m(cell, Vec3::new(127.95, 0.0, 0.0)),
            [0, 0, 0]
        );
        cell = resolve_hysteresis_cell_256m(cell, Vec3::new(128.05, 0.0, 0.0));
        assert_eq!(cell, [1, 0, 0]);

        // Oscillating anywhere in `[120.0, 128.0)` stays locked on Cell `[1, 0, 0]` (`0` ping-pong!)
        for &x in &[127.5, 124.0, 120.01, 126.8, 120.0] {
            cell = resolve_hysteresis_cell_256m(cell, Vec3::new(x, 0.0, 0.0));
            assert_eq!(cell, [1, 0, 0]);
        }
        // Retreating past `120.0 m` (`119.95 m`) cleanly returns to Cell `[0, 0, 0]`!
        cell = resolve_hysteresis_cell_256m(cell, Vec3::new(119.95, 0.0, 0.0));
        assert_eq!(cell, [0, 0, 0]);

        // 2. Dynamic `64m` hot-cell octant sub-splitting + Nested Object-Container authority!
        let mut orch = MeshPartitionOrchestrator::new(4);
        let split_changed = orch.report_cell_telemetry_and_rebalance([0, 0, 0], 64, 12, 8.5);
        assert!(split_changed);
        assert!(orch.is_cell_hot_split([0, 0, 0]));
        assert_eq!(orch.total_hot_splits_triggered(), 1);

        // Entities in distinct `64m` quadrants of `[0, 0, 0]` distribute across multiple mesh nodes!
        let mut assigned_nodes = std::collections::BTreeSet::new();
        for (i, pos) in [
            Vec3::new(-96.0, 1.0, -96.0),
            Vec3::new(96.0, 1.0, -96.0),
            Vec3::new(-96.0, 1.0, 96.0),
            Vec3::new(96.0, 1.0, 96.0),
        ]
        .into_iter()
        .enumerate()
        {
            let (node, ep, key, _) =
                orch.resolve_entity_authority(NetEntityId::new((i + 1) as u32, 1, 2), pos);
            assert!(ep >= 2);
            assert!(key.sub_octant_64m.is_some());
            assigned_nodes.insert(node);
        }
        assert!(assigned_nodes.len() >= 2);

        // Nested Object-Container (`Starship` on Node 3): interior player never changes node across world borders!
        let ship_id = NetEntityId::new(500, 1, 9);
        let crew_id = NetEntityId::new(501, 1, 2);
        let ship_ep = orch.register_object_container(ship_id, 3);
        orch.set_entity_container(crew_id, Some(ship_id));
        for x in [-300.0, 0.0, 128.0, 512.0] {
            let (node, ep, _, _) = orch.resolve_entity_authority(crew_id, Vec3::new(x, 10.0, 0.0));
            assert_eq!(node, 3);
            assert_eq!(ep, ship_ep);
        }
    }

    #[test]
    fn test_mesh_4_nodes_32_clients_fenced_handoffs_hot_split_and_wal_epoch_guard() {
        let base = World::new();
        let opts = MeshVerifyOptions {
            nodes: 4,
            clients: 32,
            ticks: 120,
            rtt_ms: 60,
            jitter_ms: 10,
            loss_rate: 0.03,
            reorder_rate: 0.01,
            verify_cell_handoffs: true,
            verify_hot_split: true,
            seed: 4096,
        };
        let rep1 = run_mesh_net_verify(&base, &opts);
        let rep2 = run_mesh_net_verify(&base, &opts);

        assert!(rep1.passed, "mesh diagnostics: {:?}", rep1.diagnostics);
        assert_eq!(rep1.desyncs, 0);
        assert!(rep1.fenced_handoffs_completed > 0);
        assert!(rep1.max_handoff_ticks <= 1);
        assert_eq!(rep1.hysteresis_oscillations, 0);
        assert!(rep1.hot_splits_triggered > 0);
        assert!(rep1.stale_epoch_ops_rejected > 0);
        assert_eq!(rep1.socket_reconnects, 0);
        assert_eq!(rep1.net_id_churn_events, 0);
        assert!(rep1.peak_down_kbps <= 48.0);
        assert_eq!(
            rep1.state_hash_u64, rep2.state_hash_u64,
            "Mesh SimNetBus verifier must be 100% deterministic for identical --seed!"
        );

        // Verify `EmbeddedWalPersistence` also fences stale `AuthorityLeaseEpoch` writes (`TDD-006` §7 Risk #2)!
        let tmp = std::env::temp_dir().join(format!("sag_mesh_wal_fence_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let wal = EmbeddedWalPersistence::open(&tmp).unwrap();
        let rec = [CellMutationRecord {
            level_id: "mesh".into(),
            cell: [0, 0, 0],
            kind: CellMutationKind::UpsertEntity {
                entity_raw: 1,
                local_pos: [0.0, 1.0, 0.0],
                payload_ron: "ep5".into(),
            },
        }];
        wal.append_cell_deltas(5, 100, &rec).unwrap();
        let stale_err = wal.append_cell_deltas(4, 101, &rec);
        assert!(matches!(stale_err, Err(PersistError::StaleEpoch { .. })));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_unclamped_handoff_latency_detection_and_hub_spoke_worker_registration() {
        use parking_lot::RwLock;
        use sag_kernel::JobPool;
        use sag_net::{NetTopologyDriver, PeerId, SimNetBus, SimNetConfig};
        use sag_sdk::InputFrame;
        use sag_world::{LocalTransform, WorldInstance, WorldInstanceId};
        use std::sync::Arc;

        // Connect 2 standalone workers using sequential transport PeerId(1) & PeerId(2)
        // (simulating real QUIC/UDP server-assigned PeerIds rather than `worker_peer_id(0..1)`)
        // over a deliberately delayed 60ms intra-cluster bus to prove:
        // (a) `WorkerRegister` + hub-and-spoke gateway relay works for non-10000 PeerIds, and
        // (b) `max_observed_handoff_ticks` genuinely reports `> 1` when cluster links are slow!
        let wan_bus = SimNetBus::new(SimNetConfig {
            seed: 11,
            rtt_ms: 10,
            jitter_ms: 0,
            loss_rate: 0.0,
            reorder_rate: 0.0,
        });
        let slow_cluster_bus = SimNetBus::new(SimNetConfig {
            seed: 22,
            rtt_ms: 80, // 40ms one-way = ~3 ticks delay!
            jitter_ms: 0,
            loss_rate: 0.0,
            reorder_rate: 0.0,
        });

        let orch_gw = Arc::new(RwLock::new(MeshPartitionOrchestrator::new(2)));
        let mut gateway = MeshGatewayRouter::new(2, 100, 200, 2026, 8, Arc::clone(&orch_gw));
        let mut gw_wan = wan_bus.create_endpoint(PeerId::SERVER);
        let mut gw_cluster = slow_cluster_bus.create_endpoint(PeerId::SERVER);

        // Separate orchestrators per worker (simulating separate OS processes!)
        let orch_w0 = Arc::new(RwLock::new(MeshPartitionOrchestrator::new(2)));
        let orch_w1 = Arc::new(RwLock::new(MeshPartitionOrchestrator::new(2)));
        let mut w0_inst = WorldInstance {
            id: WorldInstanceId::MeshNode(0),
            world: World::new(),
        };
        let mut w1_inst = WorldInstance {
            id: WorldInstanceId::MeshNode(1),
            world: World::new(),
        };
        let mut w0_drv = MeshWorkerDriver::new(0, 2, orch_w0);
        let mut w1_drv = MeshWorkerDriver::new(1, 2, orch_w1);
        let mut w0_ep = slow_cluster_bus.create_endpoint(PeerId(1));
        let mut w1_ep = slow_cluster_bus.create_endpoint(PeerId(2));

        let mut cli_inst = WorldInstance {
            id: WorldInstanceId::PieClient(0),
            world: World::new(),
        };
        let mut cli_drv = MeshClientDriver::new(100, 200, "HubSpokeBot");
        let mut cli_ep = wan_bus.create_endpoint(PeerId(1));
        let pool = JobPool::global();

        for t in 1..=90u32 {
            wan_bus.advance_virtual_time_us(16_667);
            slow_cluster_bus.advance_virtual_time_us(16_667);

            gateway.step_gateway_tick(pool, &mut gw_wan, &mut gw_cluster);

            for (w_inst, w_drv, w_ep) in [
                (&mut w0_inst, &mut w0_drv, &mut w0_ep),
                (&mut w1_inst, &mut w1_drv, &mut w1_ep),
            ] {
                w_drv.ingest_stage1(w_inst, w_ep);
                w_inst.world.advance_tick();
                w_inst.world.step_kcc_pawns(1.0 / 60.0, 22.0);
                // Drive spawned pawn across +128.0m cell border from Node 0 -> Node 1
                w_inst
                    .world
                    .for_each_local_transform_velocity_mut(|_, lts: &mut [LocalTransform], _| {
                        for lt in lts {
                            lt.position.x += 1.2;
                        }
                    });
                w_inst.world.sync_hierarchy();
                w_drv.post_sim_handoffs(w_inst, w_ep);
                w_drv.replicate_stage7(w_inst, pool, w_ep);
            }

            cli_drv.ingest_stage1(&mut cli_inst, &mut cli_ep);
            let ct = cli_inst.world.advance_tick() as u32;
            cli_drv.queue_local_input(InputFrame {
                tick: ct,
                possession_seq: cli_drv.prediction.possession_seq(),
                ..InputFrame::default()
            });
            cli_drv.replicate_stage7(&cli_inst, pool, &mut cli_ep);
            let _ = t;
        }

        assert_eq!(gateway.registered_worker_count(), 2);
        assert!(gateway.total_route_switches() >= 1);
        assert!(
            gateway.max_observed_handoff_ticks() >= 2,
            "With 80ms intra-cluster RTT, un-clamped max_observed_handoff_ticks must exceed 1 (got {})!",
            gateway.max_observed_handoff_ticks()
        );
    }
}
