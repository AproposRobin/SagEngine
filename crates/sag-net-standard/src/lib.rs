//! `sag-net-standard` — Plugin A: `2–250p` Direct Authoritative Multiplayer (`NetDormancy` +
//! 4-Ring AOI Priority Accumulator + `EmbeddedWalPersistence`) & Opt-In `2–8p` Deterministic
//! Lockstep (`TDD-006`).

pub mod aoi;
pub mod driver;
pub mod lockstep;
pub mod verify;

pub use aoi::{
    ActiveRepCandidate, AoiRing, ClientAoiAccumulator, NetDormancy, PortalRoomVolume,
    PortalVisibilityGraph, TwoLevelSpatialAoiIndex, DEFAULT_CLIENT_DOWNSTREAM_KBPS_CAP,
};
pub use driver::{ClientConnState, StandardClientDriver, StandardServerDriver};
pub use lockstep::{DeterministicLockstepDriver, LockstepPacket, MAX_LOCKSTEP_PEERS};
pub use verify::{run_standard_net_verify, StandardVerifyOptions, StandardVerifyReport};

#[cfg(test)]
mod tests {
    use super::*;
    use sag_kernel::JobPool;
    use sag_net::{NetTopologyDriver, PeerId, SimNetBus, SimNetConfig};
    use sag_sdk::InputFrame;
    use sag_world::{EmbeddedWalPersistence, World, WorldInstance, WorldInstanceId, WorldPersistenceBackend};

    #[test]
    fn test_standard_16_client_lossy_possession_verify_and_seed_determinism() {
        let base = World::new();
        let opts = StandardVerifyOptions {
            clients: 16,
            ticks: 180,
            rtt_ms: 120,
            jitter_ms: 25,
            loss_rate: 0.08,
            reorder_rate: 0.02,
            verify_possession_handoffs: true,
            seed: 2026,
        };
        let rep1 = run_standard_net_verify(&base, &opts);
        let rep2 = run_standard_net_verify(&base, &opts);

        assert!(rep1.passed, "diagnostics: {:?}", rep1.diagnostics);
        assert_eq!(rep1.desyncs, 0);
        assert!(rep1.possession_swaps_issued > 0);
        assert_eq!(
            rep1.possession_swaps_acked, rep1.possession_swaps_issued,
            "every issued possession swap must be acknowledged 1-to-1 without double-counting!"
        );
        assert_eq!(rep1.dropped_possession_swaps, 0);
        assert!(rep1.peak_down_kbps <= 48.0);
        assert!(rep1.schema_mismatch_gate_verified);
        assert_eq!(
            rep1.state_hash_u64, rep2.state_hash_u64,
            "SimNetBus must be 100% bit-deterministic for identical --seed!"
        );
    }

    #[test]
    fn test_embedded_wal_persistence_and_deterministic_lockstep_rollback() {
        let tmp_dir = std::env::temp_dir().join(format!("sag_net_std_wal_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let wal = std::sync::Arc::new(EmbeddedWalPersistence::open(&tmp_dir).unwrap());
        let mut srv = StandardServerDriver::new(1, 1, 77, 8).with_persistence(wal.clone());
        let bus = SimNetBus::new(SimNetConfig::default());
        let mut ep = bus.create_endpoint(PeerId::SERVER);
        let mut inst = WorldInstance {
            id: WorldInstanceId::PieServer,
            world: World::new(),
        };
        let ent = inst.world.spawn_in_partition(1, sag_world::FLAG_REPLICATED);
        inst.world
            .set_local_transform(ent, sag_world::LocalTransform::default())
            .unwrap();
        let pool = JobPool::global();
        for _ in 0..60 {
            inst.world.advance_tick();
            srv.replicate_stage7(&inst, pool, &mut ep);
        }
        let persisted = wal.load_cell_state("default", [0, 0, 0]).unwrap();
        assert!(persisted.is_some());
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 2-Peer Deterministic Lockstep CoW Rollback under 60ms RTT
        let ls_bus = SimNetBus::new(SimNetConfig {
            seed: 99,
            rtt_ms: 60,
            jitter_ms: 10,
            loss_rate: 0.0,
            reorder_rate: 0.0,
        });
        let mut ep0 = ls_bus.create_endpoint(PeerId(1));
        let mut ep1 = ls_bus.create_endpoint(PeerId(2));

        let mut base_ls = World::new();
        let cfg = sag_world::PieLaunchConfig {
            player_count: 2,
            ..Default::default()
        };
        sag_world::spawn_and_possess_pie_players(
            &mut base_ls,
            &sag_world::GameModeRules::default(),
            &cfg,
        )
        .unwrap();
        base_ls.commit_snapshot();

        let mut w0 = WorldInstance {
            id: WorldInstanceId::PieClient(0),
            world: base_ls.fork_for_pie(),
        };
        let mut w1 = WorldInstance {
            id: WorldInstanceId::PieClient(1),
            world: base_ls.fork_for_pie(),
        };
        w0.world.commit_snapshot();
        w1.world.commit_snapshot();

        let mut ls0 = DeterministicLockstepDriver::new(0, 2, vec![PeerId(2)]);
        let mut ls1 = DeterministicLockstepDriver::new(1, 2, vec![PeerId(1)]);

        for t in 1..=90u32 {
            ls_bus.advance_virtual_time_us(16_667);
            ls0.ingest_stage1(&mut w0, &mut ep0);
            ls1.ingest_stage1(&mut w1, &mut ep1);

            if t <= 60 {
                ls0.queue_local_input(InputFrame::from_move_and_aim(
                    t,
                    1,
                    0,
                    [1.0, 0.0, 0.0],
                    0.0,
                    0.0,
                ));
                ls1.queue_local_input(InputFrame::from_move_and_aim(
                    t,
                    1,
                    0,
                    [0.0, 0.0, -1.0],
                    90.0,
                    0.0,
                ));
            }
            ls0.step_lockstep_world(&mut w0.world, 1.0 / 60.0);
            ls1.step_lockstep_world(&mut w1.world, 1.0 / 60.0);
            ls0.replicate_stage7(&w0, pool, &mut ep0);
            ls1.replicate_stage7(&w1, pool, &mut ep1);
        }

        assert!(ls0.rollbacks_executed > 0 && ls1.rollbacks_executed > 0);
        assert_eq!(ls0.desync_count, 0);
        assert_eq!(ls1.desync_count, 0);
        assert_eq!(w0.world.state_hash(), w1.world.state_hash());
    }
}
