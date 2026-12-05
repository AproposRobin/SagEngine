//! `sag-net` — Deterministic Networking, Possession Replication, Scoped `PredictionIsland`,
//! Sub-Tick `HitboxHistoryRing`, and Pluggable QUIC / UDP / Loopback / `SimNetBus` Transports (`TDD-006`).

pub mod codec;
pub mod handshake;
pub mod lag_comp;
pub mod packet;
pub mod possession;
pub mod prediction;
pub mod topology;
pub mod transport;

pub use codec::{
    pack_quantized_component_delta, unpack_quantized_component_delta, BaselineTickFrame,
    CellRelativeTransform, DeltaSnapshotPacket, NetEntityId, NetIdMap, PendingRefFixup,
    QuantizedBaselineRing, QuantizedEntityRecord, RefFieldKind, BASELINE_RING_TICKS,
};
pub use handshake::{
    compute_stateless_hmac_cookie, verify_stateless_hmac_cookie, ClockDriftPacer, DisconnectReason,
    HandshakeMessage, ServerHandshakeGate,
};
pub use lag_comp::{
    ray_intersect_obb, HistoricalHitbox, HitRejectReason, HitValidationResult, HitboxHistoryRing,
    HITBOX_RETENTION_MS, HITBOX_RING_SLOTS, MAX_REWIND_CLAMP_MS,
};
pub use packet::{
    seq_gt, InputBundle, NetError, PacketHeader, PeerId, ReliableChannelEndpoint, SequenceTracker,
    CH_BULK_COMPRESSED, CH_RELIABLE_ORDERED, CH_RELIABLE_UNORDERED, CH_UNRELIABLE, FLAG_COMPRESSED,
    FLAG_FRAGMENT, FLAG_HANDSHAKE, FLAG_HEARTBEAT, FLAG_MESH_INTERNAL, FLAG_RELIABLE_ENVELOPE,
    MAX_DATAGRAM_PAYLOAD_BYTES, MAX_FRAGMENT_DATA_BYTES, MAX_INFLIGHT_FRAGMENTS_PER_PEER,
    MAX_WIRE_MTU_BYTES, PACKET_HEADER_BYTES, PACKET_MAGIC_V2,
};
pub use possession::{PossessionEvent, ServerPossessionCoordinator, VehicleSeatDef};
pub use prediction::{
    cubic_hermite_vec3, InterpolationBuffer, PredictedChildSocket, PredictionIsland,
    ReconcileReport, RemoteInterpSample, VisualErrorOffset, VisualSmoothingTable,
    MAX_EXTRAPOLATION_SEC, VISUAL_TELEPORT_SNAP_M,
};
pub use topology::{
    MeshZoneInspectorSnapshot, MeshZoneRecord, NetTopologyDriver, ReliableControlMessage,
    TopologyTelemetry,
};
pub use transport::{
    LoopbackNetHub, LoopbackNetTransport, NetTransport, QuicDevCertificate, QuicNetTransport,
    SimNetBus, SimNetConfig, SimNetEndpoint, TransportEvent, TransportStats, UdpNetTransport,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};
    use sag_kernel::FixedClock;
    use sag_sdk::{BitReader, BitWriter, InputFrame, ACTION_DASH, ACTION_FIRE};
    use sag_world::{
        DashState, Health, LocalTransform, Pawn, PhysicsBody, PhysicsWorld, PlayerController,
        SocketHash, Velocity, World,
    };
    use std::time::{Duration, Instant};

    #[test]
    fn test_packet_header_16b_mtu_and_32_packet_sliding_ack_mask() {
        assert_eq!(std::mem::size_of::<PacketHeader>(), 16);
        let hdr = PacketHeader::new(CH_UNRELIABLE, 0, 10, 42, 0b101);
        assert!(hdr.acknowledges(42));
        assert!(hdr.acknowledges(41));
        assert!(!hdr.acknowledges(40));
        assert!(hdr.acknowledges(39));

        // Payload > 1,184 B (> 1,200 B MTU) must be rejected cleanly
        let oversized = vec![0u8; MAX_DATAGRAM_PAYLOAD_BYTES + 1];
        assert!(matches!(
            hdr.encode_wire(&oversized),
            Err(NetError::MtuExceeded(_))
        ));

        let exact_cap = vec![0x7Au8; MAX_DATAGRAM_PAYLOAD_BYTES];
        let encoded = hdr.encode_wire(&exact_cap).expect("1184B payload fits 1200B MTU");
        assert_eq!(encoded.len(), MAX_WIRE_MTU_BYTES);
        let (decoded, body) = PacketHeader::decode_wire(&encoded).unwrap();
        assert_eq!(decoded, hdr);
        assert_eq!(body.len(), MAX_DATAGRAM_PAYLOAD_BYTES);

        // Sliding 32-packet ack tracker + baseline tick resolution
        let mut sender = SequenceTracker::new();
        let mut receiver = SequenceTracker::new();
        let p1 = sender.next_outgoing_header(CH_UNRELIABLE, 0, 1_000, Some(101));
        let _p2_dropped = sender.next_outgoing_header(CH_UNRELIABLE, 0, 2_000, Some(102));
        let p3 = sender.next_outgoing_header(CH_UNRELIABLE, 0, 3_000, Some(103));

        let (fresh1, _) = receiver.on_incoming_header(&p1, 21_000);
        let (fresh3, _) = receiver.on_incoming_header(&p3, 23_000);
        assert!(fresh1 && fresh3);

        let reply = receiver.next_outgoing_header(CH_UNRELIABLE, 0, 25_000, None);
        assert_eq!(reply.ack_seq, 3);
        assert_eq!(reply.ack_bits & 0b11, 0b10); // seq 2 missing (bit 0 = 0), seq 1 received (bit 1 = 1)

        let (_, acked) = sender.on_incoming_header(&reply, 43_000);
        assert!(acked.contains(&1));
        assert!(!acked.contains(&2));
        assert!(acked.contains(&3));
        assert_eq!(sender.acked_baseline_tick(), 103);
        assert!(sender.srtt_ms() > 35.0 && sender.srtt_ms() < 45.0);
    }

    #[test]
    fn test_2rtt_hmac_cookie_schema_mismatch_gate_and_ppm_drift_pacer() {
        let mut gate = ServerHandshakeGate::new(0xCAFE_BABE, 0x1111_2222, 0x3333_4444, 777, 60, 16);
        let challenge = gate.issue_challenge(0xABCD, 9999, 100);
        let HandshakeMessage::ServerCookieChallenge {
            client_nonce,
            timestamp_bucket,
            cookie_hmac,
        } = challenge
        else {
            panic!("expected challenge");
        };

        // Forged cookie must be rejected
        let mut bad_cookie = cookie_hmac;
        bad_cookie[0] ^= 0xFF;
        let forged_req = HandshakeMessage::ClientConnectRequest {
            client_nonce,
            timestamp_bucket,
            cookie_hmac: bad_cookie,
            schema_registry_hash: 0x1111_2222,
            config_bake_hash: 0x3333_4444,
            player_name: "Attacker".into(),
        };
        assert_eq!(
            gate.validate_connect_request(0xABCD, 100, 50, &forged_req),
            Err(DisconnectReason::InvalidCookie)
        );

        // Mismatched schema_registry_hash or config_bake_hash must return SchemaMismatch!
        let mismatch_req = HandshakeMessage::ClientConnectRequest {
            client_nonce,
            timestamp_bucket,
            cookie_hmac,
            schema_registry_hash: 0xDEAD_BEEF,
            config_bake_hash: 0x3333_4444,
            player_name: "OutdatedClient".into(),
        };
        assert!(matches!(
            gate.validate_connect_request(0xABCD, 100, 50, &mismatch_req),
            Err(DisconnectReason::SchemaMismatch { .. })
        ));

        // Valid cookie + matching hashes succeeds and assigns PeerId(1)
        let valid_req = HandshakeMessage::ClientConnectRequest {
            client_nonce,
            timestamp_bucket,
            cookie_hmac,
            schema_registry_hash: 0x1111_2222,
            config_bake_hash: 0x3333_4444,
            player_name: "PlayerOne".into(),
        };
        let (peer, _accept) = gate
            .validate_connect_request(0xABCD, 101, 50, &valid_req)
            .expect("valid handshake");
        assert_eq!(peer, PeerId(1));

        // Verify smooth ±2% (`±20,000 ppm`) FixedClock drift pacing
        let mut pacer = ClockDriftPacer::new(2.0);
        let mut clock = FixedClock::new();
        for _ in 0..20 {
            let ppm = pacer.observe_input_lead(-4); // Client falling behind -> speed up (+ppm <= +20,000)
            clock.set_ppm_adjust(ppm);
        }
        assert!(clock.ppm_adjust > 0 && clock.ppm_adjust <= 20_000);
        assert!(clock.effective_step_ns() < clock.step_ns);
    }

    #[test]
    fn test_cell_relative_transform_0976mm_precision_and_35bit_fast_delta() {
        // Test sub-millimeter (`<= 0.976 mm`) precision at 4,000 km (`cell = [15625, 0, -8000]`)!
        let base = CellRelativeTransform {
            cell: [15_625, 0, -8_000],
            local_pos: Vec3::new(12.345, 4.500, -88.125),
            rotation: Quat::IDENTITY,
            linear_vel: Vec3::ZERO,
            teleport_count: 1,
        };
        let mut full_writer = BitWriter::new();
        base.pack_delta(&mut full_writer, None);
        let full_bytes = full_writer.into_bytes();
        let mut full_reader = BitReader::new(&full_bytes);
        let unpacked_base = CellRelativeTransform::unpack_delta(&mut full_reader, None).unwrap();
        assert_eq!(unpacked_base.cell, base.cell);
        assert!((unpacked_base.local_pos.x - base.local_pos.x).abs() <= 0.001);
        assert!((unpacked_base.local_pos.y - base.local_pos.y).abs() <= 0.001);
        assert!((unpacked_base.local_pos.z - base.local_pos.z).abs() <= 0.001);

        // Move by +0.420 m (< 1.024 m) with unchanged rot/vel/teleport -> 35 position bits + 3 unchanged flags = 38 bits total!
        let stepped = CellRelativeTransform {
            local_pos: base.local_pos + Vec3::new(0.420, 0.0, -0.115),
            ..base
        };
        let mut delta_writer = BitWriter::new();
        stepped.pack_delta(&mut delta_writer, Some(&unpacked_base));
        assert_eq!(
            delta_writer.bit_len(),
            35 + 3,
            "35-bit fast position delta + 3 1-bit unchanged flags expected"
        );
        let delta_bytes = delta_writer.into_bytes();
        let mut delta_reader = BitReader::new(&delta_bytes);
        let unpacked_stepped =
            CellRelativeTransform::unpack_delta(&mut delta_reader, Some(&unpacked_base)).unwrap();
        assert!((unpacked_stepped.local_pos.x - stepped.local_pos.x).abs() <= 0.0015);
        assert!((unpacked_stepped.local_pos.z - stepped.local_pos.z).abs() <= 0.0015);
    }

    #[test]
    fn test_scoped_prediction_island_6_tick_replay_under_150us_on_200k_entity_world() {
        let mut world = World::new();
        // Populate 200,000 kinematic entities in the world (`TDD-006` §5 Quantitative Exit Gate #3!)
        let specs = vec![(LocalTransform::default(), Velocity::default()); 200_000];
        let batch = world.spawn_batch_kinematic(&specs);
        assert_eq!(batch.len(), 200_000);
        assert_eq!(world.entity_count(), 200_000);

        // Spawn local player's possessed Pawn + attached child TurretPawn
        let pawn = world.spawn();
        world
            .set_local_transform(pawn, LocalTransform::from_position(Vec3::new(0.0, 0.90, 0.0)))
            .unwrap();
        world.set_velocity(pawn, Velocity::default()).unwrap();
        world.set_dash_state(pawn, DashState::default()).unwrap();
        world.set_pawn(pawn, Pawn::default()).unwrap();

        let turret = world.spawn();
        world
            .set_local_transform(turret, LocalTransform::from_position(Vec3::ZERO))
            .unwrap();
        let turret_sock = SocketHash::from_name("turret_top");

        let mut island = PredictionIsland::new();
        island.bind_root_pawn(
            Some(pawn),
            1,
            &[(turret, turret_sock, Vec3::new(0.0, 1.4, 0.0))],
        );
        let mut smoothing = VisualSmoothingTable::new();

        // Predict ticks 101..=106 locally
        for t in 101..=106 {
            let inp = InputFrame::from_move_and_aim(
                t,
                1,
                if t == 103 { ACTION_DASH } else { 0 },
                [0.0, 0.0, 1.0],
                0.0,
                0.0,
            );
            island.predict_local_tick(t, inp, &mut world, None, 1.0 / 60.0, 22.0);
        }

        // Authoritative server knockback misprediction at tick 100 -> forces 6-tick replay (101..=106)
        let auth_100 = QuantizedEntityRecord::from_ecs(
            NetEntityId::new(1, 1, 0),
            &LocalTransform::from_position(Vec3::new(1.25, 0.90, -0.40)),
            Some(&Velocity::default()),
            Some(&Health::new(100.0)),
            Some(&DashState::default()),
            0,
            100,
        );

        // Warm cache once, then measure median/mean over 32 6-tick misprediction replays on the 200,000-entity world!
        let _ = island.reconcile_and_replay(
            100,
            106,
            &auth_100,
            &mut world,
            None,
            &mut smoothing,
            1.0 / 60.0,
            22.0,
        );

        let iterations = 32u32;
        let t0 = Instant::now();
        for i in 0..iterations {
            let mut shifted = auth_100.clone();
            shifted.transform.local_pos.x += (i as f32) * 0.05;
            let rep = island.reconcile_and_replay(
                100,
                106,
                &shifted,
                &mut world,
                None,
                &mut smoothing,
                1.0 / 60.0,
                22.0,
            );
            assert!(rep.mispredicted);
            assert_eq!(rep.replayed_ticks, 6);
        }
        let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iterations as f64);
        println!(
            "[PredictionIsland 200k World] 6-tick scoped replay avg = {:.4} ms",
            avg_ms
        );
        let ceiling_ms = if cfg!(debug_assertions) { 1.50 } else { 0.15 };
        assert!(
            avg_ms < ceiling_ms,
            "PredictionIsland 6-tick replay on 200k world took {:.4} ms (budget < {:.2} ms)",
            avg_ms,
            ceiling_ms
        );

        // Verify exponential VisualSmoothingTable decay `(-dt / 0.030).exp()`
        assert!(!smoothing.is_empty());
        for _ in 0..30 {
            smoothing.decay_frame(1.0 / 60.0);
        }
        assert!(smoothing.is_empty());
    }

    #[test]
    fn test_hermite_interpolation_teleport_snap_and_hitbox_lag_comp_rules() {
        let nid = NetEntityId::new(7, 1, 0);
        let mut interp = InterpolationBuffer::new();
        interp.interp_delay_sec = 0.05;
        interp.push_sample(
            nid,
            RemoteInterpSample {
                tick: 10,
                time_sec: 1.0,
                position: Vec3::new(0.0, 0.0, 0.0),
                velocity: Vec3::new(10.0, 0.0, 0.0),
                rotation: Quat::IDENTITY,
                teleport_count: 0,
            },
        );
        interp.push_sample(
            nid,
            RemoteInterpSample {
                tick: 16,
                time_sec: 1.1,
                position: Vec3::new(100.0, 0.0, 0.0),
                velocity: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                teleport_count: 1, // Teleported! Must snap to 100.0 instead of interpolating to ~50.0!
            },
        );
        let (sampled_pos, _) = interp.sample_entity(nid, 1.10).unwrap();
        assert_eq!(sampled_pos, Vec3::new(100.0, 0.0, 0.0));

        // HitboxHistoryRing: 250ms retention, <= 200ms rewind clamp, static BVH sightline check, & Dash/Teleport Break!
        let shooter = NetEntityId::new(1, 1, 0);
        let target = NetEntityId::new(2, 1, 0);
        let mut ring = HitboxHistoryRing::new(60.0);
        for tick in 10..=25 {
            let x = (tick - 10) as f32 * 0.5; // Target moves along +X
            ring.record_tick(
                tick,
                [HistoricalHitbox::capsule(
                    target,
                    tick,
                    Vec3::new(x, 1.0, -10.0),
                    0.45,
                    0.5,
                    Quat::IDENTITY,
                    0,
                    false,
                )],
            );
        }

        // At server tick 25, shooter saw tick 19.5 (`x = 4.75`, ~91.6ms rewind <= 200ms) -> Confirmed!
        let confirm = ring.validate_subtick_raycast(
            shooter,
            Vec3::new(4.75, 1.0, 0.0),
            Vec3::NEG_Z,
            50.0,
            25,
            19,
            0.5,
            None,
        );
        assert!(matches!(confirm, HitValidationResult::Confirmed { target: t, .. } if t == target));

        // Requesting 300ms rewind (tick 7 from server tick 25) clamps strictly to <= 200.0 ms!
        let clamped = ring.validate_subtick_raycast(
            shooter,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::NEG_Z,
            50.0,
            25,
            7,
            0.0,
            None,
        );
        if let HitValidationResult::Rejected { rewound_ms, .. } = clamped {
            assert!((rewound_ms - 200.0).abs() < 1e-3);
        }

        // Static BVH wall between shooter (z=0) and target (z=-10) at z=-5 rejects hit as WorldOccluded!
        let mut w = World::new();
        let wall = w.spawn();
        w.set_local_transform(wall, LocalTransform::from_position(Vec3::new(4.75, 1.0, -5.0)))
            .unwrap();
        w.set_physics_body(wall, PhysicsBody::static_box(Vec3::new(2.0, 2.0, 0.5)))
            .unwrap();
        let mut phys = PhysicsWorld::new();
        phys.rebuild_from_world(&w);

        let occluded = ring.validate_subtick_raycast(
            shooter,
            Vec3::new(4.75, 1.0, 0.0),
            Vec3::NEG_Z,
            50.0,
            25,
            19,
            0.5,
            Some(&phys),
        );
        assert_eq!(
            occluded,
            HitValidationResult::Rejected {
                reason: HitRejectReason::WorldOccluded,
                rewound_ms: 91.666_664,
            }
        );

        // Dash/Teleport Break: target dashes at tick 22 -> shot aimed at tick 19 is rejected!
        ring.record_tick(
            26,
            [HistoricalHitbox::capsule(
                target,
                26,
                Vec3::new(12.0, 1.0, -10.0),
                0.45,
                0.5,
                Quat::IDENTITY,
                1, // teleported / dashed!
                true,
            )],
        );
        let dash_break = ring.validate_subtick_raycast(
            shooter,
            Vec3::new(4.75, 1.0, 0.0),
            Vec3::NEG_Z,
            50.0,
            26,
            19,
            0.5,
            None,
        );
        assert!(matches!(
            dash_break,
            HitValidationResult::Rejected {
                reason: HitRejectReason::DashOrTeleportBreak,
                ..
            }
        ));
    }

    #[test]
    fn test_sim_net_bus_loss_reorder_retransmission_and_multi_crew_possession() {
        let bus = SimNetBus::new(SimNetConfig {
            seed: 42,
            rtt_ms: 120,
            jitter_ms: 25,
            loss_rate: 0.15,
            reorder_rate: 0.08,
        });
        let mut srv = bus.create_endpoint(PeerId::SERVER);
        let mut cli = bus.create_endpoint(PeerId(1));

        // Send a 6 KiB bulk message on Channel 3 (lz4_flex + fragments) and 10 ordered ops on Channel 1 under 15% packet loss!
        let large_blob: Vec<u8> = (0..6_000).map(|i| (i % 251) as u8).collect();
        srv.send_packet(PeerId(1), CH_BULK_COMPRESSED, 0, &large_blob)
            .unwrap();
        for seq in 1..=10u32 {
            srv.send_packet(PeerId(1), CH_RELIABLE_ORDERED, 0, &seq.to_le_bytes())
                .unwrap();
        }

        let mut received_ch1 = Vec::new();
        let mut received_bulk = None;
        let mut srv_ev = Vec::new();
        let mut cli_ev = Vec::new();

        for _ in 0..120 {
            bus.advance_virtual_time_us(16_667);
            srv.poll_events(&mut srv_ev);
            cli.poll_events(&mut cli_ev);
            srv_ev.clear();
            for ev in cli_ev.drain(..) {
                if let TransportEvent::Packet {
                    channel, payload, ..
                } = ev
                {
                    if channel == CH_RELIABLE_ORDERED && payload.len() == 4 {
                        received_ch1.push(u32::from_le_bytes(payload.try_into().unwrap()));
                    } else if channel == CH_BULK_COMPRESSED {
                        received_bulk = Some(payload);
                    }
                }
            }
        }

        // Strict ordered delivery & 0 lost messages despite 15% wire loss + 8% reorder!
        assert_eq!(received_ch1, (1..=10).collect::<Vec<u32>>());
        assert_eq!(received_bulk.as_deref(), Some(large_blob.as_slice()));

        // Test Multi-Crew Vehicle Possession + Stale InputFrame discard
        let mut w = World::new();
        let c1 = w.spawn();
        let c2 = w.spawn();
        w.set_player_controller(c1, PlayerController::default()).unwrap();
        w.set_player_controller(c2, PlayerController::default()).unwrap();
        let vehicle = w.spawn();
        let turret = w.spawn();
        w.set_pawn(vehicle, Pawn::default()).unwrap();
        w.set_pawn(turret, Pawn::default()).unwrap();

        let mut coord = ServerPossessionCoordinator::new();
        let mut net_ids = NetIdMap::new();
        coord.register_peer_controller(PeerId(1), c1);
        coord.register_peer_controller(PeerId(2), c2);
        coord.register_multi_crew_vehicle(
            vehicle,
            &[(turret, SocketHash::from_name("turret_top"), Vec3::new(0.0, 1.5, 0.0))],
        );

        // Both Peer 2 and Peer 1 contest vehicle entry on the same tick -> Peer 1 wins driver root, Peer 2 gets child turret!
        let events = coord.resolve_contested_vehicle_entries(
            &[(PeerId(2), vehicle), (PeerId(1), vehicle)],
            &mut w,
            &mut net_ids,
        );
        assert_eq!(events.len(), 2);
        assert_eq!(w.get_player_controller(c1).unwrap().possessed_pawn, vehicle);
        assert_eq!(w.get_player_controller(c2).unwrap().possessed_pawn, turret);

        // Stale pre-swap InputFrame (`possession_seq = 0`,ACTION_FIRE) must be discarded!
        let stale_fire = InputFrame {
            tick: 10,
            possession_seq: 0,
            action_bits: ACTION_FIRE,
            ..InputFrame::default()
        };
        assert!(!coord.validate_input_frame(PeerId(1), &stale_fire, &w));
        assert_eq!(coord.stale_inputs_discarded(), 1);
    }

    #[test]
    fn test_udp_chacha20_poly1305_and_quic_rfc9221_transports_roundtrip() {
        let bind_any: std::net::SocketAddr = "127.0.0.1:0".parse().unwrap();

        // Fast 30ms probe to check whether OS AppContainer/sandbox allows loopback UDP delivery
        let loopback_allowed = (|| -> bool {
            let Ok(rx) = std::net::UdpSocket::bind(bind_any) else {
                return false;
            };
            let Ok(tx) = std::net::UdpSocket::bind(bind_any) else {
                return false;
            };
            let _ = rx.set_nonblocking(true);
            let Ok(dst) = rx.local_addr() else {
                return false;
            };
            if tx.send_to(b"probe", dst).is_err() {
                return false;
            }
            let mut buf = [0u8; 16];
            for _ in 0..15 {
                if rx.recv_from(&mut buf).is_ok() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            false
        })();

        if !loopback_allowed {
            // Loopback UDP is blocked by OS sandbox; skip OS socket assertions cleanly in < 30ms.
            return;
        }

        // 1. ChaCha20-Poly1305 UDP loopback roundtrip (including non-1 PeerId `PeerId(10_002)`!)
        let key = [0x42u8; 32];
        let mut srv_udp = UdpNetTransport::bind(PeerId::SERVER, bind_any, &key).expect("bind srv_udp");
        let mut cli_udp = UdpNetTransport::bind(PeerId(10_002), bind_any, &key).expect("bind cli_udp");
        let srv_addr = srv_udp.local_addr().unwrap();
        cli_udp.register_peer_addr(PeerId::SERVER, srv_addr);

        cli_udp
            .send_packet(PeerId::SERVER, CH_UNRELIABLE, 0, b"hello_encrypted_udp")
            .unwrap();
        let mut evs = Vec::new();
        for _ in 0..40 {
            srv_udp.poll_events(&mut evs);
            if evs.iter().any(|e| matches!(e, TransportEvent::Packet { .. })) {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let udp_payload = evs
            .iter()
            .find_map(|e| match e {
                TransportEvent::Packet { payload, .. } => Some(payload.as_slice()),
                _ => None,
            })
            .expect("expected ChaCha20-Poly1305 UDP packet to arrive and decrypt!");
        assert_eq!(udp_payload, b"hello_encrypted_udp");

        // 2. Quinn + Rustls QUIC RFC 9221 Datagram (Ch 0) + Ordered (Ch 1) + Unordered (Ch 2) + Bulk LZ4 (Ch 3)
        let cert = QuicDevCertificate::generate_self_signed("localhost").unwrap();
        let fp = cert.cert_blake3_fingerprint;
        let mut srv_quic = QuicNetTransport::bind_server(bind_any, cert).expect("bind srv_quic");
        let srv_qaddr = srv_quic.bound_addr();

        // Wrong pinned cert fingerprint MUST fail TLS handshake!
        let mut wrong_fp = fp;
        wrong_fp[0] ^= 0xFF;
        assert!(
            QuicNetTransport::connect_client(PeerId(9), srv_qaddr, Some(wrong_fp)).is_err(),
            "Mismatched pinned certificate fingerprint must reject QUIC connection"
        );

        let mut cli_quic =
            QuicNetTransport::connect_client(PeerId(1), srv_qaddr, Some(fp)).expect("connect cli_quic");

        let mut srv_ev = Vec::new();
        let mut cli_ev = Vec::new();
        for _ in 0..60 {
            srv_quic.poll_events(&mut srv_ev);
            cli_quic.poll_events(&mut cli_ev);
            if srv_ev
                .iter()
                .any(|e| matches!(e, TransportEvent::PeerConnected(_)))
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let assigned_srv_peer = srv_ev
            .iter()
            .find_map(|e| match e {
                TransportEvent::PeerConnected(pid) => Some(*pid),
                _ => None,
            })
            .expect("QUIC server must observe PeerConnected");

        cli_quic
            .send_packet(PeerId::SERVER, CH_UNRELIABLE, 0, b"quic_rfc9221_dgram")
            .unwrap();
        srv_quic
            .send_packet(assigned_srv_peer, CH_RELIABLE_ORDERED, 0, b"ch1_ordered_op")
            .unwrap();
        srv_quic
            .send_packet(assigned_srv_peer, CH_RELIABLE_UNORDERED, 0, b"ch2_cue_event")
            .unwrap();
        srv_quic
            .send_packet(assigned_srv_peer, CH_BULK_COMPRESSED, 0, &[0xAB; 2048])
            .unwrap();

        srv_ev.clear();
        cli_ev.clear();
        let mut got_ch0 = false;
        let mut got_ch1 = false;
        let mut got_ch2 = false;
        let mut got_ch3 = false;
        for _ in 0..80 {
            srv_quic.poll_events(&mut srv_ev);
            cli_quic.poll_events(&mut cli_ev);
            got_ch0 |= srv_ev.iter().any(|e| {
                matches!(e, TransportEvent::Packet { channel: 0, payload, .. } if payload.as_slice() == b"quic_rfc9221_dgram")
            });
            got_ch1 |= cli_ev.iter().any(|e| {
                matches!(e, TransportEvent::Packet { channel: 1, payload, .. } if payload.as_slice() == b"ch1_ordered_op")
            });
            got_ch2 |= cli_ev.iter().any(|e| {
                matches!(e, TransportEvent::Packet { channel: 2, payload, .. } if payload.as_slice() == b"ch2_cue_event")
            });
            got_ch3 |= cli_ev.iter().any(|e| {
                matches!(e, TransportEvent::Packet { channel: 3, payload, .. } if payload.len() == 2048 && payload[0] == 0xAB)
            });
            if got_ch0 && got_ch1 && got_ch2 && got_ch3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(got_ch0, "QUIC Channel 0 RFC 9221 datagram did not arrive");
        assert!(got_ch1, "QUIC Channel 1 reliable ordered stream did not arrive");
        assert!(got_ch2, "QUIC Channel 2 reliable unordered stream did not arrive");
        assert!(got_ch3, "QUIC Channel 3 lz4_flex bulk stream did not arrive");
    }

    #[test]
    fn test_reliable_burst_over_32_packets_and_early_rto_delayed_ack() {
        // 1. Verify early RTO retransmit does NOT forget original packet_seq when original ack arrives!
        let mut rel = ReliableChannelEndpoint::new();
        rel.enqueue_reliable(CH_RELIABLE_ORDERED, 0, b"critical_possess");
        let mut next_seq = 10u32;
        let b1 = rel.collect_transmit_batch(1_000, 30_000, 8, |ch, fl| {
            let s = next_seq;
            next_seq += 1;
            PacketHeader::new(ch, fl, s, 0, 0)
        });
        assert_eq!(b1.len(), 1);
        assert_eq!(b1[0].0.packet_seq, 10);

        // RTO fires at 40_000us before seq 10 ack arrives -> retransmits as seq 11
        let b2 = rel.collect_transmit_batch(40_000, 30_000, 8, |ch, fl| {
            let s = next_seq;
            next_seq += 1;
            PacketHeader::new(ch, fl, s, 0, 0)
        });
        assert_eq!(b2.len(), 1);
        assert_eq!(b2[0].0.packet_seq, 11);

        // Delayed ack for original seq 10 arrives while seq 11 was dropped -> outbox MUST clear!
        rel.on_packets_acked(&[10]);
        assert_eq!(rel.pending_count(), 0);

        // 2. Verify >32 reliable messages burst in a single tick all get acknowledged cleanly!
        let bus = SimNetBus::new(SimNetConfig {
            seed: 7,
            rtt_ms: 40,
            jitter_ms: 5,
            loss_rate: 0.05,
            reorder_rate: 0.02,
        });
        let mut srv = bus.create_endpoint(PeerId::SERVER);
        let mut cli = bus.create_endpoint(PeerId(1));
        for i in 0..48u32 {
            srv.send_packet(PeerId(1), CH_RELIABLE_ORDERED, 0, &i.to_le_bytes())
                .unwrap();
        }
        let mut delivered = Vec::new();
        let mut ev_s = Vec::new();
        let mut ev_c = Vec::new();
        for _ in 0..60 {
            bus.advance_virtual_time_us(16_667);
            srv.poll_events(&mut ev_s);
            cli.poll_events(&mut ev_c);
            ev_s.clear();
            for ev in ev_c.drain(..) {
                if let TransportEvent::Packet {
                    channel: CH_RELIABLE_ORDERED,
                    payload,
                    ..
                } = ev
                {
                    delivered.push(u32::from_le_bytes(payload.try_into().unwrap()));
                }
            }
        }
        assert_eq!(delivered, (0..48).collect::<Vec<u32>>());
    }
}
