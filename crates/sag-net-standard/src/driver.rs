//! Zero-Hop Direct `StandardServerDriver` & `StandardClientDriver` (`2–250p` Authoritative MP),
//! Parallel `JobPool` Stage 7 Delta Encoding, and `.sag_state/` `EmbeddedWalPersistence` (`TDD-006` §2–§4).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::{Quat, Vec3};
use parking_lot::Mutex;
use sag_kernel::JobPool;
use sag_net::{
    CellRelativeTransform, ClockDriftPacer, DeltaSnapshotPacket, DisconnectReason,
    HandshakeMessage, HistoricalHitbox, HitValidationResult, HitboxHistoryRing, InputBundle,
    InterpolationBuffer, NetEntityId, NetIdMap, NetTopologyDriver, NetTransport, PeerId,
    PossessionEvent, PredictionIsland, QuantizedBaselineRing, QuantizedEntityRecord,
    ReliableControlMessage, RemoteInterpSample, ServerHandshakeGate, ServerPossessionCoordinator,
    TopologyTelemetry, TransportEvent, VisualSmoothingTable, CH_BULK_COMPRESSED,
    CH_RELIABLE_ORDERED, CH_UNRELIABLE, FLAG_HANDSHAKE,
};
use sag_sdk::{InputFrame, PawnInputState, ACTION_FIRE, ACTION_INTERACT};
use sag_world::{
    ArchetypeNetIndex, AuthorityLeaseEpoch, CellMutationKind, CellMutationRecord, DashState,
    EntityId, Health, LocalTransform, Pawn, PhysicsWorld, PlayerController, SocketHash, Velocity,
    World, WorldInstance, WorldPersistenceBackend, WorldPos, FLAG16_DORMANT, FLAG_REPLICATED,
};
use smallvec::SmallVec;

use crate::aoi::{
    ClientAoiAccumulator, PortalVisibilityGraph, TwoLevelSpatialAoiIndex,
    DEFAULT_CLIENT_DOWNSTREAM_KBPS_CAP,
};

#[derive(Clone, Debug)]
struct ServerPeerSession {
    controller: EntityId,
    aoi: ClientAoiAccumulator,
    pacer: ClockDriftPacer,
    last_input_tick: u32,
    latest_ppm: i32,
    sent_initial_world: bool,
    window_bytes_out: u64,
    window_bytes_in: u64,
    peak_kbps_down: f32,
}

/// Authoritative `2–250p` Direct Server / `ListenServer` Driver (`TDD-006` Plugin A).
pub struct StandardServerDriver {
    pub gate: ServerHandshakeGate,
    pub net_ids: NetIdMap,
    pub baseline_ring: QuantizedBaselineRing,
    pub hitbox_ring: HitboxHistoryRing,
    pub possession: ServerPossessionCoordinator,
    pub spatial_aoi: TwoLevelSpatialAoiIndex,
    pub portals: PortalVisibilityGraph,
    peers: BTreeMap<PeerId, ServerPeerSession>,
    transport_to_auth_peer: BTreeMap<PeerId, PeerId>,
    auth_to_transport_peer: BTreeMap<PeerId, PeerId>,
    dormant_entities: BTreeSet<EntityId>,
    teleport_counters: BTreeMap<EntityId, u8>,
    vehicles: Vec<EntityId>,
    pending_control_broadcasts: Vec<(Option<PeerId>, ReliableControlMessage)>,
    persistence: Option<Arc<dyn WorldPersistenceBackend>>,
    wal_flush_stride_ticks: u32,
    epoch: AuthorityLeaseEpoch,
    confirmed_hits: u64,
    local_host_player_offset: u8,
    downstream_kbps_cap: f32,
    window_start_tick: u32,
    last_measured_down_kbps: f32,
    last_measured_up_kbps: f32,
    peak_measured_down_kbps: f32,
}

impl StandardServerDriver {
    pub fn new(
        schema_hash: u64,
        config_hash: u64,
        world_seed: u64,
        max_clients: u16,
    ) -> Self {
        Self {
            gate: ServerHandshakeGate::new(
                world_seed ^ 0x5347_5354,
                schema_hash,
                config_hash,
                world_seed,
                60,
                max_clients,
            ),
            net_ids: NetIdMap::new(),
            baseline_ring: QuantizedBaselineRing::new(),
            hitbox_ring: HitboxHistoryRing::new(60.0),
            possession: ServerPossessionCoordinator::new(),
            spatial_aoi: TwoLevelSpatialAoiIndex::new(),
            portals: PortalVisibilityGraph::new(),
            peers: BTreeMap::new(),
            transport_to_auth_peer: BTreeMap::new(),
            auth_to_transport_peer: BTreeMap::new(),
            dormant_entities: BTreeSet::new(),
            teleport_counters: BTreeMap::new(),
            vehicles: Vec::new(),
            pending_control_broadcasts: Vec::new(),
            persistence: None,
            wal_flush_stride_ticks: 60,
            epoch: 1,
            confirmed_hits: 0,
            local_host_player_offset: 0,
            downstream_kbps_cap: DEFAULT_CLIENT_DOWNSTREAM_KBPS_CAP,
            window_start_tick: 0,
            last_measured_down_kbps: 0.0,
            last_measured_up_kbps: 0.0,
            peak_measured_down_kbps: 0.0,
        }
    }

    pub fn with_persistence(mut self, backend: Arc<dyn WorldPersistenceBackend>) -> Self {
        self.persistence = Some(backend);
        self
    }

    pub fn with_downstream_kbps_cap(mut self, cap_kbps: f32) -> Self {
        self.downstream_kbps_cap = cap_kbps.clamp(4.0, 256.0);
        self
    }

    /// Reserves `player_index = 0` for the local `ListenServer` host so remote `PeerId(1..N)`
    /// bind to `player_index = 1..N` rather than hijacking the host's pawn!
    pub fn with_local_listen_host(mut self) -> Self {
        self.local_host_player_offset = 1;
        self
    }

    /// Pre-registers all existing `FLAG_REPLICATED` entities in `world` and returns their
    /// `(EntityId, NetEntityId)` pairs so CoW-forked PIE client worlds bind without duplicate spawns.
    pub fn seed_existing_replicated_entities(
        &mut self,
        world: &World,
    ) -> Vec<(EntityId, NetEntityId)> {
        let mut bindings = Vec::new();
        for arch in world.archetypes() {
            for chunk in arch.chunks() {
                for i in 0..(chunk.len as usize) {
                    let eid = chunk.entities[i];
                    if (world.flags_u16(eid) & (FLAG_REPLICATED as u16)) != 0 {
                        let nid = self.net_ids.allocate_server_id(eid, 0);
                        bindings.push((eid, nid));
                    }
                }
            }
        }
        bindings
    }

    #[inline]
    pub const fn local_host_player_offset(&self) -> u8 {
        self.local_host_player_offset
    }

    #[inline]
    pub fn connected_peer_count(&self) -> usize {
        self.peers.len()
    }

    #[inline]
    pub const fn confirmed_hits(&self) -> u64 {
        self.confirmed_hits
    }

    /// Marks an entity as `DormantAll` (`0` CPU / `0` bits per tick until woken!).
    pub fn set_entity_dormant(&mut self, world: &mut World, entity: EntityId, dormant: bool) {
        if dormant {
            let _ = world.set_flags_u16(entity, FLAG16_DORMANT);
            self.dormant_entities.insert(entity);
        } else {
            let _ = world.clear_flags_u16(entity, FLAG16_DORMANT);
            self.dormant_entities.remove(&entity);
        }
    }

    /// Bumps the 2-bit `teleport_count` on `entity` so clients snap Hermite buffers & break stale lag-comp hitboxes!
    pub fn notify_entity_teleported(&mut self, entity: EntityId) {
        let e = self.teleport_counters.entry(entity).or_insert(0);
        *e = (*e + 1) & 0x03;
    }

    /// Registers a multi-crew vehicle (`VehiclePawn` root + child socket `TurretPawn`s) for `1-RTT` possession.
    pub fn register_vehicle(
        &mut self,
        vehicle_root: EntityId,
        turrets: &[(EntityId, SocketHash, Vec3)],
    ) {
        if !self.vehicles.contains(&vehicle_root) {
            self.vehicles.push(vehicle_root);
        }
        self.possession
            .register_multi_crew_vehicle(vehicle_root, turrets);
    }

    /// Explicitly triggers a server-authoritative `Possess` swap and queues reliable Channel 1 notification.
    pub fn force_possess_pawn(
        &mut self,
        peer: PeerId,
        target_pawn: EntityId,
        parent_vehicle_socket: Option<(EntityId, SocketHash, Vec3)>,
        world: &mut World,
    ) -> Option<u32> {
        let ev = self.possession.execute_possess(
            peer,
            target_pawn,
            parent_vehicle_socket,
            world,
            &mut self.net_ids,
        )?;
        let seq = match &ev {
            PossessionEvent::Possess { possession_seq, .. } => *possession_seq,
            _ => 0,
        };
        self.pending_control_broadcasts
            .push((Some(peer), ReliableControlMessage::Possession(ev)));
        Some(seq)
    }

    /// Explicitly triggers a server-authoritative `Unpossess` swap on Channel 1.
    pub fn force_unpossess(&mut self, peer: PeerId, enter_spectator: bool, world: &mut World) -> Option<u32> {
        let ev =
            self.possession
                .execute_unpossess(peer, enter_spectator, world, &mut self.net_ids)?;
        let seq = match &ev {
            PossessionEvent::Unpossess { possession_seq, .. } => *possession_seq,
            _ => 0,
        };
        self.pending_control_broadcasts
            .push((Some(peer), ReliableControlMessage::Possession(ev)));
        Some(seq)
    }

    fn spawn_player_for_peer(&mut self, peer: PeerId, world: &mut World) -> (EntityId, EntityId) {
        // Check if pre-spawned PIE controller exists for `player_index` (accounting for ListenServer host offset!)
        let idx = (peer.0.saturating_sub(1) as u8).saturating_add(self.local_host_player_offset);
        for eid in world.entities_with_component(sag_world::COMP_ID_PLAYER_CONTROLLER) {
            if let Some(pc) = world.get_player_controller(eid).copied() {
                if pc.player_index == idx && !pc.possessed_pawn.is_invalid() {
                    let pawn_id = pc.possessed_pawn;
                    let ctrl_net = self.net_ids.allocate_server_id(eid, 1);
                    let pawn_net = self.net_ids.allocate_server_id(pawn_id, 2);
                    self.possession.register_peer_controller(peer, eid);
                    let pawn_lt = world
                        .get_local_transform(pawn_id)
                        .copied()
                        .unwrap_or_default();
                    let pawn_vel = world
                        .get_velocity(pawn_id)
                        .map_or(Vec3::ZERO, |v| v.linear);
                    let spawn_msg = ReliableControlMessage::SpawnEntity {
                        net_id: pawn_net,
                        archetype_index: ArchetypeNetIndex(0),
                        archetype_slug: "player_avatar".into(),
                        initial_transform: CellRelativeTransform::from_world_transform(
                            pawn_lt.position,
                            pawn_lt.rotation,
                            pawn_vel,
                            0,
                        ),
                        is_pawn: true,
                    };
                    let possess_msg =
                        ReliableControlMessage::Possession(PossessionEvent::Possess {
                            peer_id: peer,
                            controller_net_id: ctrl_net,
                            pawn_net_id: pawn_net,
                            possession_seq: pc.possession_seq.max(1),
                            parent_vehicle_socket: None,
                        });
                    self.pending_control_broadcasts.push((None, spawn_msg));
                    self.pending_control_broadcasts
                        .push((Some(peer), possess_msg));
                    return (eid, pawn_id);
                }
            }
        }

        let ctrl_id = world.spawn_in_partition(1, FLAG_REPLICATED);
        let _ = world.set_player_controller(
            ctrl_id,
            PlayerController {
                player_index: idx,
                team_id: idx % 2,
                is_local: 0,
                ..PlayerController::default()
            },
        );
        let angle = (idx as f32) * 0.55;
        let radius = 3.0 + ((idx / 8) as f32) * 2.5;
        let spawn_pos = Vec3::new(
            sag_kernel::math::cos_f32(angle) * radius,
            0.95,
            sag_kernel::math::sin_f32(angle) * radius,
        );
        let pawn_id = world.spawn_in_partition(1, FLAG_REPLICATED);
        let _ = world.set_local_transform(pawn_id, LocalTransform::from_position(spawn_pos));
        let _ = world.set_velocity(pawn_id, Velocity::default());
        let _ = world.set_health(pawn_id, Health::new(100.0));
        let _ = world.set_dash_state(pawn_id, DashState::default());
        let _ = world.set_pawn(pawn_id, Pawn::default());
        let _ = world.set_pawn_input(pawn_id, PawnInputState::default());
        let _ = world.possess(ctrl_id, pawn_id);

        let ctrl_net = self.net_ids.allocate_server_id(ctrl_id, 1);
        let pawn_net = self.net_ids.allocate_server_id(pawn_id, 2);
        self.possession.register_peer_controller(peer, ctrl_id);

        let spawn_msg = ReliableControlMessage::SpawnEntity {
            net_id: pawn_net,
            archetype_index: ArchetypeNetIndex(0),
            archetype_slug: "player_avatar".into(),
            initial_transform: CellRelativeTransform::from_world_transform(
                spawn_pos,
                Quat::IDENTITY,
                Vec3::ZERO,
                0,
            ),
            is_pawn: true,
        };
        let seq = world
            .get_player_controller(ctrl_id)
            .map_or(1, |c| c.possession_seq);
        let possess_msg = ReliableControlMessage::Possession(PossessionEvent::Possess {
            peer_id: peer,
            controller_net_id: ctrl_net,
            pawn_net_id: pawn_net,
            possession_seq: seq,
            parent_vehicle_socket: None,
        });
        self.pending_control_broadcasts.push((None, spawn_msg));
        self.pending_control_broadcasts
            .push((Some(peer), possess_msg));

        (ctrl_id, pawn_id)
    }

    /// Ingests Stage 1 with an optional `PhysicsWorld` reference for static BVH sightline lag-comp checks.
    pub fn ingest_stage1_with_physics(
        &mut self,
        world: &mut World,
        physics: Option<&PhysicsWorld>,
        transport: &mut dyn NetTransport,
    ) {
        let server_tick = world.tick() as u32;
        let bucket = (server_tick / 300) as u64;
        let mut events = Vec::new();
        transport.poll_events(&mut events);

        let mut latest_inputs: BTreeMap<u8, InputFrame> = BTreeMap::new();
        let mut interact_requests: Vec<(PeerId, EntityId)> = Vec::new();

        for ev in events {
            match ev {
                TransportEvent::PeerConnected(_) => {}
                TransportEvent::PeerDisconnected(t_peer, _reason) => {
                    if let Some(auth_peer) = self.transport_to_auth_peer.remove(&t_peer) {
                        self.auth_to_transport_peer.remove(&auth_peer);
                        self.peers.remove(&auth_peer);
                        self.gate.on_peer_disconnected();
                    }
                }
                TransportEvent::Packet {
                    from,
                    channel,
                    flags,
                    payload,
                    ..
                } => {
                    if (flags & FLAG_HANDSHAKE) != 0 {
                        let Ok(hs) = HandshakeMessage::decode_bytes(&payload) else {
                            continue;
                        };
                        match hs {
                            HandshakeMessage::ClientHello { client_nonce, .. } => {
                                let chal =
                                    self.gate
                                        .issue_challenge(from.0 as u64, client_nonce, bucket);
                                if let Ok(bytes) = chal.encode_bytes() {
                                    let _ = transport.send_packet(
                                        from,
                                        CH_RELIABLE_ORDERED,
                                        FLAG_HANDSHAKE,
                                        &bytes,
                                    );
                                }
                            }
                            req @ HandshakeMessage::ClientConnectRequest { .. } => {
                                match self.gate.validate_connect_request(
                                    from.0 as u64,
                                    bucket,
                                    server_tick,
                                    &req,
                                ) {
                                    Ok((assigned_peer, accept_msg)) => {
                                        if let Ok(bytes) = accept_msg.encode_bytes() {
                                            let _ = transport.send_packet(
                                                from,
                                                CH_RELIABLE_ORDERED,
                                                FLAG_HANDSHAKE,
                                                &bytes,
                                            );
                                        }
                                        let (ctrl_id, _pawn_id) =
                                            self.spawn_player_for_peer(assigned_peer, world);
                                        self.transport_to_auth_peer.insert(from, assigned_peer);
                                        self.auth_to_transport_peer.insert(assigned_peer, from);
                                        self.peers.insert(
                                            assigned_peer,
                                            ServerPeerSession {
                                                controller: ctrl_id,
                                                aoi: ClientAoiAccumulator::with_kbps_cap(
                                                    self.downstream_kbps_cap,
                                                    60.0,
                                                ),
                                                pacer: ClockDriftPacer::new(2.0),
                                                last_input_tick: 0,
                                                latest_ppm: 0,
                                                sent_initial_world: false,
                                                window_bytes_out: 0,
                                                window_bytes_in: 0,
                                                peak_kbps_down: 0.0,
                                            },
                                        );
                                    }
                                    Err(reject_reason) => {
                                        let rej = HandshakeMessage::RejectOrDisconnect {
                                            reason: reject_reason.clone(),
                                        };
                                        if let Ok(bytes) = rej.encode_bytes() {
                                            let _ = transport.send_packet(
                                                from,
                                                CH_RELIABLE_ORDERED,
                                                FLAG_HANDSHAKE,
                                                &bytes,
                                            );
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }

                    let Some(&auth_peer) = self.transport_to_auth_peer.get(&from) else {
                        continue;
                    };

                    if let Some(sess) = self.peers.get_mut(&auth_peer) {
                        sess.window_bytes_in += payload.len() as u64;
                    }

                    if channel == CH_RELIABLE_ORDERED {
                        if let Ok(ReliableControlMessage::Possession(
                            PossessionEvent::ClientPossessionAck { possession_seq, .. },
                        )) = ReliableControlMessage::decode_bytes(&payload)
                        {
                            self.possession.record_client_ack(auth_peer, possession_seq);
                        }
                        continue;
                    }

                    if channel == CH_UNRELIABLE {
                        let Ok(bundle) = InputBundle::decode_bytes(&payload) else {
                            continue;
                        };
                        for frame in bundle.frames {
                            if !self.possession.validate_input_frame(auth_peer, &frame, world) {
                                continue;
                            }
                            let Some(sess) = self.peers.get_mut(&auth_peer) else {
                                continue;
                            };
                            if frame.tick <= sess.last_input_tick && sess.last_input_tick != 0 {
                                continue;
                            }
                            sess.last_input_tick = frame.tick;
                            let lead = (frame.tick as i32) - (server_tick as i32);
                            sess.latest_ppm = sess.pacer.observe_input_lead(lead);

                            if let Some(pc) = world.get_player_controller(sess.controller) {
                                latest_inputs.insert(pc.player_index, frame);

                                // Contested vehicle interaction check
                                if (frame.action_bits & ACTION_INTERACT) != 0
                                    && !self.vehicles.is_empty()
                                {
                                    let p_pos = world
                                        .get_local_transform(pc.possessed_pawn)
                                        .map_or(Vec3::ZERO, |t| t.position);
                                    if let Some(&veh) = self.vehicles.iter().find(|&&vid| {
                                        world.get_local_transform(vid).is_some_and(|vt| {
                                            vt.position.distance_squared(p_pos) <= 25.0
                                        })
                                    }) {
                                        interact_requests.push((auth_peer, veh));
                                    }
                                }

                                // Authoritative sub-tick lag-compensated hitscan check (`<= 200 ms` rewind clamp!)
                                if (frame.action_bits & ACTION_FIRE) != 0 {
                                    if let Some(shooter_net) =
                                        self.net_ids.to_net(pc.possessed_pawn)
                                    {
                                        let eye = world
                                            .get_local_transform(pc.possessed_pawn)
                                            .map_or(Vec3::new(0.0, 1.4, 0.0), |t| {
                                                t.position + Vec3::new(0.0, 1.4, 0.0)
                                            });
                                        let yaw_rad = (frame.aim_yaw_u16 as f32 / 65535.0)
                                            * core::f32::consts::TAU;
                                        let pitch_rad = (frame.aim_pitch_i16 as f32 / 32767.0)
                                            .clamp(-1.0, 1.0)
                                            * core::f32::consts::FRAC_PI_2;
                                        let (sy, cy) = sag_kernel::math::sin_cos_f32(yaw_rad);
                                        let (sp, cp) = sag_kernel::math::sin_cos_f32(pitch_rad);
                                        let aim_dir = Vec3::new(sy * cp, sp, cy * cp);
                                        if let HitValidationResult::Confirmed { .. } =
                                            self.hitbox_ring.validate_subtick_raycast(
                                                shooter_net,
                                                eye,
                                                aim_dir,
                                                120.0,
                                                server_tick,
                                                frame.interp_server_tick,
                                                0.5,
                                                physics,
                                            )
                                        {
                                            self.confirmed_hits += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if !latest_inputs.is_empty() {
            let pairs: Vec<(u8, InputFrame)> = latest_inputs.into_iter().collect();
            world.route_controller_inputs(&pairs);
        }

        if !interact_requests.is_empty() {
            let swaps = self.possession.resolve_contested_vehicle_entries(
                &interact_requests,
                world,
                &mut self.net_ids,
            );
            for ev in swaps {
                let target_peer = match &ev {
                    PossessionEvent::Possess { peer_id, .. }
                    | PossessionEvent::Unpossess { peer_id, .. } => Some(*peer_id),
                    _ => None,
                };
                self.pending_control_broadcasts
                    .push((target_peer, ReliableControlMessage::Possession(ev)));
            }
        }
    }
}

impl NetTopologyDriver for StandardServerDriver {
    fn ingest_stage1(&mut self, world: &mut WorldInstance, transport: &mut dyn NetTransport) {
        world
            .world
            .with_world_and_physics(|w, phys| self.ingest_stage1_with_physics(w, Some(phys), transport));
    }

    fn replicate_stage7(
        &mut self,
        world_inst: &WorldInstance,
        pool: &JobPool,
        transport: &mut dyn NetTransport,
    ) {
        let world = &world_inst.world;
        let tick = world.tick() as u32;

        // 1. Collect all active non-dormant replicated entities into `QuantizedBaselineRing` & `HitboxHistoryRing`
        let mut active_records = Vec::new();
        let mut hitboxes = Vec::new();

        for arch in world.archetypes() {
            let Some(col_lt) = arch.column_layout(sag_world::COMP_BIT_LOCAL_TRANSFORM) else {
                continue;
            };
            let col_vel = arch.column_layout(sag_world::COMP_BIT_VELOCITY);
            let col_hp = arch.column_layout(sag_world::COMP_BIT_HEALTH);
            let col_dash = arch.column_layout(sag_world::COMP_BIT_DASH_STATE);
            let col_pawn = arch.column_layout(sag_world::COMP_BIT_PAWN);

            for chunk in arch.chunks() {
                let len = chunk.len as usize;
                if len == 0 {
                    continue;
                }
                let lts = chunk.column_slice::<LocalTransform>(col_lt);
                let vels = col_vel.map(|c| chunk.column_slice::<Velocity>(c));
                let hps = col_hp.map(|c| chunk.column_slice::<Health>(c));
                let dashes = col_dash.map(|c| chunk.column_slice::<DashState>(c));
                let pawns = col_pawn.map(|c| chunk.column_slice::<Pawn>(c));

                for i in 0..len {
                    let eid = chunk.entities[i];
                    let flags16 = world.flags_u16(eid);
                    if (flags16 & (FLAG_REPLICATED as u16)) == 0 {
                        continue;
                    }
                    if (flags16 & FLAG16_DORMANT) != 0 || self.dormant_entities.contains(&eid) {
                        continue;
                    }
                    let net_id = self.net_ids.allocate_server_id(eid, 0);
                    let tp = self.teleport_counters.get(&eid).copied().unwrap_or(0);
                    let dash_ref = dashes.map(|d| &d[i]);
                    let rec = QuantizedEntityRecord::from_ecs(
                        net_id,
                        &lts[i],
                        vels.map(|v| &v[i]),
                        hps.map(|h| &h[i]),
                        dash_ref,
                        tp,
                        tick,
                    );
                    if pawns.is_some() {
                        hitboxes.push(HistoricalHitbox::capsule(
                            net_id,
                            tick,
                            lts[i].position,
                            0.42,
                            0.50,
                            lts[i].rotation,
                            tp,
                            dash_ref.is_some_and(|d| d.active_timer > 0.05),
                        ));
                    }
                    active_records.push(rec);
                }
            }
        }

        self.baseline_ring.commit_tick(tick, active_records.iter().cloned());
        self.hitbox_ring.record_tick(tick, hitboxes);
        self.spatial_aoi.rebuild(active_records.iter().cloned());

        // 2. Flush pending Reliable Ordered Channel 1 spawns / possession events & Channel 3 Hot-Join baselines
        let broadcasts = std::mem::take(&mut self.pending_control_broadcasts);
        for (target_opt, msg) in broadcasts {
            let Ok(encoded) = msg.encode_bytes() else {
                continue;
            };
            if let Some(target_auth_peer) = target_opt {
                if let Some(&t_peer) = self.auth_to_transport_peer.get(&target_auth_peer) {
                    if let Ok(sent) =
                        transport.send_packet(t_peer, CH_RELIABLE_ORDERED, 0, &encoded)
                    {
                        if let Some(s) = self.peers.get_mut(&target_auth_peer) {
                            s.window_bytes_out += sent as u64;
                        }
                    }
                }
            } else {
                for (&auth_peer, &t_peer) in &self.auth_to_transport_peer {
                    if let Ok(sent) =
                        transport.send_packet(t_peer, CH_RELIABLE_ORDERED, 0, &encoded)
                    {
                        if let Some(s) = self.peers.get_mut(&auth_peer) {
                            s.window_bytes_out += sent as u64;
                        }
                    }
                }
            }
        }

        // Send initial Channel 3 `lz4_flex`-compressed Hot-Join baseline to newly connected peers!
        for (&auth_peer, sess) in &mut self.peers {
            if !sess.sent_initial_world {
                sess.sent_initial_world = true;
                if let Some(&t_peer) = self.auth_to_transport_peer.get(&auth_peer) {
                    let initial_pkt = DeltaSnapshotPacket {
                        server_tick: tick,
                        baseline_tick: 0,
                        ack_client_input_tick: sess.last_input_tick,
                        ppm_adjust: sess.latest_ppm,
                        records: active_records.clone(),
                    };
                    let raw_bytes = initial_pkt.encode_against_ring(&self.baseline_ring);
                    if let Ok(sent) =
                        transport.send_packet(t_peer, CH_BULK_COMPRESSED, 0, &raw_bytes)
                    {
                        sess.window_bytes_out += sent as u64;
                    }
                }
            }
        }

        // 3. Parallel Stage 7 Per-Client AOI Selection + Bit-Packed Delta Encoding across `JobPool` (`TDD-006` §2, §5)!
        #[derive(Clone)]
        struct PeerEncodeInput {
            auth_peer: PeerId,
            t_peer: PeerId,
            baseline_tick: u32,
            ack_input_tick: u32,
            ppm_adjust: i32,
            viewer_pos: Vec3,
            owner_slots: SmallVec<[u32; 2]>,
            aoi: ClientAoiAccumulator,
        }

        let window_budget_bytes = ((self.downstream_kbps_cap - 2.0).max(4.0) * 1024.0) as u64;
        let elapsed_ticks_in_win = tick.saturating_sub(self.window_start_tick).min(59);
        let rem_ticks_in_win = (60u32.saturating_sub(elapsed_ticks_in_win)).max(1) as u64;

        let mut jobs: Vec<PeerEncodeInput> = Vec::with_capacity(self.peers.len());
        for (&auth_peer, sess) in &self.peers {
            let Some(&t_peer) = self.auth_to_transport_peer.get(&auth_peer) else {
                continue;
            };
            let raw_acked = transport.peer_acked_baseline_tick(t_peer);
            let valid_baseline = if self.baseline_ring.get_frame(raw_acked).is_some() {
                raw_acked
            } else {
                0
            };
            let mut owner_slots = SmallVec::new();
            let mut viewer_pos = Vec3::ZERO;
            if let Some(pc) = world.get_player_controller(sess.controller) {
                if let Some(p_net) = self.net_ids.to_net(pc.possessed_pawn) {
                    owner_slots.push(p_net.slot());
                }
                if let Some(lt) = world.get_local_transform(pc.possessed_pawn) {
                    viewer_pos = lt.position;
                }
            }
            let mut aoi = sess.aoi.clone();
            let rem_window_bytes = window_budget_bytes.saturating_sub(sess.window_bytes_out);
            let paced_cap = (rem_window_bytes / rem_ticks_in_win) as usize;
            aoi.max_bytes_per_tick = aoi.max_bytes_per_tick.min(paced_cap);
            jobs.push(PeerEncodeInput {
                auth_peer,
                t_peer,
                baseline_tick: valid_baseline,
                ack_input_tick: sess.last_input_tick,
                ppm_adjust: sess.latest_ppm,
                viewer_pos,
                owner_slots,
                aoi,
            });
        }

        type EncodedPeerTuple = (PeerId, PeerId, ClientAoiAccumulator, Vec<u8>);
        let encoded_outputs: Mutex<Vec<EncodedPeerTuple>> =
            Mutex::new(Vec::with_capacity(jobs.len()));

        if !jobs.is_empty() {
            let ring_ref = &self.baseline_ring;
            let spatial_ref = &self.spatial_aoi;
            let portals_ref = &self.portals;
            let jobs_ref = &jobs;
            let out_ref = &encoded_outputs;

            pool.execute_tasks(jobs_ref.len(), |_worker, idx| {
                let mut job = jobs_ref[idx].clone();
                let records = job.aoi.select_for_tick(
                    tick,
                    job.baseline_tick,
                    &job.owner_slots,
                    job.viewer_pos,
                    spatial_ref,
                    portals_ref,
                );
                if records.is_empty() && !tick.is_multiple_of(6) {
                    out_ref
                        .lock()
                        .push((job.auth_peer, job.t_peer, job.aoi, Vec::new()));
                    return;
                }
                let pkt = DeltaSnapshotPacket {
                    server_tick: tick,
                    baseline_tick: job.baseline_tick,
                    ack_client_input_tick: job.ack_input_tick,
                    ppm_adjust: job.ppm_adjust,
                    records,
                };
                let bytes = pkt.encode_against_ring(ring_ref);
                out_ref
                    .lock()
                    .push((job.auth_peer, job.t_peer, job.aoi, bytes));
            });
        }

        let mut finished = encoded_outputs.into_inner();
        finished.sort_by_key(|(auth_peer, _, _, _)| *auth_peer);
        for (auth_peer, t_peer, mut updated_aoi, bytes) in finished {
            if let Some(sess) = self.peers.get_mut(&auth_peer) {
                updated_aoi.max_bytes_per_tick = sess.aoi.max_bytes_per_tick;
                sess.aoi = updated_aoi;
                if !bytes.is_empty() {
                    transport.record_outgoing_snapshot_tick(t_peer, tick);
                    if let Ok(sent) = transport.send_packet(t_peer, CH_UNRELIABLE, 0, &bytes) {
                        sess.window_bytes_out += sent as u64;
                    }
                }
            }
        }
        let _ = transport.flush();

        // Update 1-second rolling KB/s bandwidth window (`60` ticks)
        if tick.saturating_sub(self.window_start_tick) >= 60 && !self.peers.is_empty() {
            let elapsed_sec = (tick - self.window_start_tick) as f32 / 60.0;
            let mut sum_down_kbps = 0.0f32;
            let mut sum_up_kbps = 0.0f32;
            let mut max_client_kbps = 0.0f32;
            for sess in self.peers.values_mut() {
                let d_kbps = (sess.window_bytes_out as f32 / 1024.0) / elapsed_sec;
                let u_kbps = (sess.window_bytes_in as f32 / 1024.0) / elapsed_sec;
                sess.peak_kbps_down = sess.peak_kbps_down.max(d_kbps);
                max_client_kbps = max_client_kbps.max(d_kbps);
                sum_down_kbps += d_kbps;
                sum_up_kbps += u_kbps;
                sess.window_bytes_out = 0;
                sess.window_bytes_in = 0;
            }
            let n = self.peers.len() as f32;
            self.last_measured_down_kbps = sum_down_kbps / n;
            self.last_measured_up_kbps = sum_up_kbps / n;
            self.peak_measured_down_kbps = self.peak_measured_down_kbps.max(max_client_kbps);
            self.window_start_tick = tick;
        }

        // 4. Crash-resilient `.sag_state/` `EmbeddedWalPersistence` cell-delta append
        if let Some(ref wal) = self.persistence {
            if tick > 0 && tick.is_multiple_of(self.wal_flush_stride_ticks) {
                let mut deltas = Vec::new();
                for rec in active_records.iter().take(64) {
                    let wp = WorldPos {
                        cell: rec.transform.cell,
                        local: rec.transform.local_pos.to_array(),
                    };
                    deltas.push(CellMutationRecord {
                        level_id: "default".into(),
                        cell: wp.cell,
                        kind: CellMutationKind::UpsertEntity {
                            entity_raw: rec.net_id.0,
                            local_pos: wp.local,
                            payload_ron: format!("hp:{}", rec.health_q8),
                        },
                    });
                }
                let _ = wal.append_cell_deltas(self.epoch, tick as u64, &deltas);
            }
        }
    }

    fn authority_epoch(&self, _cell: [i32; 3]) -> AuthorityLeaseEpoch {
        self.epoch
    }

    fn telemetry(&self) -> TopologyTelemetry {
        TopologyTelemetry {
            topology_name: "sag-net-standard".into(),
            connected_peers: self.peers.len(),
            replicated_entities: self.spatial_aoi.len(),
            dormant_entities: self.dormant_entities.len(),
            downstream_kbps_per_client: self.last_measured_down_kbps,
            upstream_kbps_per_client: self.last_measured_up_kbps,
            peak_downstream_kbps: self.peak_measured_down_kbps,
            avg_rtt_ms: 0.0,
            loss_rate: 0.0,
            misprediction_replays: 0,
            possession_swaps_completed: self.possession.acked_swaps(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClientConnState {
    Disconnected,
    HelloSent { nonce: u64, sent_tick: u32 },
    RequestSent { nonce: u64, sent_tick: u32 },
    Connected { assigned_peer: PeerId },
    Rejected(DisconnectReason),
}

/// Client-side driver for `sag-net-standard` (`PredictionIsland` + `VisualSmoothingTable` + Hermite `InterpolationBuffer`).
pub struct StandardClientDriver {
    pub state: ClientConnState,
    pub schema_hash: u64,
    pub config_hash: u64,
    pub player_name: String,
    pub net_ids: NetIdMap,
    pub prediction: PredictionIsland,
    pub smoothing: VisualSmoothingTable,
    pub interp: InterpolationBuffer,
    pub baseline_cache: BTreeMap<(u32, u32), QuantizedEntityRecord>,
    pub latest_replicated: BTreeMap<NetEntityId, QuantizedEntityRecord>,
    recent_inputs: Vec<InputFrame>,
    queued_local_input: Option<InputFrame>,
    latest_server_tick: u32,
    ppm_adjust: i32,
    misprediction_replays: u64,
    possession_swaps_received: u64,
}

impl StandardClientDriver {
    pub fn new(schema_hash: u64, config_hash: u64, player_name: impl Into<String>) -> Self {
        Self {
            state: ClientConnState::Disconnected,
            schema_hash,
            config_hash,
            player_name: player_name.into(),
            net_ids: NetIdMap::new(),
            prediction: PredictionIsland::new(),
            smoothing: VisualSmoothingTable::new(),
            interp: InterpolationBuffer::new(),
            baseline_cache: BTreeMap::new(),
            latest_replicated: BTreeMap::new(),
            recent_inputs: Vec::with_capacity(4),
            queued_local_input: None,
            latest_server_tick: 0,
            ppm_adjust: 0,
            misprediction_replays: 0,
            possession_swaps_received: 0,
        }
    }

    #[inline]
    pub const fn ppm_adjust(&self) -> i32 {
        self.ppm_adjust
    }

    #[inline]
    pub const fn latest_server_tick(&self) -> u32 {
        self.latest_server_tick
    }

    #[inline]
    pub const fn possession_swaps_received(&self) -> u64 {
        self.possession_swaps_received
    }

    #[inline]
    pub const fn misprediction_replays(&self) -> u64 {
        self.misprediction_replays
    }

    pub fn queue_local_input(&mut self, mut input: InputFrame) {
        input.possession_seq = self.prediction.possession_seq();
        input.interp_server_tick = self.latest_server_tick.saturating_sub(4);
        self.queued_local_input = Some(input);
    }

    fn ensure_local_entity_for_net(
        &mut self,
        net_id: NetEntityId,
        tf: &CellRelativeTransform,
        is_pawn: bool,
        world: &mut World,
    ) -> EntityId {
        if let Some(existing) = self.net_ids.to_local(net_id) {
            if world.is_alive(existing) {
                return existing;
            }
        }
        let e = world.spawn_in_partition(1, FLAG_REPLICATED);
        let _ = world.set_local_transform(e, tf.to_local_transform(Vec3::ONE));
        let _ = world.set_velocity(e, Velocity::linear(tf.linear_vel));
        if is_pawn {
            let _ = world.set_pawn(e, Pawn::default());
            let _ = world.set_dash_state(e, DashState::default());
            let _ = world.set_health(e, Health::new(100.0));
        }
        self.net_ids.bind(e, net_id);
        e
    }

    fn apply_control_message(
        &mut self,
        msg: ReliableControlMessage,
        world: &mut World,
        transport: &mut dyn NetTransport,
    ) {
        match msg {
            ReliableControlMessage::SpawnEntity {
                net_id,
                initial_transform,
                is_pawn,
                ..
            } => {
                let _ = self.ensure_local_entity_for_net(net_id, &initial_transform, is_pawn, world);
            }
            ReliableControlMessage::DespawnEntity { net_id } => {
                if let Some(local) = self.net_ids.unbind_net(net_id) {
                    let _ = world.despawn(local);
                }
                self.interp.remove_entity(net_id);
                self.latest_replicated.remove(&net_id);
            }
            ReliableControlMessage::Possession(pev) => match pev {
                PossessionEvent::Possess {
                    peer_id,
                    pawn_net_id,
                    possession_seq,
                    parent_vehicle_socket,
                    ..
                } => {
                    if let ClientConnState::Connected { assigned_peer } = self.state {
                        if assigned_peer == peer_id {
                            let local_pawn = self.ensure_local_entity_for_net(
                                pawn_net_id,
                                &CellRelativeTransform::default(),
                                true,
                                world,
                            );
                            if let Some((veh_net, sock, off)) = parent_vehicle_socket {
                                let local_veh = self.ensure_local_entity_for_net(
                                    veh_net,
                                    &CellRelativeTransform::default(),
                                    true,
                                    world,
                                );
                                self.prediction.bind_child_turret_pawn(
                                    local_pawn,
                                    local_veh,
                                    sock,
                                    Vec3::from_array(off),
                                    possession_seq,
                                );
                            } else {
                                self.prediction
                                    .bind_root_pawn(Some(local_pawn), possession_seq, &[]);
                            }
                            self.possession_swaps_received += 1;
                            let ack = ReliableControlMessage::Possession(
                                PossessionEvent::ClientPossessionAck {
                                    peer_id: assigned_peer,
                                    possession_seq,
                                },
                            );
                            if let Ok(bytes) = ack.encode_bytes() {
                                let _ = transport.send_packet(
                                    PeerId::SERVER,
                                    CH_RELIABLE_ORDERED,
                                    0,
                                    &bytes,
                                );
                            }
                        }
                    }
                }
                PossessionEvent::Unpossess {
                    peer_id,
                    possession_seq,
                    ..
                } => {
                    if let ClientConnState::Connected { assigned_peer } = self.state {
                        if assigned_peer == peer_id {
                            self.prediction.bind_root_pawn(None, possession_seq, &[]);
                            self.possession_swaps_received += 1;
                            let ack = ReliableControlMessage::Possession(
                                PossessionEvent::ClientPossessionAck {
                                    peer_id: assigned_peer,
                                    possession_seq,
                                },
                            );
                            if let Ok(bytes) = ack.encode_bytes() {
                                let _ = transport.send_packet(
                                    PeerId::SERVER,
                                    CH_RELIABLE_ORDERED,
                                    0,
                                    &bytes,
                                );
                            }
                        }
                    }
                }
                _ => {}
            },
            ReliableControlMessage::ConfigPatch { .. } | ReliableControlMessage::MatchState { .. } => {}
        }
    }

    fn apply_snapshot(&mut self, pkt: DeltaSnapshotPacket, client_tick: u32, world: &mut World) {
        if pkt.server_tick < self.latest_server_tick && self.latest_server_tick != 0 {
            return;
        }
        self.latest_server_tick = pkt.server_tick;
        self.ppm_adjust = pkt.ppm_adjust;

        let local_possessed = self.prediction.possessed_pawn();
        for mut rec in pkt.records {
            rec.changed_tick = pkt.server_tick;
            self.baseline_cache
                .insert((pkt.server_tick, rec.net_id.slot()), rec.clone());
            self.latest_replicated.insert(rec.net_id, rec.clone());

            let local_e =
                self.ensure_local_entity_for_net(rec.net_id, &rec.transform, true, world);

            if Some(local_e) == local_possessed {
                // Stage 1 Scoped `PredictionIsland` reconciliation & `< 0.15 ms` replay!
                let rep = self.prediction.reconcile_and_replay(
                    pkt.ack_client_input_tick,
                    client_tick,
                    &rec,
                    world,
                    None,
                    &mut self.smoothing,
                    1.0 / 60.0,
                    22.0,
                );
                if rep.mispredicted {
                    self.misprediction_replays += 1;
                }
            } else {
                // Remote proxy -> push into Cubic Hermite `InterpolationBuffer` (`teleport_count` aware!)
                self.interp.push_sample(
                    rec.net_id,
                    RemoteInterpSample {
                        tick: pkt.server_tick,
                        time_sec: (pkt.server_tick as f64) / 60.0,
                        position: rec.transform.to_flat_vec3(),
                        velocity: rec.transform.linear_vel,
                        rotation: rec.transform.rotation,
                        teleport_count: rec.transform.teleport_count,
                    },
                );
                if let Some((ipos, irot)) =
                    self.interp.sample_entity(rec.net_id, (pkt.server_tick as f64) / 60.0)
                {
                    let _ = world.set_local_transform(
                        local_e,
                        LocalTransform {
                            position: ipos,
                            rotation: irot,
                            scale: Vec3::ONE,
                        },
                    );
                }
            }
        }

        // Prune client baseline cache older than 96 ticks
        if pkt.server_tick > 96 {
            let min_keep = pkt.server_tick - 96;
            self.baseline_cache.retain(|&(t, _), _| t >= min_keep);
        }
    }
}

impl NetTopologyDriver for StandardClientDriver {
    fn ingest_stage1(&mut self, world_inst: &mut WorldInstance, transport: &mut dyn NetTransport) {
        let world = &mut world_inst.world;
        let client_tick = world.tick() as u32;

        // Initiate 2-RTT handshake if disconnected
        if self.state == ClientConnState::Disconnected {
            let nonce = 0x9E37_79B9_7F4A_7C15_u64 ^ (transport.local_peer().0 as u64);
            let hello = HandshakeMessage::ClientHello {
                client_nonce: nonce,
                protocol_version: 2,
            };
            if let Ok(bytes) = hello.encode_bytes() {
                let _ =
                    transport.send_packet(PeerId::SERVER, CH_RELIABLE_ORDERED, FLAG_HANDSHAKE, &bytes);
                self.state = ClientConnState::HelloSent {
                    nonce,
                    sent_tick: client_tick,
                };
            }
        }

        let mut events = Vec::new();
        transport.poll_events(&mut events);
        for ev in events {
            let TransportEvent::Packet {
                channel,
                flags,
                payload,
                ..
            } = ev
            else {
                continue;
            };

            if (flags & FLAG_HANDSHAKE) != 0 {
                let Ok(hs) = HandshakeMessage::decode_bytes(&payload) else {
                    continue;
                };
                match hs {
                    HandshakeMessage::ServerCookieChallenge {
                        client_nonce,
                        timestamp_bucket,
                        cookie_hmac,
                    } => {
                        let req = HandshakeMessage::ClientConnectRequest {
                            client_nonce,
                            timestamp_bucket,
                            cookie_hmac,
                            schema_registry_hash: self.schema_hash,
                            config_bake_hash: self.config_hash,
                            player_name: self.player_name.clone(),
                        };
                        if let Ok(bytes) = req.encode_bytes() {
                            let _ = transport.send_packet(
                                PeerId::SERVER,
                                CH_RELIABLE_ORDERED,
                                FLAG_HANDSHAKE,
                                &bytes,
                            );
                            self.state = ClientConnState::RequestSent {
                                nonce: client_nonce,
                                sent_tick: client_tick,
                            };
                        }
                    }
                    HandshakeMessage::ServerConnectAccept {
                        assigned_peer,
                        ppm_adjust,
                        server_tick,
                        ..
                    } => {
                        self.state = ClientConnState::Connected { assigned_peer };
                        self.ppm_adjust = ppm_adjust;
                        self.latest_server_tick = server_tick;
                    }
                    HandshakeMessage::RejectOrDisconnect { reason } => {
                        self.state = ClientConnState::Rejected(reason);
                    }
                    _ => {}
                }
                continue;
            }

            if channel == CH_RELIABLE_ORDERED {
                if let Ok(ctrl) = ReliableControlMessage::decode_bytes(&payload) {
                    self.apply_control_message(ctrl, world, transport);
                }
            } else if channel == CH_UNRELIABLE || channel == CH_BULK_COMPRESSED {
                let cache_ref = &self.baseline_cache;
                if let Ok(snap) = DeltaSnapshotPacket::decode_against_client_cache(
                    &payload,
                    |base_t, nid| cache_ref.get(&(base_t, nid.slot())).cloned(),
                ) {
                    self.apply_snapshot(snap, client_tick, world);
                }
            }
        }
    }

    fn replicate_stage7(
        &mut self,
        world_inst: &WorldInstance,
        _pool: &JobPool,
        transport: &mut dyn NetTransport,
    ) {
        if !matches!(self.state, ClientConnState::Connected { .. }) {
            let _ = transport.flush();
            return;
        }
        let tick = world_inst.world.tick() as u32;
        let inp = self.queued_local_input.take().unwrap_or(InputFrame {
            tick,
            interp_server_tick: self.latest_server_tick.saturating_sub(4),
            possession_seq: self.prediction.possession_seq(),
            ..InputFrame::default()
        });
        if self.recent_inputs.len() >= 3 {
            self.recent_inputs.remove(0);
        }
        self.recent_inputs.push(inp);

        let bundle = InputBundle::from_recent(&self.recent_inputs);
        let bytes = bundle.encode_bytes();
        let _ = transport.send_packet(PeerId::SERVER, CH_UNRELIABLE, 0, &bytes);
        let _ = transport.flush();
    }

    fn authority_epoch(&self, _cell: [i32; 3]) -> AuthorityLeaseEpoch {
        1
    }

    fn telemetry(&self) -> TopologyTelemetry {
        TopologyTelemetry {
            topology_name: "sag-net-standard-client".into(),
            connected_peers: usize::from(matches!(self.state, ClientConnState::Connected { .. })),
            replicated_entities: self.latest_replicated.len(),
            dormant_entities: 0,
            downstream_kbps_per_client: 0.0,
            upstream_kbps_per_client: 0.0,
            peak_downstream_kbps: 0.0,
            avg_rtt_ms: 0.0,
            loss_rate: 0.0,
            misprediction_replays: self.misprediction_replays,
            possession_swaps_completed: self.possession_swaps_received,
        }
    }
}
