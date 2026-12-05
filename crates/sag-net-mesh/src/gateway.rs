//! Decoupled `MeshReplicationGraph`, Persistent `sag-gateway` Edge Router (`MeshGatewayRouter`),
//! `MeshWorkerDriver`, and `MeshClientDriver` (`TDD-006` §2–§6).
//!
//! - Clients maintain **1 persistent QUIC/UDP/SimNet session** to `MeshGatewayRouter` (`0` reconnects!).
//! - Entities retain their exact **`NetEntityId(u64)`** across all server borders (`0` ID churn!).
//! - Both `MeshReplicationGraph` and `WorldPersistenceBackend` reject stale `AuthorityLeaseEpoch` writes!

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::{Quat, Vec3};
use parking_lot::{Mutex, RwLock};
use sag_kernel::JobPool;
use sag_net::{
    CellRelativeTransform, ClockDriftPacer, DeltaSnapshotPacket, DisconnectReason,
    HandshakeMessage, HistoricalHitbox, HitValidationResult, HitboxHistoryRing, InputBundle,
    InterpolationBuffer, MeshZoneInspectorSnapshot, NetEntityId, NetIdMap, NetTopologyDriver,
    NetTransport, PeerId, PossessionEvent, PredictionIsland, QuantizedBaselineRing,
    QuantizedEntityRecord, ReliableControlMessage, RemoteInterpSample, ServerHandshakeGate,
    TopologyTelemetry, TransportEvent, VisualSmoothingTable, CH_BULK_COMPRESSED,
    CH_RELIABLE_ORDERED, CH_UNRELIABLE, FLAG_HANDSHAKE, FLAG_MESH_INTERNAL,
};
use sag_sdk::{InputFrame, PawnInputState, ACTION_FIRE};
use sag_world::{
    ArchetypeNetIndex, AuthorityLeaseEpoch, CellMutationKind, CellMutationRecord, DashState,
    EntityId, Health, Pawn, PhysicsWorld, PlayerController, Velocity, World, WorldInstance,
    WorldPersistenceBackend, WorldPos, FLAG_REPLICATED,
};
use smallvec::SmallVec;

use crate::halo::{BoundaryGhostHaloBook, MeshHaloFrame, MeshHaloProxy};
use crate::handoff::{
    AuthorityHandoffBundle, CommitRouteSwitch, MeshClusterMessage, WorkerEpochEntityPublish,
};
use crate::partition::{default_owner_for_cell, MeshPartitionOrchestrator};

/// PeerId base offset reserved for intra-cluster `MeshWorkerDriver` endpoints (`10_000 + node_id`).
pub const MESH_WORKER_PEER_BASE: u32 = 10_000;

#[inline]
pub const fn worker_peer_id(node_id: u16) -> PeerId {
    PeerId(MESH_WORKER_PEER_BASE + (node_id as u32))
}

/// Decoupled `MeshReplicationGraph` maintaining the authoritative cluster-wide AOI view fenced by
/// monotonic `AuthorityLeaseEpoch` tokens (`TDD-006` §2, §5, §7 Risk #2).
#[derive(Clone, Debug, Default)]
pub struct MeshReplicationGraph {
    latest_entities: BTreeMap<NetEntityId, (AuthorityLeaseEpoch, u16, QuantizedEntityRecord)>,
    pub baseline_ring: QuantizedBaselineRing,
    rejected_stale_epoch_ops: u64,
}

impl MeshReplicationGraph {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn entity_count(&self) -> usize {
        self.latest_entities.len()
    }

    #[inline]
    pub const fn rejected_stale_epoch_ops(&self) -> u64 {
        self.rejected_stale_epoch_ops
    }

    /// Ingests an entity update from `source_node` guarded by `lease_epoch` split-brain fencing!
    ///
    /// Any delayed or zombie update carrying `lease_epoch < current_epoch` (or from an outdated
    /// `source_node` at the same epoch after a `CommitRouteSwitch`) is deterministically rejected!
    pub fn ingest_fenced_entity(
        &mut self,
        source_node: u16,
        lease_epoch: AuthorityLeaseEpoch,
        record: QuantizedEntityRecord,
    ) -> bool {
        if let Some((cur_ep, cur_owner, cur_rec)) = self.latest_entities.get(&record.net_id) {
            if lease_epoch < *cur_ep {
                self.rejected_stale_epoch_ops += 1;
                return false;
            }
            if lease_epoch == *cur_ep && source_node != *cur_owner {
                self.rejected_stale_epoch_ops += 1;
                return false;
            }
            if lease_epoch == *cur_ep && record.changed_tick < cur_rec.changed_tick {
                return false;
            }
        }
        self.latest_entities
            .insert(record.net_id, (lease_epoch, source_node, record));
        true
    }

    /// Applies an atomic `CommitRouteSwitch`, immediately advancing `net_id`'s minimum accepted
    /// `(lease_epoch, new_owner_node)` so any late packet from `old_owner_node` is rejected!
    pub fn apply_route_switch(&mut self, sw: &CommitRouteSwitch) {
        if let Some((cur_ep, cur_owner, _)) = self.latest_entities.get_mut(&sw.net_id) {
            if sw.lease_epoch >= *cur_ep {
                *cur_ep = sw.lease_epoch;
                *cur_owner = sw.new_owner_node;
            } else {
                self.rejected_stale_epoch_ops += 1;
            }
        }
    }

    /// Commits the current unified cluster tick into `QuantizedBaselineRing` for delta encoding.
    pub fn commit_cluster_tick(&mut self, tick: u32) {
        let iter = self
            .latest_entities
            .values()
            .map(|(_, _, rec)| rec.clone());
        self.baseline_ring.commit_tick(tick, iter);
    }

    /// Selects prioritized 4-Ring AOI records for a client at `viewer_pos` (`<= max_bytes_per_tick`).
    #[allow(clippy::too_many_arguments)]
    pub fn select_aoi_for_client(
        &self,
        owner_pawn: Option<NetEntityId>,
        viewer_pos: Vec3,
        baseline_tick: u32,
        tick: u32,
        ticks_since_sent: &mut BTreeMap<u32, u16>,
        known_slots: &mut BTreeSet<u32>,
        max_bytes: usize,
    ) -> Vec<QuantizedEntityRecord> {
        let mut scored: Vec<(u32, NetEntityId, usize)> =
            Vec::with_capacity(self.latest_entities.len());

        for (&nid, (_, _, rec)) in &self.latest_entities {
            let slot = nid.slot();
            let is_owner = Some(nid) == owner_pawn;
            let pos = rec.transform.to_flat_vec3();
            let d2 = viewer_pos.distance_squared(pos);

            let (base_w, stride): (f32, u16) = if is_owner {
                (300.0, 1)
            } else if d2 <= 40.0 * 40.0 {
                (8.0, 2)
            } else if d2 <= 180.0 * 180.0 {
                (2.5, 4)
            } else if d2 <= 1_000.0 * 1_000.0 {
                (0.45, 15)
            } else {
                continue;
            };

            let age = ticks_since_sent
                .entry(slot)
                .and_modify(|a| *a = a.saturating_add(1))
                .or_insert(stride);

            let never_sent = !known_slots.contains(&slot);
            if !never_sent && baseline_tick > 0 && rec.changed_tick <= baseline_tick {
                continue;
            }
            if !never_sent && !is_owner && *age < stride {
                continue;
            }

            let speed = rec.transform.linear_vel.length();
            let prio = (base_w * (1.0 + speed * 0.08) * ((*age).max(1) as f32) * 1000.0)
                .clamp(0.0, 4_000_000_000.0) as u32;
            let est = if baseline_tick > 0 && !never_sent { 28 } else { 46 };
            scored.push((prio, nid, est));
        }

        let _ = tick;
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut used = 38usize; // PacketHeader (16B) + DeltaSnapshotPacket header (22B)
        let mut out = Vec::new();
        for (_p, nid, est) in scored {
            if used + est > max_bytes {
                // Only exceed `max_bytes` for the single owner pawn if `max_bytes >= 64`
                if !out.is_empty() || Some(nid) != owner_pawn || max_bytes < 64 {
                    break;
                }
            }
            if let Some((_, _, rec)) = self.latest_entities.get(&nid) {
                ticks_since_sent.insert(nid.slot(), 0);
                known_slots.insert(nid.slot());
                used += est;
                out.push(rec.clone());
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
struct GatewayClientSession {
    transport_peer: PeerId,
    player_index: u8,
    pawn_net_id: NetEntityId,
    owner_node: u16,
    possession_seq: u32,
    pacer: ClockDriftPacer,
    last_input_tick: u32,
    latest_ppm: i32,
    sent_initial_baseline: bool,
    ticks_since_sent: BTreeMap<u32, u16>,
    known_slots: BTreeSet<u32>,
    window_bytes_out: u64,
}

/// Persistent `sag-gateway` Edge Router & Replication Fan-Out Coordinator (`TDD-006` §2, §4, §5).
///
/// Terminates all client sessions (`0` socket reconnects on border crossings!), routes `InputFrame`s
/// to each pawn's active `MeshWorkerDriver`, enforces `AuthorityLeaseEpoch` split-brain fencing on
/// `MeshReplicationGraph`, and fans out `<= 48 KB/s` downstream snapshots in parallel across `JobPool`.
pub struct MeshGatewayRouter {
    pub gate: ServerHandshakeGate,
    pub graph: MeshReplicationGraph,
    pub orchestrator: Arc<RwLock<MeshPartitionOrchestrator>>,
    clients: BTreeMap<PeerId, GatewayClientSession>,
    transport_to_auth_peer: BTreeMap<PeerId, PeerId>,
    worker_peers: BTreeMap<u16, PeerId>,
    pending_worker_msgs: BTreeMap<u16, Vec<Vec<u8>>>,
    pending_client_controls: Vec<(Option<PeerId>, ReliableControlMessage)>,
    next_global_net_slot: u32,
    gateway_tick: u32,
    total_route_switches: u64,
    max_observed_handoff_ticks: u32,
    downstream_kbps_cap: f32,
    window_start_tick: u32,
    last_down_kbps: f32,
    peak_down_kbps: f32,
    total_halo_proxies: usize,
}

impl MeshGatewayRouter {
    pub fn new(
        total_nodes: u16,
        schema_hash: u64,
        config_hash: u64,
        world_seed: u64,
        max_clients: u16,
        orchestrator: Arc<RwLock<MeshPartitionOrchestrator>>,
    ) -> Self {
        let _ = total_nodes;
        Self {
            gate: ServerHandshakeGate::new(
                world_seed ^ 0x4D45_5348,
                schema_hash,
                config_hash,
                world_seed,
                60,
                max_clients,
            ),
            graph: MeshReplicationGraph::new(),
            orchestrator,
            clients: BTreeMap::new(),
            transport_to_auth_peer: BTreeMap::new(),
            worker_peers: BTreeMap::new(),
            pending_worker_msgs: BTreeMap::new(),
            pending_client_controls: Vec::new(),
            next_global_net_slot: 1,
            gateway_tick: 0,
            total_route_switches: 0,
            max_observed_handoff_ticks: 0,
            downstream_kbps_cap: 44.0,
            window_start_tick: 0,
            last_down_kbps: 0.0,
            peak_down_kbps: 0.0,
            total_halo_proxies: 0,
        }
    }

    #[inline]
    pub fn registered_worker_count(&self) -> usize {
        self.worker_peers.len()
    }

    #[inline]
    fn resolve_worker_peer(&self, node_id: u16) -> PeerId {
        self.worker_peers
            .get(&node_id)
            .copied()
            .unwrap_or_else(|| worker_peer_id(node_id))
    }

    fn send_or_queue_to_worker(
        &mut self,
        cluster_transport: &mut dyn NetTransport,
        node_id: u16,
        channel: u8,
        bytes: &[u8],
    ) {
        let target_peer = self.resolve_worker_peer(node_id);
        if cluster_transport
            .send_packet(target_peer, channel, FLAG_MESH_INTERNAL, bytes)
            .is_err()
            && channel == CH_RELIABLE_ORDERED
        {
            self.pending_worker_msgs
                .entry(node_id)
                .or_default()
                .push(bytes.to_vec());
        }
    }

    #[inline]
    pub fn connected_client_count(&self) -> usize {
        self.clients.len()
    }

    #[inline]
    pub const fn total_route_switches(&self) -> u64 {
        self.total_route_switches
    }

    #[inline]
    pub const fn max_observed_handoff_ticks(&self) -> u32 {
        self.max_observed_handoff_ticks
    }

    #[inline]
    pub const fn peak_downstream_kbps(&self) -> f32 {
        self.peak_down_kbps
    }

    #[inline]
    pub const fn avg_downstream_kbps(&self) -> f32 {
        self.last_down_kbps
    }

    fn alloc_global_net_id(&mut self, archetype_tag: u8) -> NetEntityId {
        let slot = self.next_global_net_slot;
        self.next_global_net_slot += 1;
        NetEntityId::new(slot, 1, archetype_tag)
    }

    /// Injects a synthetic entity publish directly into `MeshReplicationGraph` (used by split-brain
    /// fencing verifiers & intra-process worker bridges).
    pub fn inject_worker_entity_publish(
        &mut self,
        source_node: u16,
        lease_epoch: AuthorityLeaseEpoch,
        record: QuantizedEntityRecord,
    ) -> bool {
        self.graph
            .ingest_fenced_entity(source_node, lease_epoch, record)
    }

    /// Steps one `60 Hz` gateway frame:
    /// 1. Polls external `client_transport` (2-RTT cookie/schema handshake + `InputBundle` routing)
    /// 2. Polls internal `cluster_transport` (`WorkerStateBatch` + `CommitRouteSwitch` + hot-split rebalancing)
    /// 3. Encodes per-client 4-Ring AOI `DeltaSnapshotPacket`s in parallel across `pool`!
    pub fn step_gateway_tick(
        &mut self,
        pool: &JobPool,
        client_transport: &mut dyn NetTransport,
        cluster_transport: &mut dyn NetTransport,
    ) {
        self.gateway_tick = self.gateway_tick.wrapping_add(1);
        let tick = self.gateway_tick;
        let bucket = (tick / 300) as u64;

        // 1. Poll internal cluster messages from `MeshWorkerDriver`s FIRST so `CommitRouteSwitch`
        //    updates take effect immediately (`<= 1` tick handoff latency)!
        let mut cluster_events = Vec::new();
        cluster_transport.poll_events(&mut cluster_events);
        let mut halo_sum = 0usize;
        let mut cell_entity_counts: BTreeMap<[i32; 3], (u32, u32, f32)> = BTreeMap::new();

        for ev in cluster_events {
            let TransportEvent::Packet { from, payload, .. } = ev else {
                continue;
            };
            let Ok(msg) = MeshClusterMessage::decode_bytes(&payload) else {
                continue;
            };
            match msg {
                MeshClusterMessage::WorkerRegister { node_id, .. } => {
                    self.worker_peers.insert(node_id, from);
                    if let Some(queued) = self.pending_worker_msgs.remove(&node_id) {
                        for q_bytes in queued {
                            let _ = cluster_transport.send_packet(
                                from,
                                CH_RELIABLE_ORDERED,
                                FLAG_MESH_INTERNAL,
                                &q_bytes,
                            );
                        }
                    }
                }
                MeshClusterMessage::Handoff(bundle) => {
                    // Relay worker-to-worker handoff bundle in hub-and-spoke multi-process clusters!
                    let to_node = bundle.to_node;
                    if let Ok(bytes) = MeshClusterMessage::Handoff(bundle).encode_bytes() {
                        self.send_or_queue_to_worker(
                            cluster_transport,
                            to_node,
                            CH_RELIABLE_ORDERED,
                            &bytes,
                        );
                    }
                }
                MeshClusterMessage::Halo(halo_frame) => {
                    let src = halo_frame.source_node;
                    if let Ok(bytes) = MeshClusterMessage::Halo(halo_frame).encode_bytes() {
                        let ch = if bytes.len() <= sag_net::MAX_DATAGRAM_PAYLOAD_BYTES {
                            CH_UNRELIABLE
                        } else {
                            CH_BULK_COMPRESSED
                        };
                        let targets: Vec<(u16, PeerId)> = self
                            .worker_peers
                            .iter()
                            .map(|(&n, &p)| (n, p))
                            .collect();
                        for (n, peer) in targets {
                            if n != src {
                                let _ = cluster_transport.send_packet(
                                    peer,
                                    ch,
                                    FLAG_MESH_INTERNAL,
                                    &bytes,
                                );
                            }
                        }
                    }
                }
                MeshClusterMessage::RouteSwitch(sw) => {
                    self.graph.apply_route_switch(&sw);
                    if let Some(peer) = sw.controller_peer {
                        if let Some(sess) = self.clients.get_mut(&peer) {
                            if sw.lease_epoch >= 1 {
                                sess.owner_node = sw.new_owner_node;
                            }
                        }
                    }
                    // Record true un-clamped route-switch tick latency!
                    let latency = tick.saturating_sub(sw.initiated_tick);
                    self.max_observed_handoff_ticks = self.max_observed_handoff_ticks.max(latency);
                    self.total_route_switches += 1;
                }
                MeshClusterMessage::WorkerStateBatch {
                    source_node,
                    entity_count,
                    halo_proxy_count,
                    cell_cpu_ms,
                    primary_cell,
                    max_worker_handoff_ticks,
                    entities,
                    ..
                } => {
                    self.worker_peers.entry(source_node).or_insert(from);
                    self.max_observed_handoff_ticks = self
                        .max_observed_handoff_ticks
                        .max(max_worker_handoff_ticks);
                    halo_sum += halo_proxy_count as usize;
                    let entry = cell_entity_counts
                        .entry(primary_cell)
                        .or_insert((0, 0, 0.0));
                    entry.0 += entity_count;
                    entry.1 = entry.1.max(halo_proxy_count);
                    entry.2 += cell_cpu_ms;

                    for item in entities {
                        self.graph.ingest_fenced_entity(
                            source_node,
                            item.lease_epoch,
                            item.record,
                        );
                    }
                }
                _ => {}
            }
        }
        if halo_sum > 0 {
            self.total_halo_proxies = halo_sum;
        }

        // Evaluate `64m` hot-cell octant sub-splitting across reported cells!
        if !cell_entity_counts.is_empty() {
            let total_nodes = self.orchestrator.read().total_nodes();
            let mut split_notifications = Vec::new();
            {
                let mut orch = self.orchestrator.write();
                for (cell, (ent_cnt, halo_cnt, cpu_ms)) in cell_entity_counts {
                    if orch.report_cell_telemetry_and_rebalance(cell, ent_cnt, halo_cnt, cpu_ms) {
                        let is_split = orch.is_cell_hot_split(cell);
                        let ep = orch.authority_epoch_for_cell(cell);
                        split_notifications.push((cell, is_split, ep));
                    }
                }
            }
            for (cell, is_hot_split, lease_epoch) in split_notifications {
                let notify = MeshClusterMessage::HotSplitLeaseUpdate {
                    cell,
                    is_hot_split,
                    lease_epoch,
                };
                if let Ok(bytes) = notify.encode_bytes() {
                    for n in 0..total_nodes {
                        self.send_or_queue_to_worker(
                            cluster_transport,
                            n,
                            CH_RELIABLE_ORDERED,
                            &bytes,
                        );
                    }
                }
            }
        }

        // 2. Poll external client packets (`2-RTT` Handshake + `InputBundle` zero-reconnect routing!)
        let mut client_events = Vec::new();
        client_transport.poll_events(&mut client_events);
        let total_nodes = self.orchestrator.read().total_nodes();

        for ev in client_events {
            match ev {
                TransportEvent::PeerConnected(_) => {}
                TransportEvent::PeerDisconnected(t_peer, _) => {
                    if let Some(auth_peer) = self.transport_to_auth_peer.remove(&t_peer) {
                        self.clients.remove(&auth_peer);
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
                                    let _ = client_transport.send_packet(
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
                                    tick,
                                    &req,
                                ) {
                                    Ok((assigned_peer, accept_msg)) => {
                                        if let Ok(bytes) = accept_msg.encode_bytes() {
                                            let _ = client_transport.send_packet(
                                                from,
                                                CH_RELIABLE_ORDERED,
                                                FLAG_HANDSHAKE,
                                                &bytes,
                                            );
                                        }
                                        let player_idx =
                                            assigned_peer.0.saturating_sub(1).min(254) as u8;
                                        let ctrl_net = self.alloc_global_net_id(1);
                                        let pawn_net = self.alloc_global_net_id(2);

                                        // Distribute initial spawns near cell borders (`x ~ 110..126m` in Cell 0)
                                        // so players naturally cross `256m` borders & exercise Ghost Halos!
                                        let row = (assigned_peer.0 - 1) % 16;
                                        let col = (assigned_peer.0 - 1) / 16;
                                        let spawn_pos = Vec3::new(
                                            96.0 + (col as f32) * 8.0,
                                            0.95,
                                            (row as f32) * 6.0 - 45.0,
                                        );
                                        let spawn_tf = CellRelativeTransform::from_world_transform(
                                            spawn_pos,
                                            Quat::IDENTITY,
                                            Vec3::ZERO,
                                            0,
                                        );
                                        let (home_node, lease_ep) = {
                                            let mut orch = self.orchestrator.write();
                                            let (n, ep, _, _) =
                                                orch.resolve_entity_authority(pawn_net, spawn_pos);
                                            (n % total_nodes, ep)
                                        };

                                        // Instruct `home_node` worker to spawn the authoritative Pawn
                                        let spawn_cmd = MeshClusterMessage::GatewaySpawnPlayer {
                                            assigned_peer,
                                            player_index: player_idx,
                                            pawn_net_id: pawn_net,
                                            controller_net_id: ctrl_net,
                                            possession_seq: 1,
                                            spawn_transform: spawn_tf,
                                            lease_epoch: lease_ep,
                                        };
                                        if let Ok(cmd_bytes) = spawn_cmd.encode_bytes() {
                                            self.send_or_queue_to_worker(
                                                cluster_transport,
                                                home_node,
                                                CH_RELIABLE_ORDERED,
                                                &cmd_bytes,
                                            );
                                        }

                                        // Queue Reliable Channel 1 Spawn + Possess to clients (`1` persistent session!)
                                        self.pending_client_controls.push((
                                            None,
                                            ReliableControlMessage::SpawnEntity {
                                                net_id: pawn_net,
                                                archetype_index: ArchetypeNetIndex(0),
                                                archetype_slug: "mesh_player_avatar".into(),
                                                initial_transform: spawn_tf,
                                                is_pawn: true,
                                            },
                                        ));
                                        self.pending_client_controls.push((
                                            Some(assigned_peer),
                                            ReliableControlMessage::Possession(
                                                PossessionEvent::Possess {
                                                    peer_id: assigned_peer,
                                                    controller_net_id: ctrl_net,
                                                    pawn_net_id: pawn_net,
                                                    possession_seq: 1,
                                                    parent_vehicle_socket: None,
                                                },
                                            ),
                                        ));

                                        self.transport_to_auth_peer.insert(from, assigned_peer);
                                        self.clients.insert(
                                            assigned_peer,
                                            GatewayClientSession {
                                                transport_peer: from,
                                                player_index: player_idx,
                                                pawn_net_id: pawn_net,
                                                owner_node: home_node,
                                                possession_seq: 1,
                                                pacer: ClockDriftPacer::new(2.0),
                                                last_input_tick: 0,
                                                latest_ppm: 0,
                                                sent_initial_baseline: false,
                                                ticks_since_sent: BTreeMap::new(),
                                                known_slots: BTreeSet::new(),
                                                window_bytes_out: 0,
                                            },
                                        );
                                    }
                                    Err(reason) => {
                                        let rej = HandshakeMessage::RejectOrDisconnect { reason };
                                        if let Ok(bytes) = rej.encode_bytes() {
                                            let _ = client_transport.send_packet(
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
                    if channel == CH_UNRELIABLE {
                        let Ok(bundle) = InputBundle::decode_bytes(&payload) else {
                            continue;
                        };
                        if let Some(sess) = self.clients.get_mut(&auth_peer) {
                            let mut accepted_frames = SmallVec::new();
                            for f in bundle.frames {
                                if f.possession_seq != sess.possession_seq {
                                    continue;
                                }
                                if f.tick > sess.last_input_tick {
                                    sess.last_input_tick = f.tick;
                                    let lead = (f.tick as i32) - (tick as i32);
                                    sess.latest_ppm = sess.pacer.observe_input_lead(lead);
                                }
                                accepted_frames.push(f);
                            }
                            if !accepted_frames.is_empty() {
                                let routed = MeshClusterMessage::GatewayRoutedInput {
                                    assigned_peer: auth_peer,
                                    player_index: sess.player_index,
                                    pawn_net_id: sess.pawn_net_id,
                                    frames: accepted_frames,
                                };
                                if let Ok(r_bytes) = routed.encode_bytes() {
                                    let target_w_peer = self
                                        .worker_peers
                                        .get(&sess.owner_node)
                                        .copied()
                                        .unwrap_or_else(|| worker_peer_id(sess.owner_node));
                                    let _ = cluster_transport.send_packet(
                                        target_w_peer,
                                        CH_UNRELIABLE,
                                        FLAG_MESH_INTERNAL,
                                        &r_bytes,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        let _ = cluster_transport.flush();

        // 3. Commit unified cluster baseline & fan out Reliable Ch 1 + Unreliable Ch 0 AOI deltas!
        self.graph.commit_cluster_tick(tick);

        let controls = std::mem::take(&mut self.pending_client_controls);
        for (target_opt, ctrl_msg) in controls {
            let Ok(bytes) = ctrl_msg.encode_bytes() else {
                continue;
            };
            if let Some(target_peer) = target_opt {
                if let Some(sess) = self.clients.get_mut(&target_peer) {
                    if let Ok(sent) = client_transport.send_packet(
                        sess.transport_peer,
                        CH_RELIABLE_ORDERED,
                        0,
                        &bytes,
                    ) {
                        sess.window_bytes_out += sent as u64;
                    }
                }
            } else {
                for sess in self.clients.values_mut() {
                    if let Ok(sent) = client_transport.send_packet(
                        sess.transport_peer,
                        CH_RELIABLE_ORDERED,
                        0,
                        &bytes,
                    ) {
                        sess.window_bytes_out += sent as u64;
                    }
                }
            }
        }

        // Send initial Channel 3 `lz4_flex` baseline to brand-new clients once entities exist
        let all_records: Vec<QuantizedEntityRecord> = self
            .graph
            .latest_entities
            .values()
            .map(|(_, _, r)| r.clone())
            .collect();
        if !all_records.is_empty() {
            for sess in self.clients.values_mut() {
                if !sess.sent_initial_baseline {
                    sess.sent_initial_baseline = true;
                    let init_pkt = DeltaSnapshotPacket {
                        server_tick: tick,
                        baseline_tick: 0,
                        ack_client_input_tick: sess.last_input_tick,
                        ppm_adjust: sess.latest_ppm,
                        records: all_records.iter().take(48).cloned().collect(),
                    };
                    let raw = init_pkt.encode_against_ring(&self.graph.baseline_ring);
                    if let Ok(sent) = client_transport.send_packet(
                        sess.transport_peer,
                        CH_BULK_COMPRESSED,
                        0,
                        &raw,
                    ) {
                        sess.window_bytes_out += sent as u64;
                    }
                }
            }
        }

        // Parallel per-client AOI delta encoding across `JobPool` (`<= 48 KB/s` downstream per client!)
        #[derive(Clone)]
        struct ClientFanoutJob {
            auth_peer: PeerId,
            t_peer: PeerId,
            pawn_net_id: NetEntityId,
            viewer_pos: Vec3,
            baseline_tick: u32,
            ack_input_tick: u32,
            ppm_adjust: i32,
            ticks_since_sent: BTreeMap<u32, u16>,
            known_slots: BTreeSet<u32>,
            max_bytes: usize,
        }

        let steady_max_bytes_per_tick = (((self.downstream_kbps_cap * 1024.0) / 60.0) as usize)
            .saturating_sub(16)
            .clamp(96, 760);
        let window_budget_bytes = (self.downstream_kbps_cap * 1024.0) as u64;
        let elapsed_ticks_in_win = tick.saturating_sub(self.window_start_tick).min(59);
        let rem_ticks_in_win = (60u32.saturating_sub(elapsed_ticks_in_win)).max(1) as u64;

        let mut jobs = Vec::with_capacity(self.clients.len());
        for (&auth_peer, sess) in &self.clients {
            let raw_ack = client_transport.peer_acked_baseline_tick(sess.transport_peer);
            let valid_base = if self.graph.baseline_ring.get_frame(raw_ack).is_some() {
                raw_ack
            } else {
                0
            };
            let viewer_pos = self
                .graph
                .latest_entities
                .get(&sess.pawn_net_id)
                .map_or(Vec3::ZERO, |(_, _, r)| r.transform.to_flat_vec3());

            let rem_window_bytes = window_budget_bytes.saturating_sub(sess.window_bytes_out);
            let paced_cap = (rem_window_bytes / rem_ticks_in_win) as usize;
            let client_max_bytes = steady_max_bytes_per_tick.min(paced_cap);

            jobs.push(ClientFanoutJob {
                auth_peer,
                t_peer: sess.transport_peer,
                pawn_net_id: sess.pawn_net_id,
                viewer_pos,
                baseline_tick: valid_base,
                ack_input_tick: sess.last_input_tick,
                ppm_adjust: sess.latest_ppm,
                ticks_since_sent: sess.ticks_since_sent.clone(),
                known_slots: sess.known_slots.clone(),
                max_bytes: client_max_bytes,
            });
        }

        type FanoutResult = (
            PeerId,
            PeerId,
            BTreeMap<u32, u16>,
            BTreeSet<u32>,
            Vec<u8>,
        );
        let results: Mutex<Vec<FanoutResult>> = Mutex::new(Vec::with_capacity(jobs.len()));

        if !jobs.is_empty() {
            let graph_ref = &self.graph;
            let jobs_ref = &jobs;
            let out_ref = &results;
            pool.execute_tasks(jobs_ref.len(), |_worker, idx| {
                let mut j = jobs_ref[idx].clone();
                let recs = if j.max_bytes < 54 {
                    Vec::new()
                } else {
                    graph_ref.select_aoi_for_client(
                        Some(j.pawn_net_id),
                        j.viewer_pos,
                        j.baseline_tick,
                        tick,
                        &mut j.ticks_since_sent,
                        &mut j.known_slots,
                        j.max_bytes,
                    )
                };
                if recs.is_empty() && (!tick.is_multiple_of(6) || j.max_bytes < 38) {
                    out_ref.lock().push((
                        j.auth_peer,
                        j.t_peer,
                        j.ticks_since_sent,
                        j.known_slots,
                        Vec::new(),
                    ));
                    return;
                }
                let pkt = DeltaSnapshotPacket {
                    server_tick: tick,
                    baseline_tick: j.baseline_tick,
                    ack_client_input_tick: j.ack_input_tick,
                    ppm_adjust: j.ppm_adjust,
                    records: recs,
                };
                let bytes = pkt.encode_against_ring(&graph_ref.baseline_ring);
                out_ref.lock().push((
                    j.auth_peer,
                    j.t_peer,
                    j.ticks_since_sent,
                    j.known_slots,
                    bytes,
                ));
            });
        }

        let mut finished = results.into_inner();
        finished.sort_by_key(|(auth_peer, _, _, _, _)| *auth_peer);
        for (auth_peer, t_peer, tss, ks, bytes) in finished {
            if let Some(sess) = self.clients.get_mut(&auth_peer) {
                sess.ticks_since_sent = tss;
                sess.known_slots = ks;
                if !bytes.is_empty() {
                    client_transport.record_outgoing_snapshot_tick(t_peer, tick);
                    if let Ok(sent) = client_transport.send_packet(t_peer, CH_UNRELIABLE, 0, &bytes)
                    {
                        sess.window_bytes_out += sent as u64;
                    }
                }
            }
        }
        let _ = client_transport.flush();

        if tick.saturating_sub(self.window_start_tick) >= 60 && !self.clients.is_empty() {
            let elapsed_s = (tick - self.window_start_tick) as f32 / 60.0;
            let mut sum_kbps = 0.0f32;
            let mut max_kbps = 0.0f32;
            for sess in self.clients.values_mut() {
                let kbps = (sess.window_bytes_out as f32 / 1024.0) / elapsed_s;
                sum_kbps += kbps;
                max_kbps = max_kbps.max(kbps);
                sess.window_bytes_out = 0;
            }
            self.last_down_kbps = sum_kbps / (self.clients.len() as f32);
            self.peak_down_kbps = self.peak_down_kbps.max(max_kbps);
            self.window_start_tick = tick;
        }
    }

    /// Exports the live `MeshZoneInspectorSnapshot` for `sag-director`'s `ServerMeshInspector` (`F4`).
    pub fn inspector_snapshot(&self) -> MeshZoneInspectorSnapshot {
        let orch = self.orchestrator.read();
        let (active_256m, active_64m, zones) = orch.export_zone_records();
        MeshZoneInspectorSnapshot {
            total_nodes: orch.total_nodes(),
            connected_clients: self.clients.len() as u16,
            active_256m_cells: active_256m,
            active_64m_hot_splits: active_64m,
            ghost_halo_proxies: self.total_halo_proxies,
            total_fenced_handoffs: self.total_route_switches,
            max_handoff_ticks: self.max_observed_handoff_ticks,
            rejected_stale_epoch_ops: self.graph.rejected_stale_epoch_ops(),
            downstream_kbps: self.last_down_kbps,
            zones,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct LocalAuthEntityMeta {
    controller_peer: Option<PeerId>,
    controller_local: Option<EntityId>,
    player_index: u8,
    possession_seq: u32,
    lease_epoch: AuthorityLeaseEpoch,
}

/// Authoritative `sag-net-mesh` Worker Node Driver (`TDD-006` Plugin B, `impl NetTopologyDriver`).
///
/// Simulates only entities in its assigned `256m` `WorldCell`s (or `64m` hot-split sub-shards),
/// exchanges `60 Hz` `256m` Boundary Ghost Halos with adjacent workers, and executes `<= 1` tick
/// `AuthorityLeaseEpoch`-fenced handoffs!
pub struct MeshWorkerDriver {
    pub node_id: u16,
    pub total_nodes: u16,
    pub orchestrator: Arc<RwLock<MeshPartitionOrchestrator>>,
    pub net_ids: NetIdMap,
    pub halo: BoundaryGhostHaloBook,
    pub hitbox_ring: HitboxHistoryRing,
    local_auth: BTreeMap<NetEntityId, LocalAuthEntityMeta>,
    persistence: Option<Arc<dyn WorldPersistenceBackend>>,
    next_handoff_seq: u64,
    handoffs_emitted: u64,
    handoffs_promoted: u64,
    max_promoted_handoff_ticks: u32,
    cross_border_hits_confirmed: u64,
    rejected_stale_handoffs: u64,
    sent_worker_register: bool,
    primary_cell: [i32; 3],
    simulated_extra_cpu_ms: f32,
}

impl MeshWorkerDriver {
    pub fn new(
        node_id: u16,
        total_nodes: u16,
        orchestrator: Arc<RwLock<MeshPartitionOrchestrator>>,
    ) -> Self {
        let primary = [node_id as i32, 0, 0];
        Self {
            node_id,
            total_nodes: total_nodes.max(1),
            orchestrator,
            net_ids: NetIdMap::new(),
            halo: BoundaryGhostHaloBook::new(),
            hitbox_ring: HitboxHistoryRing::new(60.0),
            local_auth: BTreeMap::new(),
            persistence: None,
            next_handoff_seq: 1,
            handoffs_emitted: 0,
            handoffs_promoted: 0,
            max_promoted_handoff_ticks: 0,
            cross_border_hits_confirmed: 0,
            rejected_stale_handoffs: 0,
            sent_worker_register: false,
            primary_cell: primary,
            simulated_extra_cpu_ms: 0.0,
        }
    }

    pub fn with_persistence(mut self, backend: Arc<dyn WorldPersistenceBackend>) -> Self {
        self.persistence = Some(backend);
        self
    }

    pub fn set_simulated_extra_cpu_ms(&mut self, extra_ms: f32) {
        self.simulated_extra_cpu_ms = extra_ms.max(0.0);
    }

    #[inline]
    pub fn authoritative_entity_count(&self) -> usize {
        self.local_auth.len()
    }

    #[inline]
    pub const fn handoffs_emitted(&self) -> u64 {
        self.handoffs_emitted
    }

    #[inline]
    pub const fn handoffs_promoted(&self) -> u64 {
        self.handoffs_promoted
    }

    #[inline]
    pub const fn max_promoted_handoff_ticks(&self) -> u32 {
        self.max_promoted_handoff_ticks
    }

    #[inline]
    pub const fn cross_border_hits_confirmed(&self) -> u64 {
        self.cross_border_hits_confirmed
    }

    #[inline]
    pub const fn rejected_stale_handoffs(&self) -> u64 {
        self.rejected_stale_handoffs
    }

    /// Returns all `NetEntityId`s currently authoritative on this mesh worker.
    pub fn net_ids_authoritative_snapshot(&self) -> Vec<NetEntityId> {
        self.local_auth.keys().copied().collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_or_promote_local_entity(
        &mut self,
        net_id: NetEntityId,
        tf: &CellRelativeTransform,
        health: Health,
        dash: DashState,
        controller_peer: Option<PeerId>,
        player_index: u8,
        possession_seq: u32,
        lease_epoch: AuthorityLeaseEpoch,
        is_pawn: bool,
        world: &mut World,
    ) -> EntityId {
        let _ = self.halo.promote_remove(net_id);
        let pawn_local = if let Some(existing) = self.net_ids.to_local(net_id) {
            if world.is_alive(existing) {
                existing
            } else {
                world.spawn_in_partition(1, FLAG_REPLICATED)
            }
        } else {
            world.spawn_in_partition(1, FLAG_REPLICATED)
        };

        let _ = world.set_local_transform(pawn_local, tf.to_local_transform(Vec3::ONE));
        let _ = world.set_velocity(pawn_local, Velocity::linear(tf.linear_vel));
        let _ = world.set_health(pawn_local, health);
        let _ = world.set_dash_state(pawn_local, dash);
        if is_pawn {
            let p = Pawn {
                grounded: u8::from(tf.to_flat_vec3().y <= 1.05),
                ..Pawn::default()
            };
            let _ = world.set_pawn(pawn_local, p);
            let _ = world.set_pawn_input(
                pawn_local,
                PawnInputState {
                    possession_seq,
                    ..PawnInputState::default()
                },
            );
        }
        self.net_ids.bind(pawn_local, net_id);

        let ctrl_local = if controller_peer.is_some() {
            let c = world.spawn_in_partition(1, FLAG_REPLICATED);
            let _ = world.set_player_controller(
                c,
                PlayerController {
                    player_index,
                    possessed_pawn: pawn_local,
                    possession_seq,
                    ..PlayerController::default()
                },
            );
            let _ = world.possess(c, pawn_local);
            // Preserve exact `possession_seq` across server borders (`0` client input sequence break!)
            if let Some(pc_mut) = world.get_player_controller_mut(c) {
                pc_mut.possession_seq = possession_seq;
            }
            if let Some(p_mut) = world.get_pawn_mut(pawn_local) {
                p_mut.possession_seq = possession_seq;
            }
            Some(c)
        } else {
            None
        };

        self.local_auth.insert(
            net_id,
            LocalAuthEntityMeta {
                controller_peer,
                controller_local: ctrl_local,
                player_index,
                possession_seq,
                lease_epoch,
            },
        );
        pawn_local
    }

    fn ingest_stage1_inner(
        &mut self,
        world: &mut World,
        physics: Option<&PhysicsWorld>,
        transport: &mut dyn NetTransport,
    ) {
        let tick = world.tick() as u32;
        if !self.sent_worker_register {
            let reg = MeshClusterMessage::WorkerRegister {
                node_id: self.node_id,
                total_nodes: self.total_nodes,
            };
            if let Ok(bytes) = reg.encode_bytes() {
                if transport
                    .send_packet(
                        PeerId::SERVER,
                        CH_RELIABLE_ORDERED,
                        FLAG_MESH_INTERNAL,
                        &bytes,
                    )
                    .is_ok()
                {
                    self.sent_worker_register = true;
                }
            }
        }
        let mut events = Vec::new();
        transport.poll_events(&mut events);

        let mut latest_inputs: BTreeMap<u8, InputFrame> = BTreeMap::new();
        let mut incoming_halos: Vec<MeshHaloFrame> = Vec::new();

        for ev in events {
            let TransportEvent::Packet { payload, .. } = ev else {
                continue;
            };
            let Ok(msg) = MeshClusterMessage::decode_bytes(&payload) else {
                continue;
            };
            match msg {
                MeshClusterMessage::GatewaySpawnPlayer {
                    assigned_peer,
                    player_index,
                    pawn_net_id,
                    possession_seq,
                    spawn_transform,
                    lease_epoch,
                    ..
                } => {
                    let _ = self.spawn_or_promote_local_entity(
                        pawn_net_id,
                        &spawn_transform,
                        Health::new(100.0),
                        DashState::default(),
                        Some(assigned_peer),
                        player_index,
                        possession_seq,
                        lease_epoch,
                        true,
                        world,
                    );
                }
                MeshClusterMessage::Handoff(bundle) => {
                    if bundle.to_node != self.node_id {
                        continue;
                    }
                    // Fencing guard: reject stale `AuthorityLeaseEpoch` handoff bundles!
                    let current_zone_ep = self
                        .orchestrator
                        .write()
                        .owner_and_epoch_of_zone(bundle.target_zone)
                        .1;
                    if bundle.lease_epoch < current_zone_ep
                        && self
                            .local_auth
                            .get(&bundle.net_id)
                            .is_some_and(|m| bundle.lease_epoch <= m.lease_epoch)
                    {
                        self.rejected_stale_handoffs += 1;
                        continue;
                    }
                    let _ = self.spawn_or_promote_local_entity(
                        bundle.net_id,
                        &bundle.transform,
                        bundle.health,
                        bundle.dash,
                        bundle.controller_peer,
                        bundle.player_index,
                        bundle.possession_seq,
                        bundle.lease_epoch,
                        bundle.is_pawn,
                        world,
                    );
                    let next_sim_tick = tick.saturating_add(1);
                    let promoted_ticks = next_sim_tick.saturating_sub(bundle.initiated_tick);
                    self.max_promoted_handoff_ticks =
                        self.max_promoted_handoff_ticks.max(promoted_ticks);
                    self.handoffs_promoted += 1;
                }
                MeshClusterMessage::GatewayRoutedInput {
                    player_index,
                    pawn_net_id,
                    frames,
                    ..
                } => {
                    if !self.local_auth.contains_key(&pawn_net_id) {
                        continue;
                    }
                    if let Some(&last_frame) = frames.last() {
                        latest_inputs.insert(player_index, last_frame);
                        if (last_frame.action_bits & ACTION_FIRE) != 0 {
                            if let Some(local_e) = self.net_ids.to_local(pawn_net_id) {
                                let eye = world.get_local_transform(local_e).map_or(
                                    Vec3::new(0.0, 1.4, 0.0),
                                    |t| t.position + Vec3::new(0.0, 1.4, 0.0),
                                );
                                let yaw_rad = (last_frame.aim_yaw_u16 as f32 / 65535.0)
                                    * core::f32::consts::TAU;
                                let pitch_rad = (last_frame.aim_pitch_i16 as f32 / 32767.0)
                                    .clamp(-1.0, 1.0)
                                    * core::f32::consts::FRAC_PI_2;
                                let (sy, cy) = sag_kernel::math::sin_cos_f32(yaw_rad);
                                let (sp, cp) = sag_kernel::math::sin_cos_f32(pitch_rad);
                                let aim_dir = Vec3::new(sy * cp, sp, cy * cp);

                                // Validate against BOTH local + `256m` Ghost Halo merged `HitboxHistoryRing`!
                                if let HitValidationResult::Confirmed { .. } =
                                    self.hitbox_ring.validate_subtick_raycast(
                                        pawn_net_id,
                                        eye,
                                        aim_dir,
                                        150.0,
                                        tick,
                                        last_frame.interp_server_tick,
                                        0.5,
                                        physics,
                                    )
                                {
                                    self.cross_border_hits_confirmed += 1;
                                } else {
                                    // If shooting across border into neighbor cell, emit cross-border projectile ticket!
                                    let tip_pos = eye + aim_dir * 40.0;
                                    let tip_wp = WorldPos::from_vec3(tip_pos);
                                    let target_node =
                                        default_owner_for_cell(tip_wp.cell, self.total_nodes);
                                    if target_node != self.node_id {
                                        let ep = self
                                            .local_auth
                                            .get(&pawn_net_id)
                                            .map_or(1, |m| m.lease_epoch);
                                        let _ = self.halo.queue_cross_border_projectile(
                                            self.node_id,
                                            target_node,
                                            ep,
                                            pawn_net_id,
                                            tick,
                                            eye,
                                            aim_dir,
                                            150.0,
                                            25.0,
                                            last_frame.interp_server_tick,
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                MeshClusterMessage::Halo(halo_frame) => {
                    incoming_halos.push(halo_frame);
                }
                MeshClusterMessage::HotSplitLeaseUpdate {
                    cell,
                    is_hot_split,
                    lease_epoch,
                } => {
                    self.orchestrator
                        .write()
                        .apply_remote_hot_split_lease(cell, is_hot_split, lease_epoch);
                }
                _ => {}
            }
        }

        let auth_set: BTreeSet<NetEntityId> = self.local_auth.keys().copied().collect();
        for hf in incoming_halos {
            let tickets = self.halo.ingest_halo_frame(
                self.node_id,
                tick,
                &auth_set,
                hf,
                &mut self.hitbox_ring,
            );
            for ticket in tickets {
                if ticket.is_hitscan {
                    if let HitValidationResult::Confirmed { target, .. } =
                        self.hitbox_ring.validate_subtick_raycast(
                            ticket.shooter_net_id,
                            ticket.origin,
                            ticket.velocity_or_dir,
                            ticket.max_range_m,
                            tick,
                            ticket.client_interp_tick,
                            0.5,
                            physics,
                        )
                    {
                        self.cross_border_hits_confirmed += 1;
                        if let Some(target_local) = self.net_ids.to_local(target) {
                            if let Some(hp) = world.get_health_mut(target_local) {
                                hp.current = (hp.current - ticket.damage).max(0.0);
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
    }

    /// Evaluates post-physics entity positions against `MeshPartitionOrchestrator` (`8.0 m` hysteresis +
    /// `64m` hot-cell octant splits), immediately demoting any entity whose owner changed to `to_node`
    /// and emitting `AuthorityHandoffBundle` + `CommitRouteSwitch` in **`<= 1` tick**!
    pub fn evaluate_and_emit_border_handoffs(
        &mut self,
        world: &mut World,
        transport: &mut dyn NetTransport,
    ) {
        let tick = world.tick() as u32;
        let auth_keys: Vec<NetEntityId> = self.local_auth.keys().copied().collect();
        let mut to_demote: Vec<(NetEntityId, u16, AuthorityLeaseEpoch, crate::partition::MeshZoneKey)> =
            Vec::new();

        for nid in auth_keys {
            let Some(local_e) = self.net_ids.to_local(nid) else {
                continue;
            };
            let Some(lt) = world.get_local_transform(local_e).copied() else {
                continue;
            };
            let (owner_node, ep, zone_key, _changed) = self
                .orchestrator
                .write()
                .resolve_entity_authority(nid, lt.position);

            if owner_node != self.node_id {
                let fenced_ep = if ep <= self.local_auth.get(&nid).map_or(1, |m| m.lease_epoch) {
                    self.orchestrator.write().allocate_next_epoch()
                } else {
                    ep
                };
                to_demote.push((nid, owner_node, fenced_ep, zone_key));
            } else if let Some(meta) = self.local_auth.get_mut(&nid) {
                meta.lease_epoch = meta.lease_epoch.max(ep);
                self.primary_cell = zone_key.cell;
            }
        }

        for (nid, to_node, lease_epoch, target_zone) in to_demote {
            let Some(meta) = self.local_auth.remove(&nid) else {
                continue;
            };
            let Some(local_e) = self.net_ids.unbind_net(nid) else {
                continue;
            };
            let lt = world
                .get_local_transform(local_e)
                .copied()
                .unwrap_or_default();
            let vel = world.get_velocity(local_e).map_or(Vec3::ZERO, |v| v.linear);
            let hp = world
                .get_health(local_e)
                .copied()
                .unwrap_or(Health::new(100.0));
            let dash = world
                .get_dash_state(local_e)
                .copied()
                .unwrap_or_default();
            let is_pawn = world.get_pawn(local_e).is_some();

            // Despawn authoritative ECS entity & controller on `from_node` and insert into Ghost Halo!
            if let Some(ctrl_e) = meta.controller_local {
                let _ = world.despawn(ctrl_e);
            }
            let _ = world.despawn(local_e);

            let tf = CellRelativeTransform::from_world_transform(lt.position, lt.rotation, vel, 0);
            self.halo.insert_demoted_proxy(MeshHaloProxy {
                net_id: nid,
                source_node: to_node,
                lease_epoch,
                server_tick: tick,
                transform: tf,
                half_extents: Vec3::new(0.42, 0.92, 0.42),
                health_q8: 255,
                is_kinematic_collider: true,
                is_pawn,
            });

            self.next_handoff_seq += 1;
            let handoff_id = ((self.node_id as u64) << 48) | self.next_handoff_seq;

            let bundle = AuthorityHandoffBundle {
                handoff_id,
                net_id: nid,
                from_node: self.node_id,
                to_node,
                target_zone,
                lease_epoch,
                initiated_tick: tick,
                transform: tf,
                health: hp,
                dash,
                controller_peer: meta.controller_peer,
                player_index: meta.player_index,
                possession_seq: meta.possession_seq,
                is_pawn,
            };
            if let Ok(h_bytes) = MeshClusterMessage::Handoff(bundle).encode_bytes() {
                if transport
                    .send_packet(
                        worker_peer_id(to_node),
                        CH_RELIABLE_ORDERED,
                        FLAG_MESH_INTERNAL,
                        &h_bytes,
                    )
                    .is_err()
                {
                    // Hub-and-spoke multi-process cluster fallback: relay through `sag-gateway`!
                    let _ = transport.send_packet(
                        PeerId::SERVER,
                        CH_RELIABLE_ORDERED,
                        FLAG_MESH_INTERNAL,
                        &h_bytes,
                    );
                }
            }

            let sw = CommitRouteSwitch {
                handoff_id,
                net_id: nid,
                controller_peer: meta.controller_peer,
                old_owner_node: self.node_id,
                new_owner_node: to_node,
                lease_epoch,
                initiated_tick: tick,
            };
            if let Ok(sw_bytes) = MeshClusterMessage::RouteSwitch(sw).encode_bytes() {
                let _ = transport.send_packet(
                    PeerId::SERVER,
                    CH_RELIABLE_ORDERED,
                    FLAG_MESH_INTERNAL,
                    &sw_bytes,
                );
            }
            self.handoffs_emitted += 1;
        }
    }
}

impl NetTopologyDriver for MeshWorkerDriver {
    fn ingest_stage1(&mut self, world_inst: &mut WorldInstance, transport: &mut dyn NetTransport) {
        world_inst.world.with_world_and_physics(|w, phys| {
            self.ingest_stage1_inner(w, Some(phys), transport);
        });
    }

    fn post_sim_handoffs(
        &mut self,
        world_inst: &mut WorldInstance,
        transport: &mut dyn NetTransport,
    ) {
        self.evaluate_and_emit_border_handoffs(&mut world_inst.world, transport);
    }

    fn replicate_stage7(
        &mut self,
        world_inst: &WorldInstance,
        _pool: &JobPool,
        transport: &mut dyn NetTransport,
    ) {
        let world = &world_inst.world;
        let tick = world.tick() as u32;

        let mut publishes = Vec::with_capacity(self.local_auth.len());
        let mut halo_proxies = Vec::with_capacity(self.local_auth.len());
        let mut hitboxes = Vec::with_capacity(self.local_auth.len());

        for (&nid, meta) in &self.local_auth {
            let Some(local_e) = self.net_ids.to_local(nid) else {
                continue;
            };
            let Some(lt) = world.get_local_transform(local_e) else {
                continue;
            };
            let vel = world.get_velocity(local_e);
            let hp = world.get_health(local_e);
            let dash = world.get_dash_state(local_e);
            let is_pawn = world.get_pawn(local_e).is_some();

            let rec = QuantizedEntityRecord::from_ecs(nid, lt, vel, hp, dash, 0, tick);
            if is_pawn {
                hitboxes.push(HistoricalHitbox::capsule(
                    nid,
                    tick,
                    lt.position,
                    0.42,
                    0.50,
                    lt.rotation,
                    0,
                    dash.is_some_and(|d| d.active_timer > 0.05),
                ));
            }
            halo_proxies.push(MeshHaloProxy {
                net_id: nid,
                source_node: self.node_id,
                lease_epoch: meta.lease_epoch,
                server_tick: tick,
                transform: rec.transform,
                half_extents: Vec3::new(0.42, 0.92, 0.42),
                health_q8: rec.health_q8,
                is_kinematic_collider: true,
                is_pawn,
            });
            publishes.push(WorkerEpochEntityPublish {
                record: rec,
                lease_epoch: meta.lease_epoch,
            });
        }

        self.hitbox_ring.record_tick(tick, hitboxes.iter().copied());

        // 1. Broadcast `60 Hz` `256m` Boundary Ghost Halo to neighboring mesh workers!
        let outbound_tickets = self.halo.drain_outbound_tickets();
        if (!halo_proxies.is_empty() || !outbound_tickets.is_empty()) && self.total_nodes > 1 {
            let halo_msg = MeshClusterMessage::Halo(MeshHaloFrame {
                source_node: self.node_id,
                server_tick: tick,
                proxies: halo_proxies,
                hitbox_slice: hitboxes,
                projectile_tickets: outbound_tickets,
            });
            if let Ok(bytes) = halo_msg.encode_bytes() {
                let ch = if bytes.len() <= sag_net::MAX_DATAGRAM_PAYLOAD_BYTES {
                    CH_UNRELIABLE
                } else {
                    CH_BULK_COMPRESSED
                };
                let mut any_direct_failed = false;
                for peer_node in 0..self.total_nodes {
                    if peer_node != self.node_id
                        && transport
                            .send_packet(worker_peer_id(peer_node), ch, FLAG_MESH_INTERNAL, &bytes)
                            .is_err()
                    {
                        any_direct_failed = true;
                    }
                }
                if any_direct_failed {
                    let _ = transport.send_packet(PeerId::SERVER, ch, FLAG_MESH_INTERNAL, &bytes);
                }
            }
        }

        // 2. Publish fenced authoritative state batch to `MeshGatewayRouter` (`PeerId::SERVER`)!
        let est_cpu_ms =
            0.15 + (publishes.len() as f32) * 0.12 + self.simulated_extra_cpu_ms;
        let batch_msg = MeshClusterMessage::WorkerStateBatch {
            source_node: self.node_id,
            server_tick: tick,
            entity_count: publishes.len() as u32,
            halo_proxy_count: self.halo.proxy_count() as u32,
            cell_cpu_ms: est_cpu_ms,
            primary_cell: self.primary_cell,
            max_worker_handoff_ticks: self.max_promoted_handoff_ticks,
            entities: publishes.clone(),
        };
        if let Ok(bytes) = batch_msg.encode_bytes() {
            let ch = if bytes.len() <= sag_net::MAX_DATAGRAM_PAYLOAD_BYTES {
                CH_UNRELIABLE
            } else {
                CH_BULK_COMPRESSED
            };
            let _ = transport.send_packet(PeerId::SERVER, ch, FLAG_MESH_INTERNAL, &bytes);
        }
        let _ = transport.flush();

        // 3. Fenced `WorldPersistenceBackend` append (`AuthorityLeaseEpoch` split-brain protection!)
        if let Some(ref wal) = self.persistence {
            if tick > 0 && tick.is_multiple_of(60) && !publishes.is_empty() {
                let max_ep = publishes
                    .iter()
                    .map(|p| p.lease_epoch)
                    .max()
                    .unwrap_or(1);
                let deltas: Vec<CellMutationRecord> = publishes
                    .iter()
                    .take(32)
                    .map(|p| CellMutationRecord {
                        level_id: "mesh_world".into(),
                        cell: p.record.transform.cell,
                        kind: CellMutationKind::UpsertEntity {
                            entity_raw: p.record.net_id.0,
                            local_pos: p.record.transform.local_pos.to_array(),
                            payload_ron: format!("node:{},ep:{}", self.node_id, p.lease_epoch),
                        },
                    })
                    .collect();
                let _ = wal.append_cell_deltas(max_ep, tick as u64, &deltas);
            }
        }
    }

    fn authority_epoch(&self, cell: [i32; 3]) -> AuthorityLeaseEpoch {
        self.orchestrator.read().authority_epoch_for_cell(cell)
    }

    fn telemetry(&self) -> TopologyTelemetry {
        TopologyTelemetry {
            topology_name: format!("sag-net-mesh-worker-{}", self.node_id),
            connected_peers: self.local_auth.len(),
            replicated_entities: self.local_auth.len() + self.halo.proxy_count(),
            dormant_entities: 0,
            downstream_kbps_per_client: 0.0,
            upstream_kbps_per_client: 0.0,
            peak_downstream_kbps: 0.0,
            avg_rtt_ms: 0.0,
            loss_rate: 0.0,
            misprediction_replays: 0,
            possession_swaps_completed: self.handoffs_promoted,
        }
    }
}

/// Client-side driver connecting to `sag-gateway` (`1` persistent session across all server borders,
/// `0` socket reconnects, `0` `NetEntityId` churn!).
pub struct MeshClientDriver {
    pub connected_peer: Option<PeerId>,
    pub rejected_reason: Option<DisconnectReason>,
    handshake_sent_hello: bool,
    pub schema_hash: u64,
    pub config_hash: u64,
    pub player_name: String,
    pub net_ids: NetIdMap,
    pub prediction: PredictionIsland,
    pub smoothing: VisualSmoothingTable,
    pub interp: InterpolationBuffer,
    baseline_cache: BTreeMap<(u32, u32), QuantizedEntityRecord>,
    pub latest_replicated: BTreeMap<NetEntityId, QuantizedEntityRecord>,
    pub possessed_net_id: Option<NetEntityId>,
    pub net_id_churn_events: u64,
    pub socket_reconnect_count: u64,
    recent_inputs: Vec<InputFrame>,
    queued_input: Option<InputFrame>,
    latest_server_tick: u32,
    ppm_adjust: i32,
}

impl MeshClientDriver {
    pub fn new(schema_hash: u64, config_hash: u64, player_name: impl Into<String>) -> Self {
        Self {
            connected_peer: None,
            rejected_reason: None,
            handshake_sent_hello: false,
            schema_hash,
            config_hash,
            player_name: player_name.into(),
            net_ids: NetIdMap::new(),
            prediction: PredictionIsland::new(),
            smoothing: VisualSmoothingTable::new(),
            interp: InterpolationBuffer::new(),
            baseline_cache: BTreeMap::new(),
            latest_replicated: BTreeMap::new(),
            possessed_net_id: None,
            net_id_churn_events: 0,
            socket_reconnect_count: 0,
            recent_inputs: Vec::with_capacity(4),
            queued_input: None,
            latest_server_tick: 0,
            ppm_adjust: 0,
        }
    }

    pub fn queue_local_input(&mut self, mut inp: InputFrame) {
        inp.possession_seq = self.prediction.possession_seq();
        inp.interp_server_tick = self.latest_server_tick.saturating_sub(4);
        self.queued_input = Some(inp);
    }

    fn ensure_local_entity(
        &mut self,
        nid: NetEntityId,
        tf: &CellRelativeTransform,
        world: &mut World,
    ) -> EntityId {
        if let Some(existing) = self.net_ids.to_local(nid) {
            if world.is_alive(existing) {
                return existing;
            }
        }
        let e = world.spawn_in_partition(1, FLAG_REPLICATED);
        let _ = world.set_local_transform(e, tf.to_local_transform(Vec3::ONE));
        let _ = world.set_velocity(e, Velocity::linear(tf.linear_vel));
        let _ = world.set_pawn(e, Pawn::default());
        let _ = world.set_dash_state(e, DashState::default());
        let _ = world.set_health(e, Health::new(100.0));
        self.net_ids.bind(e, nid);
        e
    }
}

impl NetTopologyDriver for MeshClientDriver {
    fn ingest_stage1(&mut self, world_inst: &mut WorldInstance, transport: &mut dyn NetTransport) {
        let world = &mut world_inst.world;
        let client_tick = world.tick() as u32;

        if self.connected_peer.is_none() && self.rejected_reason.is_none() && !self.handshake_sent_hello {
            let nonce = 0x517C_C1B7_2722_0A95_u64 ^ (transport.local_peer().0 as u64);
            let hello = HandshakeMessage::ClientHello {
                client_nonce: nonce,
                protocol_version: 2,
            };
            if let Ok(bytes) = hello.encode_bytes() {
                let _ = transport.send_packet(
                    PeerId::SERVER,
                    CH_RELIABLE_ORDERED,
                    FLAG_HANDSHAKE,
                    &bytes,
                );
                self.handshake_sent_hello = true;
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
                        }
                    }
                    HandshakeMessage::ServerConnectAccept {
                        assigned_peer,
                        ppm_adjust,
                        server_tick,
                        ..
                    } => {
                        if self.connected_peer.is_some() {
                            self.socket_reconnect_count += 1;
                        }
                        self.connected_peer = Some(assigned_peer);
                        self.ppm_adjust = ppm_adjust;
                        self.latest_server_tick = server_tick;
                    }
                    HandshakeMessage::RejectOrDisconnect { reason } => {
                        self.rejected_reason = Some(reason);
                    }
                    _ => {}
                }
                continue;
            }

            if channel == CH_RELIABLE_ORDERED {
                let Ok(ctrl) = ReliableControlMessage::decode_bytes(&payload) else {
                    continue;
                };
                match ctrl {
                    ReliableControlMessage::SpawnEntity {
                        net_id,
                        initial_transform,
                        ..
                    } => {
                        let _ = self.ensure_local_entity(net_id, &initial_transform, world);
                    }
                    ReliableControlMessage::Possession(PossessionEvent::Possess {
                        peer_id,
                        pawn_net_id,
                        possession_seq,
                        ..
                    }) if self.connected_peer == Some(peer_id) => {
                        if let Some(prev_nid) = self.possessed_net_id {
                            if prev_nid != pawn_net_id {
                                self.net_id_churn_events += 1;
                            }
                        }
                        self.possessed_net_id = Some(pawn_net_id);
                        let local_p = self.ensure_local_entity(
                            pawn_net_id,
                            &CellRelativeTransform::default(),
                            world,
                        );
                        self.prediction
                            .bind_root_pawn(Some(local_p), possession_seq, &[]);
                    }
                    _ => {}
                }
            } else if channel == CH_UNRELIABLE || channel == CH_BULK_COMPRESSED {
                let cache_ref = &self.baseline_cache;
                if let Ok(snap) = DeltaSnapshotPacket::decode_against_client_cache(
                    &payload,
                    |base_t, nid| cache_ref.get(&(base_t, nid.slot())).cloned(),
                ) {
                    if snap.server_tick < self.latest_server_tick && self.latest_server_tick != 0 {
                        continue;
                    }
                    self.latest_server_tick = snap.server_tick;
                    self.ppm_adjust = snap.ppm_adjust;
                    let local_possessed = self.prediction.possessed_pawn();

                    for mut rec in snap.records {
                        rec.changed_tick = snap.server_tick;
                        self.baseline_cache
                            .insert((snap.server_tick, rec.net_id.slot()), rec.clone());
                        self.latest_replicated.insert(rec.net_id, rec.clone());

                        let local_e = self.ensure_local_entity(rec.net_id, &rec.transform, world);
                        if Some(local_e) == local_possessed {
                            let _ = self.prediction.reconcile_and_replay(
                                snap.ack_client_input_tick,
                                client_tick,
                                &rec,
                                world,
                                None,
                                &mut self.smoothing,
                                1.0 / 60.0,
                                22.0,
                            );
                        } else {
                            self.interp.push_sample(
                                rec.net_id,
                                RemoteInterpSample {
                                    tick: snap.server_tick,
                                    time_sec: (snap.server_tick as f64) / 60.0,
                                    position: rec.transform.to_flat_vec3(),
                                    velocity: rec.transform.linear_vel,
                                    rotation: rec.transform.rotation,
                                    teleport_count: rec.transform.teleport_count,
                                },
                            );
                            if let Some((ipos, irot)) = self
                                .interp
                                .sample_entity(rec.net_id, (snap.server_tick as f64) / 60.0)
                            {
                                let _ = world.set_local_transform(
                                    local_e,
                                    sag_world::LocalTransform {
                                        position: ipos,
                                        rotation: irot,
                                        scale: Vec3::ONE,
                                    },
                                );
                            }
                        }
                    }
                    if snap.server_tick > 96 {
                        let min_keep = snap.server_tick - 96;
                        self.baseline_cache.retain(|&(t, _), _| t >= min_keep);
                    }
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
        if self.connected_peer.is_none() {
            let _ = transport.flush();
            return;
        }
        let tick = world_inst.world.tick() as u32;
        let inp = self.queued_input.take().unwrap_or(InputFrame {
            tick,
            interp_server_tick: self.latest_server_tick.saturating_sub(4),
            possession_seq: self.prediction.possession_seq(),
            ..InputFrame::default()
        });
        if self.recent_inputs.len() >= 3 {
            self.recent_inputs.remove(0);
        }
        self.recent_inputs.push(inp);
        let bytes = InputBundle::from_recent(&self.recent_inputs).encode_bytes();
        let _ = transport.send_packet(PeerId::SERVER, CH_UNRELIABLE, 0, &bytes);
        let _ = transport.flush();
    }

    fn authority_epoch(&self, _cell: [i32; 3]) -> AuthorityLeaseEpoch {
        1
    }
}
