//! `1-RTT` `possession_seq`-Guarded `Possess`/`Unpossess` Handoffs & Multi-Crew Vehicles
//! (`VehiclePawn` Root + Child Socket `TurretPawn`, `TDD-006` §2, §3, §4, §7 Risk #5).

use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use sag_sdk::InputFrame;
use sag_world::{EntityId, SocketHash, World};
use serde::{Deserialize, Serialize};

use crate::codec::{NetEntityId, NetIdMap};
use crate::packet::{NetError, PeerId};

/// Reliable Ordered (Channel 1) possession replication command (`Server -> Client`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PossessionEvent {
    Possess {
        peer_id: PeerId,
        controller_net_id: NetEntityId,
        pawn_net_id: NetEntityId,
        possession_seq: u32,
        /// `Some((vehicle_net_id, socket, local_offset))` when possessing a child socket `TurretPawn`!
        parent_vehicle_socket: Option<(NetEntityId, SocketHash, [f32; 3])>,
    },
    Unpossess {
        peer_id: PeerId,
        controller_net_id: NetEntityId,
        possession_seq: u32,
        enter_spectator: bool,
    },
    /// Client -> Server explicit acknowledgement of `possession_seq` receipt (`1-RTT` completion tracking).
    ClientPossessionAck {
        peer_id: PeerId,
        possession_seq: u32,
    },
}

impl PossessionEvent {
    pub fn encode_bytes(&self) -> Result<Vec<u8>, NetError> {
        let mut out = vec![0xB2];
        let json = serde_json::to_vec(self).map_err(|e| NetError::Codec(e.to_string()))?;
        out.extend_from_slice(&json);
        Ok(out)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        if bytes.is_empty() || bytes[0] != 0xB2 {
            return Err(NetError::Codec("invalid PossessionEvent tag".into()));
        }
        serde_json::from_slice(&bytes[1..]).map_err(|e| NetError::Codec(e.to_string()))
    }
}

/// Seat definition on a multi-crew vehicle (`VehiclePawn` root driver + child socket `TurretPawn`s).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VehicleSeatDef {
    pub seat_pawn: EntityId,
    pub is_driver_root: bool,
    pub parent_socket: Option<(SocketHash, Vec3)>,
    pub occupant_peer: Option<PeerId>,
}

/// Multi-crew vehicle registry & `1-RTT` deterministic server possession coordinator (`TDD-006` §3, §4, §7 Risk #5).
#[derive(Clone, Debug, Default)]
pub struct ServerPossessionCoordinator {
    peer_controllers: BTreeMap<PeerId, EntityId>,
    vehicle_seats: BTreeMap<EntityId, Vec<VehicleSeatDef>>,
    issued_swaps: u64,
    acked_swaps: u64,
    pending_swaps: BTreeSet<(PeerId, u32)>,
    stale_inputs_discarded: u64,
    peer_acked_seq: BTreeMap<PeerId, u32>,
}

impl ServerPossessionCoordinator {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub const fn issued_swaps(&self) -> u64 {
        self.issued_swaps
    }

    #[inline]
    pub const fn acked_swaps(&self) -> u64 {
        self.acked_swaps
    }

    /// Exact count of issued possession handoffs that have NOT yet been acknowledged by their target peer.
    #[inline]
    pub fn unacked_swaps(&self) -> u64 {
        self.pending_swaps.len() as u64
    }

    #[inline]
    pub const fn stale_inputs_discarded(&self) -> u64 {
        self.stale_inputs_discarded
    }

    pub fn register_peer_controller(&mut self, peer: PeerId, controller: EntityId) {
        self.peer_controllers.insert(peer, controller);
    }

    pub fn controller_of(&self, peer: PeerId) -> Option<EntityId> {
        self.peer_controllers.get(&peer).copied()
    }

    /// Registers a multi-crew vehicle with a driver root `VehiclePawn` and `0..N` child socket `TurretPawn`s!
    pub fn register_multi_crew_vehicle(
        &mut self,
        vehicle_root: EntityId,
        turret_seats: &[(EntityId, SocketHash, Vec3)],
    ) {
        let mut seats = Vec::with_capacity(1 + turret_seats.len());
        seats.push(VehicleSeatDef {
            seat_pawn: vehicle_root,
            is_driver_root: true,
            parent_socket: None,
            occupant_peer: None,
        });
        for &(turret_id, sock, off) in turret_seats {
            seats.push(VehicleSeatDef {
                seat_pawn: turret_id,
                is_driver_root: false,
                parent_socket: Some((sock, off)),
                occupant_peer: None,
            });
        }
        self.vehicle_seats.insert(vehicle_root, seats);
    }

    /// Validates `InputFrame.possession_seq` against the peer's authoritative `PlayerController.possession_seq`
    /// (`TDD-006` §7 Risk #5: discards stale mid-flight inputs across vehicle entry/exit!).
    pub fn validate_input_frame(
        &mut self,
        peer: PeerId,
        input: &InputFrame,
        world: &World,
    ) -> bool {
        let Some(ctrl_id) = self.controller_of(peer) else {
            return false;
        };
        let Some(pc) = world.get_player_controller(ctrl_id) else {
            return false;
        };
        if input.possession_seq != pc.possession_seq {
            self.stale_inputs_discarded += 1;
            return false;
        }
        true
    }

    /// Executes an authoritative `Possess` handoff (`1-RTT`), bumping `possession_seq` monotonically.
    pub fn execute_possess(
        &mut self,
        peer: PeerId,
        target_pawn: EntityId,
        parent_vehicle_socket: Option<(EntityId, SocketHash, Vec3)>,
        world: &mut World,
        net_ids: &mut NetIdMap,
    ) -> Option<PossessionEvent> {
        let ctrl_id = self.controller_of(peer)?;
        if !world.is_alive(ctrl_id) || !world.is_alive(target_pawn) {
            return None;
        }
        // Reject if another controller already possesses `target_pawn`
        if let Some(p) = world.get_pawn(target_pawn) {
            if !p.controller.is_invalid() && p.controller != ctrl_id {
                return None;
            }
        }

        let seq = world.possess(ctrl_id, target_pawn).ok()?;
        if let Some(pc_mut) = world.get_player_controller_mut(ctrl_id) {
            pc_mut.is_spectator = 0;
        }

        // Update vehicle seat occupancy atomically after `world.possess` succeeds!
        for seats in self.vehicle_seats.values_mut() {
            for s in seats.iter_mut() {
                if s.seat_pawn == target_pawn {
                    s.occupant_peer = Some(peer);
                } else if s.occupant_peer == Some(peer) {
                    s.occupant_peer = None;
                }
            }
        }

        let ctrl_net = net_ids.allocate_server_id(ctrl_id, 1);
        let pawn_net = net_ids.allocate_server_id(target_pawn, 2);
        let wire_parent = parent_vehicle_socket.map(|(vid, sock, off)| {
            let v_net = net_ids.allocate_server_id(vid, 3);
            (v_net, sock, off.to_array())
        });

        self.issued_swaps += 1;
        self.pending_swaps.insert((peer, seq));
        Some(PossessionEvent::Possess {
            peer_id: peer,
            controller_net_id: ctrl_net,
            pawn_net_id: pawn_net,
            possession_seq: seq,
            parent_vehicle_socket: wire_parent,
        })
    }

    /// Resolves contested vehicle seat entry requests deterministically in canonical `PeerId` order (`TDD-006` §4).
    pub fn resolve_contested_vehicle_entries(
        &mut self,
        requests: &[(PeerId, EntityId)],
        world: &mut World,
        net_ids: &mut NetIdMap,
    ) -> Vec<PossessionEvent> {
        let mut sorted: Vec<(PeerId, EntityId)> = requests.to_vec();
        sorted.sort_by_key(|&(peer, veh)| (peer, veh));

        let mut events = Vec::new();
        for (peer, vehicle_root) in sorted {
            let Some(ctrl_id) = self.controller_of(peer) else {
                continue;
            };
            let chosen_seat = {
                let Some(seats) = self.vehicle_seats.get(&vehicle_root) else {
                    continue;
                };
                if seats.iter().any(|s| s.occupant_peer == Some(peer)) {
                    continue;
                }
                let Some(empty) = seats.iter().find(|s| {
                    s.occupant_peer.is_none()
                        && world
                            .get_pawn(s.seat_pawn)
                            .is_none_or(|p| p.controller.is_invalid() || p.controller == ctrl_id)
                }) else {
                    continue;
                };
                (empty.seat_pawn, empty.parent_socket)
            };

            let parent_spec = chosen_seat
                .1
                .map(|(sock, off)| (vehicle_root, sock, off));
            if let Some(ev) =
                self.execute_possess(peer, chosen_seat.0, parent_spec, world, net_ids)
            {
                events.push(ev);
            }
        }
        events
    }

    /// Executes an authoritative `Unpossess` (including mid-flight pawn destruction fallback to `Spectator`!).
    pub fn execute_unpossess(
        &mut self,
        peer: PeerId,
        enter_spectator: bool,
        world: &mut World,
        net_ids: &mut NetIdMap,
    ) -> Option<PossessionEvent> {
        let ctrl_id = self.controller_of(peer)?;
        if !world.is_alive(ctrl_id) {
            return None;
        }
        for seats in self.vehicle_seats.values_mut() {
            for s in seats.iter_mut() {
                if s.occupant_peer == Some(peer) {
                    s.occupant_peer = None;
                }
            }
        }
        let _ = world.unpossess(ctrl_id).ok()?;
        let seq = if let Some(pc_mut) = world.get_player_controller_mut(ctrl_id) {
            pc_mut.is_spectator = u8::from(enter_spectator);
            pc_mut.possession_seq
        } else {
            1
        };
        let ctrl_net = net_ids.allocate_server_id(ctrl_id, 1);
        self.issued_swaps += 1;
        self.pending_swaps.insert((peer, seq));
        Some(PossessionEvent::Unpossess {
            peer_id: peer,
            controller_net_id: ctrl_net,
            possession_seq: seq,
            enter_spectator,
        })
    }

    /// Records a client's 1-to-1 acknowledgement of `possession_seq` (never double-counting multi-step `World::possess` increments!).
    pub fn record_client_ack(&mut self, peer: PeerId, ack_seq: u32) {
        if self.pending_swaps.remove(&(peer, ack_seq)) {
            self.acked_swaps += 1;
        }
        let prev = self.peer_acked_seq.get(&peer).copied().unwrap_or(0);
        if ack_seq > prev {
            self.peer_acked_seq.insert(peer, ack_seq);
        }
    }
}
