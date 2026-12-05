//! Opt-In `2–8p` `DeterministicLockstepDriver` (Peer/Relay `InputFrame` Exchange +
//! Full-World CoW `WorldSnapshot` Rollback & BLAKE3 State-Hash Desync Audit, `TDD-006` §1, §2, §4).

use std::collections::BTreeMap;

use sag_kernel::JobPool;
use sag_net::{
    NetError, NetTopologyDriver, NetTransport, PeerId, TransportEvent, CH_RELIABLE_ORDERED,
    CH_UNRELIABLE,
};
use sag_sdk::InputFrame;
use sag_world::{AuthorityLeaseEpoch, World, WorldInstance};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// Maximum supported peers in full-world deterministic lockstep (`2..=8`, `TDD-006` §1, §4).
pub const MAX_LOCKSTEP_PEERS: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LockstepPacket {
    InputExchange {
        player_idx: u8,
        frames: SmallVec<[InputFrame; 4]>,
    },
    StateHashAudit {
        tick: u32,
        state_hash_u64: u64,
    },
}

impl LockstepPacket {
    pub fn encode_bytes(&self) -> Result<Vec<u8>, NetError> {
        serde_json::to_vec(self).map_err(|e| NetError::Codec(e.to_string()))
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        serde_json::from_slice(bytes).map_err(|e| NetError::Codec(e.to_string()))
    }
}

/// Opt-in `2–8p` peer/relay full-world CoW rollback lockstep driver (`TDD-006` §1, §2, §4).
pub struct DeterministicLockstepDriver {
    pub local_player_idx: u8,
    pub peer_targets: Vec<PeerId>,
    pub player_count: u8,
    authoritative_inputs: BTreeMap<(u32, u8), InputFrame>,
    predicted_inputs: BTreeMap<(u32, u8), InputFrame>,
    remote_hash_audits: BTreeMap<(u32, PeerId), u64>,
    local_hashes: BTreeMap<u32, u64>,
    queued_local: Option<InputFrame>,
    recent_local: SmallVec<[InputFrame; 4]>,
    pub rollbacks_executed: u64,
    pub desync_count: u64,
    pub gravity_mag: f32,
}

impl DeterministicLockstepDriver {
    pub fn new(local_player_idx: u8, player_count: u8, peer_targets: Vec<PeerId>) -> Self {
        Self {
            local_player_idx,
            peer_targets,
            player_count: player_count.clamp(1, MAX_LOCKSTEP_PEERS as u8),
            authoritative_inputs: BTreeMap::new(),
            predicted_inputs: BTreeMap::new(),
            remote_hash_audits: BTreeMap::new(),
            local_hashes: BTreeMap::new(),
            queued_local: None,
            recent_local: SmallVec::new(),
            rollbacks_executed: 0,
            desync_count: 0,
            gravity_mag: 22.0,
        }
    }

    pub fn queue_local_input(&mut self, input: InputFrame) {
        self.queued_local = Some(input);
    }

    fn resolve_inputs_for_tick(&mut self, tick: u32) -> Vec<(u8, InputFrame)> {
        let mut out = Vec::with_capacity(self.player_count as usize);
        for p in 0..self.player_count {
            if let Some(&auth) = self.authoritative_inputs.get(&(tick, p)) {
                out.push((p, auth));
            } else {
                // Repeat previous tick's known/predicted input during latency window
                let prev = tick
                    .checked_sub(1)
                    .and_then(|pt| {
                        self.authoritative_inputs
                            .get(&(pt, p))
                            .or_else(|| self.predicted_inputs.get(&(pt, p)))
                            .copied()
                    })
                    .unwrap_or_default();
                let pred = InputFrame { tick, ..prev };
                self.predicted_inputs.insert((tick, p), pred);
                out.push((p, pred));
            }
        }
        out
    }

    /// Steps one deterministic lockstep tick (committing a full-world CoW `WorldSnapshot` for rollback!).
    pub fn step_lockstep_world(&mut self, world: &mut World, dt: f32) {
        let next_tick = (world.tick() + 1) as u32;
        if let Some(mut local_inp) = self.queued_local.take() {
            local_inp.tick = next_tick;
            self.authoritative_inputs
                .insert((next_tick, self.local_player_idx), local_inp);
            if self.recent_local.len() >= 4 {
                self.recent_local.remove(0);
            }
            self.recent_local.push(local_inp);
        } else {
            let idle = InputFrame {
                tick: next_tick,
                ..InputFrame::default()
            };
            self.authoritative_inputs
                .insert((next_tick, self.local_player_idx), idle);
            if self.recent_local.len() >= 4 {
                self.recent_local.remove(0);
            }
            self.recent_local.push(idle);
        }

        world.advance_tick();
        let inputs = self.resolve_inputs_for_tick(next_tick);
        world.route_controller_inputs(&inputs);
        world.step_kcc_pawns(dt, self.gravity_mag);
        world.step_physics(dt);
        world.sync_hierarchy();
        let snap = world.commit_snapshot();

        if next_tick.is_multiple_of(15) {
            let h64 = u64::from_le_bytes(snap.state_hash[..8].try_into().unwrap_or([0; 8]));
            self.local_hashes.insert(next_tick, h64);
        }
    }
}

impl NetTopologyDriver for DeterministicLockstepDriver {
    fn ingest_stage1(&mut self, world_inst: &mut WorldInstance, transport: &mut dyn NetTransport) {
        let world = &mut world_inst.world;
        let head_tick = world.tick() as u32;

        let mut events = Vec::new();
        transport.poll_events(&mut events);
        let mut earliest_mispredicted_tick: Option<u32> = None;

        for ev in events {
            let TransportEvent::Packet { from, payload, .. } = ev else {
                continue;
            };
            let Ok(pkt) = LockstepPacket::decode_bytes(&payload) else {
                continue;
            };
            match pkt {
                LockstepPacket::InputExchange { player_idx, frames } => {
                    for f in frames {
                        if self.authoritative_inputs.contains_key(&(f.tick, player_idx)) {
                            continue;
                        }
                        self.authoritative_inputs.insert((f.tick, player_idx), f);
                        if f.tick <= head_tick {
                            let predicted = self
                                .predicted_inputs
                                .get(&(f.tick, player_idx))
                                .copied()
                                .unwrap_or(InputFrame {
                                    tick: f.tick,
                                    ..InputFrame::default()
                                });
                            if predicted != f {
                                earliest_mispredicted_tick = Some(
                                    earliest_mispredicted_tick.map_or(f.tick, |e| e.min(f.tick)),
                                );
                            }
                        }
                    }
                }
                LockstepPacket::StateHashAudit {
                    tick,
                    state_hash_u64,
                } => {
                    self.remote_hash_audits.insert((tick, from), state_hash_u64);
                }
            }
        }

        // Full-World CoW `WorldSnapshot` Rollback & Deterministic Replay (`TDD-006` §1, §2, §4)!
        if let Some(mis_tick) = earliest_mispredicted_tick {
            let restore_target = mis_tick.saturating_sub(1) as u64;
            if world.restore_snapshot(restore_target).is_ok() {
                self.rollbacks_executed += 1;
                for t in mis_tick..=head_tick {
                    world.advance_tick();
                    let inputs = self.resolve_inputs_for_tick(t);
                    world.route_controller_inputs(&inputs);
                    world.step_kcc_pawns(1.0 / 60.0, self.gravity_mag);
                    world.step_physics(1.0 / 60.0);
                    world.sync_hierarchy();
                    let snap = world.commit_snapshot();
                    if t.is_multiple_of(15) {
                        let h64 =
                            u64::from_le_bytes(snap.state_hash[..8].try_into().unwrap_or([0; 8]));
                        self.local_hashes.insert(t, h64);
                    }
                }
            }
        }

        // Cross-check confirmed all-authoritative audit ticks for desyncs!
        let confirmed_horizon = head_tick.saturating_sub(16);
        let check_keys: Vec<(u32, PeerId)> = self
            .remote_hash_audits
            .keys()
            .copied()
            .filter(|&(t, _)| t <= confirmed_horizon)
            .collect();
        for key in check_keys {
            if let Some(remote_h) = self.remote_hash_audits.remove(&key) {
                let all_inputs_present = (0..self.player_count)
                    .all(|p| self.authoritative_inputs.contains_key(&(key.0, p)));
                if all_inputs_present {
                    if let Some(&local_h) = self.local_hashes.get(&key.0) {
                        if local_h != remote_h {
                            self.desync_count += 1;
                        }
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
        let tick = world_inst.world.tick() as u32;
        if !self.recent_local.is_empty() {
            let pkt = LockstepPacket::InputExchange {
                player_idx: self.local_player_idx,
                frames: self.recent_local.clone(),
            };
            if let Ok(bytes) = pkt.encode_bytes() {
                for &peer in &self.peer_targets {
                    let _ = transport.send_packet(peer, CH_UNRELIABLE, 0, &bytes);
                }
            }
        }
        if tick > 0 && tick.is_multiple_of(15) {
            if let Some(&h64) = self.local_hashes.get(&tick) {
                let audit = LockstepPacket::StateHashAudit {
                    tick,
                    state_hash_u64: h64,
                };
                if let Ok(bytes) = audit.encode_bytes() {
                    for &peer in &self.peer_targets {
                        let _ = transport.send_packet(peer, CH_RELIABLE_ORDERED, 0, &bytes);
                    }
                }
            }
        }
        let _ = transport.flush();
    }

    fn authority_epoch(&self, _cell: [i32; 3]) -> AuthorityLeaseEpoch {
        1
    }
}
