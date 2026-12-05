//! Pluggable [`NetTransport`] Trait & 4 Production/Verification Backends (`TDD-006` §2, §4):
//! 1. [`QuicNetTransport`]: `quinn` + `rustls` + `rcgen` self-signed / pinned certs with **RFC 9221 Unreliable Datagrams** (Ch 0), Ordered Stream (Ch 1), Unordered Uni-Streams (Ch 2), and `lz4_flex` Bulk Stream (Ch 3).
//! 2. [`UdpNetTransport`]: Non-blocking `std::net::UdpSocket` with `ChaCha20-Poly1305` AEAD encryption & sliding-ack reliability.
//! 3. [`LoopbackNetTransport`]: In-memory zero-socket Multi-PIE transport with optional [`SyntheticNetProfile`] impairment.
//! 4. [`SimNetBus`] / [`SimNetEndpoint`]: Single-process deterministic `ChaCha8` + `BinaryHeap` virtual-clock multi-peer simulator (`0` OS sockets, `0` `sleep`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use crossbeam_channel::{Receiver, Sender};
use parking_lot::Mutex;
use sag_kernel::DeterministicRng;
use sag_world::SyntheticNetProfile;
use serde::{Deserialize, Serialize};

use crate::handshake::DisconnectReason;
use crate::packet::{
    NetError, PacketHeader, PeerId, ReliableChannelEndpoint, SequenceTracker, CH_BULK_COMPRESSED,
    CH_RELIABLE_ORDERED, CH_UNRELIABLE, FLAG_COMPRESSED, FLAG_HEARTBEAT, FLAG_RELIABLE_ENVELOPE,
    MAX_DATAGRAM_PAYLOAD_BYTES, MAX_WIRE_MTU_BYTES, PACKET_HEADER_BYTES,
};

/// Transport-level telemetry counters (`TDD-006` §4–§6).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TransportStats {
    pub packets_sent: u64,
    pub packets_received: u64,
    pub bytes_sent: u64,
    pub bytes_received: u64,
    pub packets_dropped_sim: u64,
    pub packets_reordered_sim: u64,
    pub srtt_ms: f32,
    pub jitter_ms: f32,
    pub loss_rate: f32,
}

/// Incoming transport event drained during Stage 1 (`BusAndNetIngest`).
#[derive(Clone, Debug)]
pub enum TransportEvent {
    PeerConnected(PeerId),
    PeerDisconnected(PeerId, DisconnectReason),
    Packet {
        from: PeerId,
        channel: u8,
        flags: u8,
        header: PacketHeader,
        payload: Vec<u8>,
    },
}

/// Unified non-blocking network transport abstraction (`TDD-006` §2, §7 Risk #8).
pub trait NetTransport: Send + Sync {
    fn local_peer(&self) -> PeerId;

    fn send_packet(
        &mut self,
        to: PeerId,
        channel: u8,
        flags: u8,
        payload: &[u8],
    ) -> Result<usize, NetError>;

    fn poll_events(&mut self, out: &mut Vec<TransportEvent>);

    fn flush(&mut self) -> Result<(), NetError> {
        Ok(())
    }

    fn disconnect(&mut self, peer: PeerId, reason: DisconnectReason);

    fn peer_acked_baseline_tick(&self, _peer: PeerId) -> u32 {
        0
    }

    fn record_outgoing_snapshot_tick(&mut self, _peer: PeerId, _snapshot_tick: u32) {}

    fn stats(&self) -> TransportStats;
}

// ============================================================================
// 1. `SimNetBus` + `SimNetEndpoint` (Deterministic Virtual-Clock Multi-Peer Simulator)
// ============================================================================

/// Configuration for [`SimNetBus`] (`sag net verify`, `TDD-006` §1, §5, §6).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimNetConfig {
    pub seed: u64,
    pub rtt_ms: u32,
    pub jitter_ms: u32,
    pub loss_rate: f32,
    pub reorder_rate: f32,
}

impl Default for SimNetConfig {
    fn default() -> Self {
        Self {
            seed: 0x5341_4732_3032_3600,
            rtt_ms: 40,
            jitter_ms: 0,
            loss_rate: 0.0,
            reorder_rate: 0.0,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ScheduledWireFrame {
    delivery_time_us: u64,
    tie_seq: u64,
    from: PeerId,
    to: PeerId,
    wire_bytes: Vec<u8>,
}

impl Ord for ScheduledWireFrame {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.delivery_time_us
            .cmp(&other.delivery_time_us)
            .then_with(|| self.from.cmp(&other.from))
            .then_with(|| self.to.cmp(&other.to))
            .then_with(|| self.tie_seq.cmp(&other.tie_seq))
    }
}

impl PartialOrd for ScheduledWireFrame {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

struct SimNetBusInner {
    cfg: SimNetConfig,
    virtual_time_us: u64,
    virtual_tick: u64,
    pair_seq: BTreeMap<(PeerId, PeerId), u64>,
    heap: BinaryHeap<Reverse<ScheduledWireFrame>>,
    inboxes: BTreeMap<PeerId, VecDeque<(PeerId, Vec<u8>)>>,
    disconnect_events: BTreeMap<PeerId, VecDeque<(PeerId, DisconnectReason)>>,
    dropped_frames: u64,
    reordered_frames: u64,
    total_frames_scheduled: u64,
}

/// Single-process deterministic `ChaCha8` + `BinaryHeap` virtual-clock network bus (`0` OS sockets, `0` `sleep`).
#[derive(Clone)]
pub struct SimNetBus {
    inner: Arc<Mutex<SimNetBusInner>>,
}

impl SimNetBus {
    pub fn new(cfg: SimNetConfig) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SimNetBusInner {
                cfg,
                virtual_time_us: 0,
                virtual_tick: 0,
                pair_seq: BTreeMap::new(),
                heap: BinaryHeap::with_capacity(1024),
                inboxes: BTreeMap::new(),
                disconnect_events: BTreeMap::new(),
                dropped_frames: 0,
                reordered_frames: 0,
                total_frames_scheduled: 0,
            })),
        }
    }

    pub fn create_endpoint(&self, peer: PeerId) -> SimNetEndpoint {
        {
            let mut g = self.inner.lock();
            g.inboxes.entry(peer).or_default();
            g.disconnect_events.entry(peer).or_default();
        }
        SimNetEndpoint {
            local_peer: peer,
            bus: self.clone(),
            peers: BTreeMap::new(),
            pending_snapshot_tick: BTreeMap::new(),
            stats: TransportStats::default(),
        }
    }

    /// Advances virtual clock by `delta_us` (e.g. `16_667 us` @ 60 Hz) and delivers all due frames in
    /// deterministic `(delivery_time_us, tie_seq)` order!
    pub fn advance_virtual_time_us(&self, delta_us: u64) -> u64 {
        let mut g = self.inner.lock();
        g.virtual_time_us = g.virtual_time_us.saturating_add(delta_us);
        g.virtual_tick = g.virtual_tick.saturating_add(1);
        let now = g.virtual_time_us;

        while let Some(Reverse(top)) = g.heap.peek() {
            if top.delivery_time_us > now {
                break;
            }
            let Reverse(frame) = g.heap.pop().unwrap();
            if let Some(inbox) = g.inboxes.get_mut(&frame.to) {
                inbox.push_back((frame.from, frame.wire_bytes));
            }
        }
        now
    }

    pub fn virtual_time_us(&self) -> u64 {
        self.inner.lock().virtual_time_us
    }

    pub fn dropped_and_reordered_counts(&self) -> (u64, u64) {
        let g = self.inner.lock();
        (g.dropped_frames, g.reordered_frames)
    }

    fn enqueue_wire_frame(&self, from: PeerId, to: PeerId, wire_bytes: Vec<u8>) {
        let mut g = self.inner.lock();
        let seq = {
            let entry = g.pair_seq.entry((from, to)).or_insert(0);
            *entry = entry.wrapping_add(1);
            *entry
        };
        g.total_frames_scheduled += 1;

        let pair_key = ((from.0 as u64) << 32) | (to.0 as u64);
        let mut rng = DeterministicRng::from_seed(
            g.cfg.seed,
            (g.virtual_tick << 24) ^ seq,
            pair_key,
        );

        let loss = g.cfg.loss_rate.clamp(0.0, 0.95);
        if loss > 0.0 && rng.next_f32() < loss {
            g.dropped_frames += 1;
            return;
        }

        let one_way_base_us = (g.cfg.rtt_ms as u64) * 500;
        let jitter_us = if g.cfg.jitter_ms > 0 {
            let max_j = (g.cfg.jitter_ms as i64) * 1000;
            let u = (rng.next_f32() * 2.0 - 1.0) as f64;
            (u * (max_j as f64)).round() as i64
        } else {
            0
        };

        let reorder_extra_us = if g.cfg.reorder_rate > 0.0 && rng.next_f32() < g.cfg.reorder_rate {
            g.reordered_frames += 1;
            // Delay by 1..2 simulation ticks (`18..34 ms`) to invert arrival order deterministically
            18_000 + (rng.range_u32(16_000) as u64)
        } else {
            0
        };

        let delay_i64 = (one_way_base_us as i64 + jitter_us).max(0) + (reorder_extra_us as i64);
        let delivery_time_us = g.virtual_time_us.saturating_add(delay_i64 as u64);

        g.heap.push(Reverse(ScheduledWireFrame {
            delivery_time_us,
            tie_seq: seq,
            from,
            to,
            wire_bytes,
        }));
    }
}

#[derive(Clone, Debug, Default)]
struct EndpointPeerChannel {
    seq: SequenceTracker,
    reliable: ReliableChannelEndpoint,
    dirty_ack: bool,
    unacked_recv_count: u8,
}

/// Per-peer [`NetTransport`] handle attached to a [`SimNetBus`].
pub struct SimNetEndpoint {
    local_peer: PeerId,
    bus: SimNetBus,
    peers: BTreeMap<PeerId, EndpointPeerChannel>,
    pending_snapshot_tick: BTreeMap<PeerId, u32>,
    stats: TransportStats,
}

impl SimNetEndpoint {
    fn rto_us(&self, peer_ch: &EndpointPeerChannel) -> u64 {
        let base_rtt = self.bus.inner.lock().cfg.rtt_ms as f32;
        let est_ms = if peer_ch.seq.srtt_ms() > 1.0 {
            peer_ch.seq.srtt_ms()
        } else {
            base_rtt.max(34.0)
        };
        (((est_ms * 1.35 + 20.0) * 1000.0) as u64).max(33_334)
    }

    fn pump_retransmissions(&mut self, now_us: u64) {
        let peer_ids: Vec<PeerId> = self.peers.keys().copied().collect();
        for remote in peer_ids {
            let rto = self.rto_us(&self.peers[&remote]);
            let p_state = self.peers.get_mut(&remote).unwrap();
            let seq_tracker = &mut p_state.seq;
            let rel = &mut p_state.reliable;
            let batch = rel.collect_transmit_batch(now_us, rto, 16, |ch, fl| {
                seq_tracker.next_outgoing_header(ch, fl, now_us, None)
            });
            let need_ack_heartbeat = p_state.dirty_ack && batch.is_empty();
            if need_ack_heartbeat {
                p_state.dirty_ack = false;
                p_state.unacked_recv_count = 0;
                let hb = p_state.seq.next_outgoing_header(
                    CH_UNRELIABLE,
                    FLAG_HEARTBEAT,
                    now_us,
                    None,
                );
                if let Ok(wire) = hb.encode_wire(&[]) {
                    self.stats.packets_sent += 1;
                    self.stats.bytes_sent += wire.len() as u64;
                    self.bus.enqueue_wire_frame(self.local_peer, remote, wire);
                }
            }
            for (hdr, payload) in batch {
                p_state.dirty_ack = false;
                p_state.unacked_recv_count = 0;
                if let Ok(wire) = hdr.encode_wire(&payload) {
                    self.stats.packets_sent += 1;
                    self.stats.bytes_sent += wire.len() as u64;
                    self.bus.enqueue_wire_frame(self.local_peer, remote, wire);
                }
            }
        }
    }
}

impl NetTransport for SimNetEndpoint {
    fn local_peer(&self) -> PeerId {
        self.local_peer
    }

    fn send_packet(
        &mut self,
        to: PeerId,
        channel: u8,
        flags: u8,
        payload: &[u8],
    ) -> Result<usize, NetError> {
        if channel > CH_BULK_COMPRESSED {
            return Err(NetError::InvalidChannel(channel));
        }
        let now_us = self.bus.virtual_time_us();
        let p_state = self
            .peers
            .entry(to)
            .or_default();

        if channel == CH_UNRELIABLE {
            if payload.len() > MAX_DATAGRAM_PAYLOAD_BYTES {
                return Err(NetError::MtuExceeded(PACKET_HEADER_BYTES + payload.len()));
            }
            let snap_tick = self.pending_snapshot_tick.remove(&to);
            let hdr = p_state
                .seq
                .next_outgoing_header(channel, flags, now_us, snap_tick);
            p_state.dirty_ack = false;
            p_state.unacked_recv_count = 0;
            let wire = hdr.encode_wire(payload)?;
            let wire_len = wire.len();
            self.stats.packets_sent += 1;
            self.stats.bytes_sent += wire_len as u64;
            self.bus.enqueue_wire_frame(self.local_peer, to, wire);
            Ok(wire_len)
        } else {
            p_state.reliable.enqueue_reliable(channel, flags, payload);
            let rto = u64::MAX; // Only transmit fresh unsent chunks immediately; RTO handled in poll/flush
            let seq_tracker = &mut p_state.seq;
            let batch = p_state
                .reliable
                .collect_transmit_batch(now_us, rto, 32, |ch, fl| {
                    seq_tracker.next_outgoing_header(ch, fl, now_us, None)
                });
            let mut total_bytes = 0usize;
            for (hdr, chunk_payload) in batch {
                p_state.dirty_ack = false;
                p_state.unacked_recv_count = 0;
                let wire = hdr.encode_wire(&chunk_payload)?;
                total_bytes += wire.len();
                self.stats.packets_sent += 1;
                self.stats.bytes_sent += wire.len() as u64;
                self.bus.enqueue_wire_frame(self.local_peer, to, wire);
            }
            Ok(total_bytes)
        }
    }

    fn poll_events(&mut self, out: &mut Vec<TransportEvent>) {
        let now_us = self.bus.virtual_time_us();
        let (raw_frames, disconnects) = {
            let mut g = self.bus.inner.lock();
            let frames: Vec<(PeerId, Vec<u8>)> = g
                .inboxes
                .get_mut(&self.local_peer)
                .map(|q| q.drain(..).collect())
                .unwrap_or_default();
            let discs: Vec<(PeerId, DisconnectReason)> = g
                .disconnect_events
                .get_mut(&self.local_peer)
                .map(|q| q.drain(..).collect())
                .unwrap_or_default();
            (frames, discs)
        };

        for (peer, reason) in disconnects {
            self.peers.remove(&peer);
            out.push(TransportEvent::PeerDisconnected(peer, reason));
        }

        for (from, wire) in raw_frames {
            let Ok((hdr, body)) = PacketHeader::decode_wire(&wire) else {
                continue;
            };
            self.stats.packets_received += 1;
            self.stats.bytes_received += wire.len() as u64;

            let p_state = self
                .peers
                .entry(from)
                .or_default();
            let (is_fresh, newly_acked) = p_state.seq.on_incoming_header(&hdr, now_us);
            p_state.reliable.on_packets_acked(&newly_acked);
            self.stats.srtt_ms = p_state.seq.srtt_ms();
            self.stats.jitter_ms = p_state.seq.jitter_ms();
            self.stats.loss_rate = p_state.seq.loss_rate();

            if (hdr.flags & FLAG_HEARTBEAT) != 0 {
                continue;
            }

            if (hdr.flags & FLAG_RELIABLE_ENVELOPE) != 0 {
                p_state.dirty_ack = true;
                p_state.unacked_recv_count = p_state.unacked_recv_count.saturating_add(1);
                if p_state.unacked_recv_count >= 24 {
                    p_state.dirty_ack = false;
                    p_state.unacked_recv_count = 0;
                    let hb = p_state.seq.next_outgoing_header(
                        CH_UNRELIABLE,
                        FLAG_HEARTBEAT,
                        now_us,
                        None,
                    );
                    if let Ok(ack_wire) = hb.encode_wire(&[]) {
                        self.stats.packets_sent += 1;
                        self.stats.bytes_sent += ack_wire.len() as u64;
                        self.bus
                            .enqueue_wire_frame(self.local_peer, from, ack_wire);
                    }
                }
                if let Ok(delivered) =
                    p_state
                        .reliable
                        .ingest_reliable_frame(hdr.channel_id, hdr.flags, body)
                {
                    for (ch, clean_flags, msg_bytes) in delivered {
                        out.push(TransportEvent::Packet {
                            from,
                            channel: ch,
                            flags: clean_flags,
                            header: hdr,
                            payload: msg_bytes,
                        });
                    }
                }
            } else if is_fresh {
                out.push(TransportEvent::Packet {
                    from,
                    channel: hdr.channel_id,
                    flags: hdr.flags,
                    header: hdr,
                    payload: body.to_vec(),
                });
            }
        }

        self.pump_retransmissions(now_us);
        let (dropped, reordered) = self.bus.dropped_and_reordered_counts();
        self.stats.packets_dropped_sim = dropped;
        self.stats.packets_reordered_sim = reordered;
    }

    fn flush(&mut self) -> Result<(), NetError> {
        let now_us = self.bus.virtual_time_us();
        self.pump_retransmissions(now_us);
        Ok(())
    }

    fn disconnect(&mut self, peer: PeerId, reason: DisconnectReason) {
        self.peers.remove(&peer);
        let mut g = self.bus.inner.lock();
        if let Some(q) = g.disconnect_events.get_mut(&peer) {
            q.push_back((self.local_peer, reason));
        }
    }

    fn peer_acked_baseline_tick(&self, peer: PeerId) -> u32 {
        self.peers
            .get(&peer)
            .map_or(0, |p| p.seq.acked_baseline_tick())
    }

    fn record_outgoing_snapshot_tick(&mut self, peer: PeerId, snapshot_tick: u32) {
        self.pending_snapshot_tick.insert(peer, snapshot_tick);
    }

    fn stats(&self) -> TransportStats {
        self.stats
    }
}

// ============================================================================
// 2. `LoopbackNetTransport` (Zero-Socket In-Memory Multi-PIE Transport)
// ============================================================================

struct LoopbackDelayedPacket {
    deliver_at: Instant,
    from: PeerId,
    wire_bytes: Vec<u8>,
}

struct LoopbackHubInner {
    emulation: Option<SyntheticNetProfile>,
    rng_counter: u64,
    queues: BTreeMap<PeerId, VecDeque<LoopbackDelayedPacket>>,
    disconnects: BTreeMap<PeerId, VecDeque<(PeerId, DisconnectReason)>>,
}

/// Shared zero-socket Multi-PIE hub inside `Sagittarius.exe` (`TDD-006` §2, §6).
#[derive(Clone)]
pub struct LoopbackNetHub {
    boot_instant: Instant,
    inner: Arc<Mutex<LoopbackHubInner>>,
}

impl LoopbackNetHub {
    pub fn new(emulation: Option<SyntheticNetProfile>) -> Self {
        Self {
            boot_instant: Instant::now(),
            inner: Arc::new(Mutex::new(LoopbackHubInner {
                emulation,
                rng_counter: 1,
                queues: BTreeMap::new(),
                disconnects: BTreeMap::new(),
            })),
        }
    }

    pub fn create_transport(&self, local_peer: PeerId) -> LoopbackNetTransport {
        {
            let mut g = self.inner.lock();
            g.queues.entry(local_peer).or_default();
            g.disconnects.entry(local_peer).or_default();
        }
        LoopbackNetTransport {
            local_peer,
            hub: self.clone(),
            peers: BTreeMap::new(),
            pending_snapshot_tick: BTreeMap::new(),
            stats: TransportStats::default(),
        }
    }

    fn now_us(&self) -> u64 {
        self.boot_instant.elapsed().as_micros() as u64
    }
}

/// Zero-socket in-memory [`NetTransport`] exercising 100% of `PacketHeader`, MTU splitting,
/// `lz4_flex` bulk compression, and optional [`SyntheticNetProfile`] impairment for Multi-PIE!
pub struct LoopbackNetTransport {
    local_peer: PeerId,
    hub: LoopbackNetHub,
    peers: BTreeMap<PeerId, EndpointPeerChannel>,
    pending_snapshot_tick: BTreeMap<PeerId, u32>,
    stats: TransportStats,
}

impl LoopbackNetTransport {
    fn deliver_wire(&mut self, to: PeerId, wire: Vec<u8>) {
        let now = Instant::now();
        let mut g = self.hub.inner.lock();
        let (rtt_ms, jitter_ms, loss_pct) = match g.emulation {
            None => (0u16, 0u16, 0.0f32),
            Some(SyntheticNetProfile::Lan2ms) => (2, 0, 0.0),
            Some(SyntheticNetProfile::GoodWifi45ms) => (45, 5, 0.002),
            Some(SyntheticNetProfile::Lossy4G120ms) => (120, 25, 0.05),
            Some(SyntheticNetProfile::Custom {
                rtt_ms,
                jitter_ms,
                loss_pct,
            }) => (rtt_ms, jitter_ms, loss_pct),
        };
        g.rng_counter = g.rng_counter.wrapping_add(1);
        let mut rng = DeterministicRng::from_seed(
            0x4C4F_4F50,
            g.rng_counter,
            u64::from(self.local_peer.0),
        );

        if loss_pct > 0.0 && rng.next_f32() < loss_pct {
            self.stats.packets_dropped_sim += 1;
            return;
        }
        let half_rtt_us = (rtt_ms as u64) * 500;
        let jit_us = if jitter_ms > 0 {
            rng.range_u32((jitter_ms as u32) * 1000) as u64
        } else {
            0
        };
        let deliver_at = now + Duration::from_micros(half_rtt_us + jit_us);
        if let Some(q) = g.queues.get_mut(&to) {
            q.push_back(LoopbackDelayedPacket {
                deliver_at,
                from: self.local_peer,
                wire_bytes: wire,
            });
        }
    }
}

impl NetTransport for LoopbackNetTransport {
    fn local_peer(&self) -> PeerId {
        self.local_peer
    }

    fn send_packet(
        &mut self,
        to: PeerId,
        channel: u8,
        flags: u8,
        payload: &[u8],
    ) -> Result<usize, NetError> {
        if channel > CH_BULK_COMPRESSED {
            return Err(NetError::InvalidChannel(channel));
        }
        let now_us = self.hub.now_us();
        let p_state = self
            .peers
            .entry(to)
            .or_default();

        if channel == CH_UNRELIABLE {
            if payload.len() > MAX_DATAGRAM_PAYLOAD_BYTES {
                return Err(NetError::MtuExceeded(PACKET_HEADER_BYTES + payload.len()));
            }
            let snap_t = self.pending_snapshot_tick.remove(&to);
            let hdr = p_state
                .seq
                .next_outgoing_header(channel, flags, now_us, snap_t);
            p_state.dirty_ack = false;
            p_state.unacked_recv_count = 0;
            let wire = hdr.encode_wire(payload)?;
            let n = wire.len();
            self.stats.packets_sent += 1;
            self.stats.bytes_sent += n as u64;
            self.deliver_wire(to, wire);
            Ok(n)
        } else {
            p_state.reliable.enqueue_reliable(channel, flags, payload);
            let seq_tracker = &mut p_state.seq;
            let batch = p_state
                .reliable
                .collect_transmit_batch(now_us, u64::MAX, 32, |ch, fl| {
                    seq_tracker.next_outgoing_header(ch, fl, now_us, None)
                });
            let mut sent = 0usize;
            let mut wires = Vec::with_capacity(batch.len());
            for (hdr, body) in batch {
                p_state.dirty_ack = false;
                let w = hdr.encode_wire(&body)?;
                sent += w.len();
                wires.push(w);
            }
            for w in wires {
                self.stats.packets_sent += 1;
                self.stats.bytes_sent += w.len() as u64;
                self.deliver_wire(to, w);
            }
            Ok(sent)
        }
    }

    fn poll_events(&mut self, out: &mut Vec<TransportEvent>) {
        let now = Instant::now();
        let now_us = self.hub.now_us();
        let (due_frames, discs) = {
            let mut g = self.hub.inner.lock();
            let mut ready = Vec::new();
            if let Some(q) = g.queues.get_mut(&self.local_peer) {
                let mut rem = VecDeque::with_capacity(q.len());
                while let Some(pkt) = q.pop_front() {
                    if pkt.deliver_at <= now {
                        ready.push((pkt.from, pkt.wire_bytes));
                    } else {
                        rem.push_back(pkt);
                    }
                }
                *q = rem;
            }
            let d = g
                .disconnects
                .get_mut(&self.local_peer)
                .map(|q| q.drain(..).collect::<Vec<_>>())
                .unwrap_or_default();
            (ready, d)
        };

        for (p, r) in discs {
            self.peers.remove(&p);
            out.push(TransportEvent::PeerDisconnected(p, r));
        }

        for (from, wire) in due_frames {
            let Ok((hdr, body)) = PacketHeader::decode_wire(&wire) else {
                continue;
            };
            self.stats.packets_received += 1;
            self.stats.bytes_received += wire.len() as u64;
            let p_state = self
                .peers
                .entry(from)
                .or_default();
            let (fresh, newly_acked) = p_state.seq.on_incoming_header(&hdr, now_us);
            p_state.reliable.on_packets_acked(&newly_acked);
            self.stats.srtt_ms = p_state.seq.srtt_ms();
            self.stats.jitter_ms = p_state.seq.jitter_ms();

            if (hdr.flags & FLAG_HEARTBEAT) != 0 {
                continue;
            }
            if (hdr.flags & FLAG_RELIABLE_ENVELOPE) != 0 {
                p_state.dirty_ack = true;
                p_state.unacked_recv_count = p_state.unacked_recv_count.saturating_add(1);
                let burst_ack = if p_state.unacked_recv_count >= 24 {
                    p_state.dirty_ack = false;
                    p_state.unacked_recv_count = 0;
                    p_state
                        .seq
                        .next_outgoing_header(CH_UNRELIABLE, FLAG_HEARTBEAT, now_us, None)
                        .encode_wire(&[])
                        .ok()
                } else {
                    None
                };
                if let Ok(msgs) =
                    p_state
                        .reliable
                        .ingest_reliable_frame(hdr.channel_id, hdr.flags, body)
                {
                    for (ch, fl, bytes) in msgs {
                        out.push(TransportEvent::Packet {
                            from,
                            channel: ch,
                            flags: fl,
                            header: hdr,
                            payload: bytes,
                        });
                    }
                }
                if let Some(ack_w) = burst_ack {
                    self.stats.packets_sent += 1;
                    self.stats.bytes_sent += ack_w.len() as u64;
                    self.deliver_wire(from, ack_w);
                }
            } else if fresh {
                out.push(TransportEvent::Packet {
                    from,
                    channel: hdr.channel_id,
                    flags: hdr.flags,
                    header: hdr,
                    payload: body.to_vec(),
                });
            }
        }

        // Retransmit any RTO-expired reliable frames & send ack heartbeats
        let remotes: Vec<PeerId> = self.peers.keys().copied().collect();
        for remote in remotes {
            let mut outgoing = Vec::new();
            if let Some(ps) = self.peers.get_mut(&remote) {
                let seq_t = &mut ps.seq;
                let batch = ps
                    .reliable
                    .collect_transmit_batch(now_us, 80_000, 16, |ch, fl| {
                        seq_t.next_outgoing_header(ch, fl, now_us, None)
                    });
                if ps.dirty_ack && batch.is_empty() {
                    ps.dirty_ack = false;
                    let hb = ps
                        .seq
                        .next_outgoing_header(CH_UNRELIABLE, FLAG_HEARTBEAT, now_us, None);
                    if let Ok(w) = hb.encode_wire(&[]) {
                        outgoing.push(w);
                    }
                }
                for (hdr, b) in batch {
                    ps.dirty_ack = false;
                    if let Ok(w) = hdr.encode_wire(&b) {
                        outgoing.push(w);
                    }
                }
            }
            for w in outgoing {
                self.stats.packets_sent += 1;
                self.stats.bytes_sent += w.len() as u64;
                self.deliver_wire(remote, w);
            }
        }
    }

    fn disconnect(&mut self, peer: PeerId, reason: DisconnectReason) {
        self.peers.remove(&peer);
        let mut g = self.hub.inner.lock();
        if let Some(q) = g.disconnects.get_mut(&peer) {
            q.push_back((self.local_peer, reason));
        }
    }

    fn peer_acked_baseline_tick(&self, peer: PeerId) -> u32 {
        self.peers
            .get(&peer)
            .map_or(0, |p| p.seq.acked_baseline_tick())
    }

    fn record_outgoing_snapshot_tick(&mut self, peer: PeerId, snapshot_tick: u32) {
        self.pending_snapshot_tick.insert(peer, snapshot_tick);
    }

    fn stats(&self) -> TransportStats {
        self.stats
    }
}

// ============================================================================
// 3. `UdpNetTransport` (`ChaCha20-Poly1305` AEAD Encrypted Non-Blocking UDP)
// ============================================================================

const AEAD_TAG_BYTES: usize = 16;
const UDP_SENDER_TAG_BYTES: usize = 4;

/// Non-blocking UDP [`NetTransport`] authenticating `PacketHeader` + 4B sender tag (20B AAD) and encrypting
/// payloads via `ChaCha20-Poly1305` (`<= 1,200 B` wire MTU, `TDD-006` §1, §2).
pub struct UdpNetTransport {
    local_peer: PeerId,
    sender_nonce_tag: u32,
    socket: UdpSocket,
    cipher: ChaCha20Poly1305,
    boot_instant: Instant,
    peer_addrs: BTreeMap<PeerId, SocketAddr>,
    addr_to_peer: BTreeMap<SocketAddr, PeerId>,
    next_dynamic_peer: u32,
    peers: BTreeMap<PeerId, EndpointPeerChannel>,
    pending_snapshot_tick: BTreeMap<PeerId, u32>,
    stats: TransportStats,
}

impl UdpNetTransport {
    /// Binds a non-blocking `ChaCha20-Poly1305` UDP socket to `bind_addr` with a 32-byte shared/session key.
    pub fn bind(
        local_peer: PeerId,
        bind_addr: SocketAddr,
        session_key: &[u8; 32],
    ) -> Result<Self, NetError> {
        let socket = UdpSocket::bind(bind_addr)?;
        socket.set_nonblocking(true)?;
        let port = socket.local_addr().map_or(0u32, |a| u32::from(a.port()));
        let sender_nonce_tag = local_peer
            .0
            .wrapping_mul(0x9E37_79B9)
            .rotate_left(7)
            ^ port.wrapping_mul(0x85EB_CA6B)
            ^ std::process::id();
        let cipher = ChaCha20Poly1305::new(Key::from_slice(session_key));
        Ok(Self {
            local_peer,
            sender_nonce_tag,
            socket,
            cipher,
            boot_instant: Instant::now(),
            peer_addrs: BTreeMap::new(),
            addr_to_peer: BTreeMap::new(),
            next_dynamic_peer: 1,
            peers: BTreeMap::new(),
            pending_snapshot_tick: BTreeMap::new(),
            stats: TransportStats::default(),
        })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, NetError> {
        Ok(self.socket.local_addr()?)
    }

    pub fn register_peer_addr(&mut self, peer: PeerId, addr: SocketAddr) {
        self.peer_addrs.insert(peer, addr);
        self.addr_to_peer.insert(addr, peer);
    }

    fn build_nonce(sender_tag: u32, hdr: &PacketHeader) -> [u8; 12] {
        let mut n = [0u8; 12];
        n[0..4].copy_from_slice(&sender_tag.to_le_bytes());
        n[4] = hdr.channel_id;
        n[5] = hdr.flags;
        n[6..8].copy_from_slice(&hdr.magic_ver.to_le_bytes());
        n[8..12].copy_from_slice(&hdr.packet_seq.to_le_bytes());
        n
    }

    fn seal_and_send(
        &mut self,
        to: PeerId,
        hdr: &PacketHeader,
        plaintext: &[u8],
    ) -> Result<usize, NetError> {
        if plaintext.len() + UDP_SENDER_TAG_BYTES + AEAD_TAG_BYTES > MAX_DATAGRAM_PAYLOAD_BYTES {
            return Err(NetError::MtuExceeded(
                PACKET_HEADER_BYTES + UDP_SENDER_TAG_BYTES + plaintext.len() + AEAD_TAG_BYTES,
            ));
        }
        let addr = *self
            .peer_addrs
            .get(&to)
            .ok_or(NetError::UnknownPeer(to))?;
        let tag_bytes = self.sender_nonce_tag.to_le_bytes();
        let mut aad = hdr.encode_wire(&[])?;
        aad.extend_from_slice(&tag_bytes);
        let nonce_bytes = Self::build_nonce(self.sender_nonce_tag, hdr);
        let ciphertext = self
            .cipher
            .encrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: plaintext,
                    aad: &aad,
                },
            )
            .map_err(|_| NetError::CryptoAuthFailed)?;

        let mut framed_body = Vec::with_capacity(UDP_SENDER_TAG_BYTES + ciphertext.len());
        framed_body.extend_from_slice(&tag_bytes);
        framed_body.extend_from_slice(&ciphertext);
        let wire = hdr.encode_wire(&framed_body)?;
        let sent = self.socket.send_to(&wire, addr)?;
        self.stats.packets_sent += 1;
        self.stats.bytes_sent += sent as u64;
        Ok(sent)
    }
}

impl NetTransport for UdpNetTransport {
    fn local_peer(&self) -> PeerId {
        self.local_peer
    }

    fn send_packet(
        &mut self,
        to: PeerId,
        channel: u8,
        flags: u8,
        payload: &[u8],
    ) -> Result<usize, NetError> {
        if channel > CH_BULK_COMPRESSED {
            return Err(NetError::InvalidChannel(channel));
        }
        let now_us = self.boot_instant.elapsed().as_micros() as u64;
        let p_state = self
            .peers
            .entry(to)
            .or_default();

        if channel == CH_UNRELIABLE {
            let snap_t = self.pending_snapshot_tick.remove(&to);
            let hdr = p_state
                .seq
                .next_outgoing_header(channel, flags, now_us, snap_t);
            p_state.dirty_ack = false;
            p_state.unacked_recv_count = 0;
            self.seal_and_send(to, &hdr, payload)
        } else {
            p_state.reliable.enqueue_reliable(channel, flags, payload);
            let seq_t = &mut p_state.seq;
            let batch = p_state
                .reliable
                .collect_transmit_batch(now_us, u64::MAX, 32, |ch, fl| {
                    seq_t.next_outgoing_header(ch, fl, now_us, None)
                });
            let mut total = 0usize;
            for (hdr, chunk) in batch {
                if let Some(ps) = self.peers.get_mut(&to) {
                    ps.dirty_ack = false;
                    ps.unacked_recv_count = 0;
                }
                total += self.seal_and_send(to, &hdr, &chunk)?;
            }
            Ok(total)
        }
    }

    fn poll_events(&mut self, out: &mut Vec<TransportEvent>) {
        let now_us = self.boot_instant.elapsed().as_micros() as u64;
        let mut recv_buf = [0u8; MAX_WIRE_MTU_BYTES + 64];

        while let Ok((len, src_addr)) = self.socket.recv_from(&mut recv_buf) {
            if !(PACKET_HEADER_BYTES + UDP_SENDER_TAG_BYTES + AEAD_TAG_BYTES..=MAX_WIRE_MTU_BYTES)
                .contains(&len)
            {
                continue;
            }
            let wire = &recv_buf[..len];
            let Ok((hdr, framed_body)) = PacketHeader::decode_wire(wire) else {
                continue;
            };
            if framed_body.len() < UDP_SENDER_TAG_BYTES + AEAD_TAG_BYTES {
                continue;
            }
            let sender_tag = u32::from_le_bytes([
                framed_body[0],
                framed_body[1],
                framed_body[2],
                framed_body[3],
            ]);
            let ciphertext = &framed_body[UDP_SENDER_TAG_BYTES..];
            let aad = &wire[..PACKET_HEADER_BYTES + UDP_SENDER_TAG_BYTES];

            let (from_peer, is_new_peer) = if let Some(&existing) = self.addr_to_peer.get(&src_addr)
            {
                (existing, false)
            } else if self.local_peer == PeerId::SERVER {
                let pid = PeerId(self.next_dynamic_peer);
                self.next_dynamic_peer = self.next_dynamic_peer.saturating_add(1);
                (pid, true)
            } else {
                continue;
            };

            let nonce = Self::build_nonce(sender_tag, &hdr);
            let Ok(plaintext) = self.cipher.decrypt(
                Nonce::from_slice(&nonce),
                Payload {
                    msg: ciphertext,
                    aad,
                },
            ) else {
                continue;
            };

            if is_new_peer {
                self.register_peer_addr(from_peer, src_addr);
                out.push(TransportEvent::PeerConnected(from_peer));
            }

            self.stats.packets_received += 1;
            self.stats.bytes_received += len as u64;

            let p_state = self
                .peers
                .entry(from_peer)
                .or_default();
            let (fresh, newly_acked) = p_state.seq.on_incoming_header(&hdr, now_us);
            p_state.reliable.on_packets_acked(&newly_acked);
            self.stats.srtt_ms = p_state.seq.srtt_ms();
            self.stats.jitter_ms = p_state.seq.jitter_ms();

            if (hdr.flags & FLAG_HEARTBEAT) != 0 {
                continue;
            }
            if (hdr.flags & FLAG_RELIABLE_ENVELOPE) != 0 {
                p_state.dirty_ack = true;
                p_state.unacked_recv_count = p_state.unacked_recv_count.saturating_add(1);
                let burst_ack = if p_state.unacked_recv_count >= 24 {
                    p_state.dirty_ack = false;
                    p_state.unacked_recv_count = 0;
                    Some(p_state.seq.next_outgoing_header(
                        CH_UNRELIABLE,
                        FLAG_HEARTBEAT,
                        now_us,
                        None,
                    ))
                } else {
                    None
                };
                if let Ok(msgs) =
                    p_state
                        .reliable
                        .ingest_reliable_frame(hdr.channel_id, hdr.flags, &plaintext)
                {
                    for (ch, fl, bytes) in msgs {
                        out.push(TransportEvent::Packet {
                            from: from_peer,
                            channel: ch,
                            flags: fl,
                            header: hdr,
                            payload: bytes,
                        });
                    }
                }
                if let Some(ack_hdr) = burst_ack {
                    let _ = self.seal_and_send(from_peer, &ack_hdr, &[]);
                }
            } else if fresh {
                out.push(TransportEvent::Packet {
                    from: from_peer,
                    channel: hdr.channel_id,
                    flags: hdr.flags,
                    header: hdr,
                    payload: plaintext,
                });
            }
        }

        // Pump reliable retransmits & ack heartbeats
        let remotes: Vec<PeerId> = self.peers.keys().copied().collect();
        for remote in remotes {
            let mut to_send = Vec::new();
            if let Some(ps) = self.peers.get_mut(&remote) {
                let seq_t = &mut ps.seq;
                let batch = ps
                    .reliable
                    .collect_transmit_batch(now_us, 80_000, 16, |ch, fl| {
                        seq_t.next_outgoing_header(ch, fl, now_us, None)
                    });
                if ps.dirty_ack && batch.is_empty() {
                    ps.dirty_ack = false;
                    let hb = ps
                        .seq
                        .next_outgoing_header(CH_UNRELIABLE, FLAG_HEARTBEAT, now_us, None);
                    to_send.push((hb, Vec::new()));
                }
                for item in batch {
                    ps.dirty_ack = false;
                    to_send.push(item);
                }
            }
            for (hdr, body) in to_send {
                let _ = self.seal_and_send(remote, &hdr, &body);
            }
        }
    }

    fn disconnect(&mut self, peer: PeerId, _reason: DisconnectReason) {
        if let Some(addr) = self.peer_addrs.remove(&peer) {
            self.addr_to_peer.remove(&addr);
        }
        self.peers.remove(&peer);
    }

    fn peer_acked_baseline_tick(&self, peer: PeerId) -> u32 {
        self.peers
            .get(&peer)
            .map_or(0, |p| p.seq.acked_baseline_tick())
    }

    fn record_outgoing_snapshot_tick(&mut self, peer: PeerId, snapshot_tick: u32) {
        self.pending_snapshot_tick.insert(peer, snapshot_tick);
    }

    fn stats(&self) -> TransportStats {
        self.stats
    }
}

// ============================================================================
// 4. `QuicNetTransport` (`quinn` + `rustls` + `rcgen` RFC 9221 Unreliable Datagrams + Streams)
// ============================================================================

/// Self-signed dev / pinned-certificate material generated via `rcgen` (`TDD-006` §2).
#[derive(Clone, Debug)]
pub struct QuicDevCertificate {
    pub cert_der: Vec<u8>,
    pub key_pkcs8_der: Vec<u8>,
    pub cert_blake3_fingerprint: [u8; 32],
}

impl QuicDevCertificate {
    pub fn generate_self_signed(subject_alt_name: &str) -> Result<Self, NetError> {
        let certified = rcgen::generate_simple_self_signed(vec![subject_alt_name.to_string()])
            .map_err(|e| NetError::Transport(format!("rcgen failed: {e}")))?;
        let cert_der = certified.cert.der().to_vec();
        let key_pkcs8_der = certified.key_pair.serialize_der();
        let cert_blake3_fingerprint = *blake3::hash(&cert_der).as_bytes();
        Ok(Self {
            cert_der,
            key_pkcs8_der,
            cert_blake3_fingerprint,
        })
    }
}

#[derive(Debug)]
struct PinnedServerCertVerifier {
    pinned_blake3: Option<[u8; 32]>,
    supported: rustls::crypto::WebPkiSupportedAlgorithms,
}

impl rustls::client::danger::ServerCertVerifier for PinnedServerCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        if let Some(expected) = self.pinned_blake3 {
            let actual = *blake3::hash(end_entity.as_ref()).as_bytes();
            if actual != expected {
                return Err(rustls::Error::General(
                    "pinned QUIC server certificate fingerprint mismatch".into(),
                ));
            }
        }
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.supported)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.supported)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.supported.supported_schemes()
    }
}

#[allow(deprecated)]
fn ring_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

type SharedQuicConnMap =
    Arc<tokio::sync::Mutex<BTreeMap<PeerId, (quinn::Connection, Option<quinn::SendStream>)>>>;

enum QuicOutboundCmd {
    Send {
        to: PeerId,
        channel: u8,
        header: PacketHeader,
        payload: Vec<u8>,
    },
    Disconnect(PeerId),
    Shutdown,
}

/// Production `quinn` + `rustls` QUIC [`NetTransport`] (`TDD-006` §2 & §7 Risk #7):
/// - **Channel `0`:** RFC 9221 QUIC Unreliable Datagrams (`0` Head-of-Line blocking!)
/// - **Channel `1`:** Persistent Reliable Ordered QUIC stream
/// - **Channel `2`:** Independent per-message Reliable Unordered QUIC uni-streams
/// - **Channel `3`:** `lz4_flex`-compressed Bulk QUIC uni-streams
pub struct QuicNetTransport {
    local_peer: PeerId,
    bound_addr: SocketAddr,
    cert_fingerprint: [u8; 32],
    boot_instant: Instant,
    cmd_tx: Sender<QuicOutboundCmd>,
    evt_rx: Receiver<TransportEvent>,
    shutdown: Arc<AtomicBool>,
    bytes_sent_shared: Arc<AtomicU64>,
    bytes_recv_shared: Arc<AtomicU64>,
    pkts_sent_shared: Arc<AtomicU64>,
    pkts_recv_shared: Arc<AtomicU64>,
    seq_by_peer: BTreeMap<PeerId, SequenceTracker>,
    pending_snapshot_tick: BTreeMap<PeerId, u32>,
    worker_thread: Option<std::thread::JoinHandle<()>>,
}

impl QuicNetTransport {
    /// Starts an authoritative QUIC server endpoint on `bind_addr` with RFC 9221 Datagrams enabled.
    pub fn bind_server(
        bind_addr: SocketAddr,
        cert: QuicDevCertificate,
    ) -> Result<Self, NetError> {
        let provider = ring_crypto_provider();
        let cert_der = rustls::pki_types::CertificateDer::from(cert.cert_der);
        let key_der = rustls::pki_types::PrivateKeyDer::Pkcs8(
            rustls::pki_types::PrivatePkcs8KeyDer::from(cert.key_pkcs8_der),
        );
        let mut rustls_srv = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| NetError::Transport(e.to_string()))?
            .with_no_client_auth()
            .with_single_cert(vec![cert_der], key_der)
            .map_err(|e| NetError::Transport(e.to_string()))?;
        rustls_srv.alpn_protocols = vec![b"sag-v2".to_vec()];

        let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(rustls_srv)
            .map_err(|e| NetError::Transport(e.to_string()))?;
        let mut server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
        let mut transport_cfg = quinn::TransportConfig::default();
        transport_cfg.datagram_receive_buffer_size(Some(2 * 1024 * 1024));
        transport_cfg.datagram_send_buffer_size(2 * 1024 * 1024);
        transport_cfg.max_idle_timeout(Some(
            quinn::IdleTimeout::try_from(Duration::from_secs(15)).unwrap(),
        ));
        server_cfg.transport_config(Arc::new(transport_cfg));

        let (addr_tx, addr_rx) = crossbeam_channel::bounded::<Result<SocketAddr, String>>(1);
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded::<QuicOutboundCmd>();
        let (evt_tx, evt_rx) = crossbeam_channel::unbounded::<TransportEvent>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let bytes_sent = Arc::new(AtomicU64::new(0));
        let bytes_recv = Arc::new(AtomicU64::new(0));
        let pkts_sent = Arc::new(AtomicU64::new(0));
        let pkts_recv = Arc::new(AtomicU64::new(0));
        let bs_bg = Arc::clone(&bytes_sent);
        let br_bg = Arc::clone(&bytes_recv);
        let ps_bg = Arc::clone(&pkts_sent);
        let pr_bg = Arc::clone(&pkts_recv);

        let handle = std::thread::Builder::new()
            .name("sag-quic-server".into())
            .spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                else {
                    let _ = addr_tx.send(Err("failed to build tokio runtime".into()));
                    return;
                };
                rt.block_on(async move {
                    let endpoint = match quinn::Endpoint::server(server_cfg, bind_addr) {
                        Ok(ep) => ep,
                        Err(e) => {
                            let _ = addr_tx.send(Err(e.to_string()));
                            return;
                        }
                    };
                    let Ok(actual_addr) = endpoint.local_addr() else {
                        let _ = addr_tx.send(Err("local_addr failed".into()));
                        return;
                    };
                    let _ = addr_tx.send(Ok(actual_addr));

                    let conns: SharedQuicConnMap =
                        Arc::new(tokio::sync::Mutex::new(BTreeMap::new()));
                    let next_pid = Arc::new(AtomicU64::new(1));

                    // Accept incoming QUIC peers
                    let ep_accept = endpoint.clone();
                    let conns_accept = Arc::clone(&conns);
                    let evt_accept = evt_tx.clone();
                    let br_acc = Arc::clone(&br_bg);
                    let pr_acc = Arc::clone(&pr_bg);
                    tokio::spawn(async move {
                        while let Some(incoming) = ep_accept.accept().await {
                            let pid_num = next_pid.fetch_add(1, Ordering::Relaxed) as u32;
                            let pid = PeerId(pid_num);
                            let conns_inner = Arc::clone(&conns_accept);
                            let evt_inner = evt_accept.clone();
                            let br_i = Arc::clone(&br_acc);
                            let pr_i = Arc::clone(&pr_acc);
                            tokio::spawn(async move {
                                if let Ok(conn) = incoming.await {
                                    let ch1_stream = conn.open_uni().await.ok();
                                    conns_inner.lock().await.insert(pid, (conn.clone(), ch1_stream));
                                    let _ = evt_inner.send(TransportEvent::PeerConnected(pid));
                                    spawn_quic_connection_readers(conn, pid, evt_inner, br_i, pr_i);
                                }
                            });
                        }
                    });

                    // Pump outbound commands
                    pump_quic_outbound_loop(&cmd_rx, &shutdown_bg, &conns, &bs_bg, &ps_bg).await;
                    endpoint.close(0u32.into(), b"shutdown");
                });
            })?;

        let actual_addr = addr_rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|e| NetError::Transport(format!("QUIC server init timeout: {e}")))?
            .map_err(NetError::Transport)?;

        Ok(Self {
            local_peer: PeerId::SERVER,
            bound_addr: actual_addr,
            cert_fingerprint: cert.cert_blake3_fingerprint,
            boot_instant: Instant::now(),
            cmd_tx,
            evt_rx,
            shutdown,
            bytes_sent_shared: bytes_sent,
            bytes_recv_shared: bytes_recv,
            pkts_sent_shared: pkts_sent,
            pkts_recv_shared: pkts_recv,
            seq_by_peer: BTreeMap::new(),
            pending_snapshot_tick: BTreeMap::new(),
            worker_thread: Some(handle),
        })
    }

    /// Connects a QUIC client endpoint to `server_addr`, verifying `pinned_cert_blake3` when provided.
    pub fn connect_client(
        local_peer: PeerId,
        server_addr: SocketAddr,
        pinned_cert_blake3: Option<[u8; 32]>,
    ) -> Result<Self, NetError> {
        let provider = ring_crypto_provider();
        let supported = provider.signature_verification_algorithms;
        let verifier = Arc::new(PinnedServerCertVerifier {
            pinned_blake3: pinned_cert_blake3,
            supported,
        });
        let mut rustls_cli = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| NetError::Transport(e.to_string()))?
            .dangerous()
            .with_custom_certificate_verifier(verifier)
            .with_no_client_auth();
        rustls_cli.alpn_protocols = vec![b"sag-v2".to_vec()];

        let quic_cli = quinn::crypto::rustls::QuicClientConfig::try_from(rustls_cli)
            .map_err(|e| NetError::Transport(e.to_string()))?;
        let mut client_cfg = quinn::ClientConfig::new(Arc::new(quic_cli));
        let mut transport_cfg = quinn::TransportConfig::default();
        transport_cfg.datagram_receive_buffer_size(Some(2 * 1024 * 1024));
        transport_cfg.datagram_send_buffer_size(2 * 1024 * 1024);
        client_cfg.transport_config(Arc::new(transport_cfg));

        let (ready_tx, ready_rx) = crossbeam_channel::bounded::<Result<SocketAddr, String>>(1);
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded::<QuicOutboundCmd>();
        let (evt_tx, evt_rx) = crossbeam_channel::unbounded::<TransportEvent>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let bytes_sent = Arc::new(AtomicU64::new(0));
        let bytes_recv = Arc::new(AtomicU64::new(0));
        let pkts_sent = Arc::new(AtomicU64::new(0));
        let pkts_recv = Arc::new(AtomicU64::new(0));
        let bs_bg = Arc::clone(&bytes_sent);
        let br_bg = Arc::clone(&bytes_recv);
        let ps_bg = Arc::clone(&pkts_sent);
        let pr_bg = Arc::clone(&pkts_recv);

        let handle = std::thread::Builder::new()
            .name("sag-quic-client".into())
            .spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(1)
                    .enable_all()
                    .build()
                else {
                    let _ = ready_tx.send(Err("failed to build tokio runtime".into()));
                    return;
                };
                rt.block_on(async move {
                    let bind_any: SocketAddr = if server_addr.is_ipv6() {
                        "[::]:0".parse().unwrap()
                    } else {
                        "127.0.0.1:0".parse().unwrap()
                    };
                    let mut endpoint = match quinn::Endpoint::client(bind_any) {
                        Ok(ep) => ep,
                        Err(e) => {
                            let _ = ready_tx.send(Err(e.to_string()));
                            return;
                        }
                    };
                    endpoint.set_default_client_config(client_cfg);
                    let connecting = match endpoint.connect(server_addr, "localhost") {
                        Ok(c) => c,
                        Err(e) => {
                            let _ = ready_tx.send(Err(e.to_string()));
                            return;
                        }
                    };
                    let conn = match tokio::time::timeout(Duration::from_millis(1_500), connecting).await {
                        Ok(Ok(c)) => c,
                        Ok(Err(e)) => {
                            endpoint.close(0u32.into(), b"connect_err");
                            let _ = ready_tx.send(Err(e.to_string()));
                            return;
                        }
                        Err(_) => {
                            endpoint.close(0u32.into(), b"connect_timeout");
                            let _ = ready_tx.send(Err("QUIC handshake timed out".into()));
                            return;
                        }
                    };
                    let local_a = endpoint.local_addr().unwrap_or(bind_any);
                    let ch1_stream = conn.open_uni().await.ok();
                    let conns: SharedQuicConnMap =
                        Arc::new(tokio::sync::Mutex::new(BTreeMap::new()));
                    conns
                        .lock()
                        .await
                        .insert(PeerId::SERVER, (conn.clone(), ch1_stream));
                    let _ = evt_tx.send(TransportEvent::PeerConnected(PeerId::SERVER));
                    spawn_quic_connection_readers(conn, PeerId::SERVER, evt_tx, br_bg, pr_bg);
                    let _ = ready_tx.send(Ok(local_a));

                    pump_quic_outbound_loop(&cmd_rx, &shutdown_bg, &conns, &bs_bg, &ps_bg).await;
                    endpoint.close(0u32.into(), b"client_shutdown");
                });
            })?;

        let bound_addr = ready_rx
            .recv_timeout(Duration::from_secs(2))
            .map_err(|e| NetError::Transport(format!("QUIC client connect timeout: {e}")))?
            .map_err(NetError::Transport)?;

        Ok(Self {
            local_peer,
            bound_addr,
            cert_fingerprint: pinned_cert_blake3.unwrap_or([0; 32]),
            boot_instant: Instant::now(),
            cmd_tx,
            evt_rx,
            shutdown,
            bytes_sent_shared: bytes_sent,
            bytes_recv_shared: bytes_recv,
            pkts_sent_shared: pkts_sent,
            pkts_recv_shared: pkts_recv,
            seq_by_peer: BTreeMap::new(),
            pending_snapshot_tick: BTreeMap::new(),
            worker_thread: Some(handle),
        })
    }

    #[inline]
    pub const fn bound_addr(&self) -> SocketAddr {
        self.bound_addr
    }

    #[inline]
    pub const fn cert_fingerprint(&self) -> [u8; 32] {
        self.cert_fingerprint
    }
}

impl Drop for QuicNetTransport {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = self.cmd_tx.send(QuicOutboundCmd::Shutdown);
        if let Some(h) = self.worker_thread.take() {
            let _ = h.join();
        }
    }
}

fn spawn_quic_connection_readers(
    conn: quinn::Connection,
    from_peer: PeerId,
    evt_tx: Sender<TransportEvent>,
    bytes_recv: Arc<AtomicU64>,
    pkts_recv: Arc<AtomicU64>,
) {
    // 1. RFC 9221 Unreliable Datagram reader (Channel 0)
    let c_dgram = conn.clone();
    let tx_dgram = evt_tx.clone();
    let br_d = Arc::clone(&bytes_recv);
    let pr_d = Arc::clone(&pkts_recv);
    tokio::spawn(async move {
        while let Ok(bytes) = c_dgram.read_datagram().await {
            if let Ok((hdr, body)) = PacketHeader::decode_wire(&bytes) {
                br_d.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                pr_d.fetch_add(1, Ordering::Relaxed);
                let _ = tx_dgram.send(TransportEvent::Packet {
                    from: from_peer,
                    channel: hdr.channel_id,
                    flags: hdr.flags,
                    header: hdr,
                    payload: body.to_vec(),
                });
            }
        }
        let _ = tx_dgram.send(TransportEvent::PeerDisconnected(
            from_peer,
            DisconnectReason::Graceful,
        ));
    });

    // 2. Unidirectional stream acceptor (Persistent Ch 1 Ordered + Independent Ch 2 Unordered + Ch 3 Bulk Compressed)
    tokio::spawn(async move {
        while let Ok(mut recv_stream) = conn.accept_uni().await {
            let tx_s = evt_tx.clone();
            let br_s = Arc::clone(&bytes_recv);
            let pr_s = Arc::clone(&pkts_recv);
            tokio::spawn(async move {
                loop {
                    let mut len_buf = [0u8; 4];
                    if recv_stream.read_exact(&mut len_buf).await.is_err() {
                        break;
                    }
                    let frame_len = u32::from_le_bytes(len_buf) as usize;
                    if !(PACKET_HEADER_BYTES..=16 * 1024 * 1024).contains(&frame_len) {
                        break;
                    }
                    let mut frame = vec![0u8; frame_len];
                    if recv_stream.read_exact(&mut frame).await.is_err() {
                        break;
                    }
                    if frame.len() < PACKET_HEADER_BYTES {
                        continue;
                    }
                    let magic = u16::from_le_bytes([frame[0], frame[1]]);
                    if magic != crate::packet::PACKET_MAGIC_V2 {
                        continue;
                    }
                    let flags = frame[2];
                    let channel = frame[3];
                    let hdr = PacketHeader {
                        magic_ver: magic,
                        flags,
                        channel_id: channel,
                        packet_seq: u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]),
                        ack_seq: u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]),
                        ack_bits: u32::from_le_bytes([frame[12], frame[13], frame[14], frame[15]]),
                    };
                    let raw_body = &frame[PACKET_HEADER_BYTES..];
                    let decoded_payload = if (flags & FLAG_COMPRESSED) != 0 {
                        match lz4_flex::decompress_size_prepended(raw_body) {
                            Ok(v) => v,
                            Err(_) => continue,
                        }
                    } else {
                        raw_body.to_vec()
                    };
                    br_s.fetch_add(frame.len() as u64, Ordering::Relaxed);
                    pr_s.fetch_add(1, Ordering::Relaxed);
                    let _ = tx_s.send(TransportEvent::Packet {
                        from: from_peer,
                        channel,
                        flags: flags & !FLAG_COMPRESSED,
                        header: hdr,
                        payload: decoded_payload,
                    });
                }
            });
        }
    });
}

async fn pump_quic_outbound_loop(
    cmd_rx: &Receiver<QuicOutboundCmd>,
    shutdown: &AtomicBool,
    conns: &SharedQuicConnMap,
    bytes_sent: &AtomicU64,
    pkts_sent: &AtomicU64,
) {
    while !shutdown.load(Ordering::Relaxed) {
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                QuicOutboundCmd::Shutdown => return,
                QuicOutboundCmd::Disconnect(pid) => {
                    if let Some((c, _)) = conns.lock().await.remove(&pid) {
                        c.close(0u32.into(), b"disconnect");
                    }
                }
                QuicOutboundCmd::Send {
                    to,
                    channel,
                    mut header,
                    payload,
                } => {
                    let mut guard = conns.lock().await;
                    let Some((conn, ch1_opt)) = guard.get_mut(&to) else {
                        continue;
                    };
                    if channel == CH_UNRELIABLE {
                        // RFC 9221 Unreliable Datagram!
                        if let Ok(wire) = header.encode_wire(&payload) {
                            if conn.send_datagram(wire.clone().into()).is_ok() {
                                bytes_sent.fetch_add(wire.len() as u64, Ordering::Relaxed);
                                pkts_sent.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    } else if channel == CH_RELIABLE_ORDERED {
                        // Persistent Ordered QUIC stream
                        let mut frame = Vec::with_capacity(4 + PACKET_HEADER_BYTES + payload.len());
                        let body_len = (PACKET_HEADER_BYTES + payload.len()) as u32;
                        frame.extend_from_slice(&body_len.to_le_bytes());
                        frame.extend_from_slice(&header.magic_ver.to_le_bytes());
                        frame.push(header.flags);
                        frame.push(header.channel_id);
                        frame.extend_from_slice(&header.packet_seq.to_le_bytes());
                        frame.extend_from_slice(&header.ack_seq.to_le_bytes());
                        frame.extend_from_slice(&header.ack_bits.to_le_bytes());
                        frame.extend_from_slice(&payload);
                        if ch1_opt.is_none() {
                            *ch1_opt = conn.open_uni().await.ok();
                        }
                        if let Some(ref mut s) = ch1_opt {
                            if s.write_all(&frame).await.is_ok() {
                                bytes_sent.fetch_add(frame.len() as u64, Ordering::Relaxed);
                                pkts_sent.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    } else {
                        // Channel 2 (Unordered uni-stream per cue) or Channel 3 (lz4_flex Bulk uni-stream)
                        let body_bytes = if channel == CH_BULK_COMPRESSED {
                            header.flags |= FLAG_COMPRESSED;
                            lz4_flex::compress_prepend_size(&payload)
                        } else {
                            payload
                        };
                        let c_clone = conn.clone();
                        let bs_len = (4 + PACKET_HEADER_BYTES + body_bytes.len()) as u64;
                        let mut frame =
                            Vec::with_capacity(4 + PACKET_HEADER_BYTES + body_bytes.len());
                        let inner_len = (PACKET_HEADER_BYTES + body_bytes.len()) as u32;
                        frame.extend_from_slice(&inner_len.to_le_bytes());
                        frame.extend_from_slice(&header.magic_ver.to_le_bytes());
                        frame.push(header.flags);
                        frame.push(header.channel_id);
                        frame.extend_from_slice(&header.packet_seq.to_le_bytes());
                        frame.extend_from_slice(&header.ack_seq.to_le_bytes());
                        frame.extend_from_slice(&header.ack_bits.to_le_bytes());
                        frame.extend_from_slice(&body_bytes);
                        bytes_sent.fetch_add(bs_len, Ordering::Relaxed);
                        pkts_sent.fetch_add(1, Ordering::Relaxed);
                        tokio::spawn(async move {
                            if let Ok(mut uni) = c_clone.open_uni().await {
                                let _ = uni.write_all(&frame).await;
                                let _ = uni.finish();
                            }
                        });
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

impl NetTransport for QuicNetTransport {
    fn local_peer(&self) -> PeerId {
        self.local_peer
    }

    fn send_packet(
        &mut self,
        to: PeerId,
        channel: u8,
        flags: u8,
        payload: &[u8],
    ) -> Result<usize, NetError> {
        if channel > CH_BULK_COMPRESSED {
            return Err(NetError::InvalidChannel(channel));
        }
        if channel == CH_UNRELIABLE && payload.len() > MAX_DATAGRAM_PAYLOAD_BYTES {
            return Err(NetError::MtuExceeded(PACKET_HEADER_BYTES + payload.len()));
        }
        let now_us = self.boot_instant.elapsed().as_micros() as u64;
        let snap_t = if channel == CH_UNRELIABLE {
            self.pending_snapshot_tick.remove(&to)
        } else {
            None
        };
        let header = self
            .seq_by_peer
            .entry(to)
            .or_default()
            .next_outgoing_header(channel, flags, now_us, snap_t);
        let total = PACKET_HEADER_BYTES + payload.len();
        self.cmd_tx
            .send(QuicOutboundCmd::Send {
                to,
                channel,
                header,
                payload: payload.to_vec(),
            })
            .map_err(|e| NetError::Transport(e.to_string()))?;
        Ok(total)
    }

    fn poll_events(&mut self, out: &mut Vec<TransportEvent>) {
        let now_us = self.boot_instant.elapsed().as_micros() as u64;
        while let Ok(ev) = self.evt_rx.try_recv() {
            if let TransportEvent::Packet {
                from, ref header, ..
            } = ev
            {
                let _ = self
                    .seq_by_peer
                    .entry(from)
                    .or_default()
                    .on_incoming_header(header, now_us);
            }
            out.push(ev);
        }
    }

    fn disconnect(&mut self, peer: PeerId, _reason: DisconnectReason) {
        self.seq_by_peer.remove(&peer);
        let _ = self.cmd_tx.send(QuicOutboundCmd::Disconnect(peer));
    }

    fn peer_acked_baseline_tick(&self, peer: PeerId) -> u32 {
        self.seq_by_peer
            .get(&peer)
            .map_or(0, SequenceTracker::acked_baseline_tick)
    }

    fn record_outgoing_snapshot_tick(&mut self, peer: PeerId, snapshot_tick: u32) {
        self.pending_snapshot_tick.insert(peer, snapshot_tick);
    }

    fn stats(&self) -> TransportStats {
        let first_seq = self.seq_by_peer.values().next();
        TransportStats {
            packets_sent: self.pkts_sent_shared.load(Ordering::Relaxed),
            packets_received: self.pkts_recv_shared.load(Ordering::Relaxed),
            bytes_sent: self.bytes_sent_shared.load(Ordering::Relaxed),
            bytes_received: self.bytes_recv_shared.load(Ordering::Relaxed),
            packets_dropped_sim: 0,
            packets_reordered_sim: 0,
            srtt_ms: first_seq.map_or(0.0, SequenceTracker::srtt_ms),
            jitter_ms: first_seq.map_or(0.0, SequenceTracker::jitter_ms),
            loss_rate: first_seq.map_or(0.0, SequenceTracker::loss_rate),
        }
    }
}
