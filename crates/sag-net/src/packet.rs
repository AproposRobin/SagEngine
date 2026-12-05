//! 16-Byte Wire `PacketHeader`, 32-Packet Sliding Ack Tracker, `<= 1,200 B` MTU Splitter,
//! `lz4_flex` Channel-3 Bulk Codec, and Reliable Retransmission Layer (`TDD-006` §2–§3).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bytemuck::{Pod, Zeroable};
use sag_sdk::InputFrame;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use thiserror::Error;

/// Canonical wire magic & protocol version (`0x5347` = `"SG"` v2, `TDD-006` §3).
pub const PACKET_MAGIC_V2: u16 = 0x5347;

/// Exact wire header byte size (`16` bytes LE).
pub const PACKET_HEADER_BYTES: usize = 16;

/// Hard maximum wire packet size safe below IPv6 1,280-byte minimum MTU (`1,200` bytes).
pub const MAX_WIRE_MTU_BYTES: usize = 1_200;

/// Maximum payload carried inside a single wire datagram (`1,200 - 16 = 1,184` bytes).
pub const MAX_DATAGRAM_PAYLOAD_BYTES: usize = MAX_WIRE_MTU_BYTES - PACKET_HEADER_BYTES;

/// Maximum fragment chunk data size (`1,024` bytes) leaving room for fragment envelope headers.
pub const MAX_FRAGMENT_DATA_BYTES: usize = 1_024;

/// Per-peer cap on concurrent incomplete fragmented messages to prevent memory-exhaustion DoS.
pub const MAX_INFLIGHT_FRAGMENTS_PER_PEER: usize = 64;

/// Channel 0: Unreliable Sequenced (`InputBundle` & `DeltaSnapshot`; QUIC RFC 9221 Datagrams).
pub const CH_UNRELIABLE: u8 = 0;
/// Channel 1: Reliable Ordered (Spawns/Despawns, `Possess`/`Unpossess`, `MatchState`, `ConfigPatch`).
pub const CH_RELIABLE_ORDERED: u8 = 1;
/// Channel 2: Reliable Unordered (One-shot gameplay cues: damage confirms, audio/VFX, terrain craters).
pub const CH_RELIABLE_UNORDERED: u8 = 2;
/// Channel 3: Bulk `lz4_flex`-Compressed Reliable (Hot-Join & streamed `WorldCell` CoW baselines).
pub const CH_BULK_COMPRESSED: u8 = 3;

/// Header flag: payload is `lz4_flex` compressed.
pub const FLAG_COMPRESSED: u8 = 1 << 0;
/// Header flag: payload is an indexed MTU fragment.
pub const FLAG_FRAGMENT: u8 = 1 << 1;
/// Header flag: 2-RTT cookie/schema handshake control frame.
pub const FLAG_HANDSHAKE: u8 = 1 << 2;
/// Header flag: intra-cluster `sag-net-mesh` Ghost Halo / Authority Handoff frame.
pub const FLAG_MESH_INTERNAL: u8 = 1 << 3;
/// Header flag: keepalive / ack-only heartbeat datagram.
pub const FLAG_HEARTBEAT: u8 = 1 << 4;
/// Header flag: carries reliable message sequence envelope for UDP/SimNet/Loopback retransmission.
pub const FLAG_RELIABLE_ENVELOPE: u8 = 1 << 5;

/// Network peer identifier (`PeerId(0)` = authoritative server / gateway).
#[repr(transparent)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable, Serialize,
    Deserialize,
)]
pub struct PeerId(pub u32);

impl PeerId {
    pub const SERVER: Self = Self(0);
    pub const INVALID: Self = Self(u32::MAX);

    #[inline]
    pub const fn is_server(self) -> bool {
        self.0 == 0
    }
}

/// Errors produced by `sag-net` framing, codecs, handshakes, and transports.
#[derive(Debug, Error)]
pub enum NetError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("packet size {0} exceeds 1,200 B wire MTU ceiling")]
    MtuExceeded(usize),

    #[error("invalid packet header or magic (got 0x{0:04x})")]
    InvalidHeader(u16),

    #[error("invalid channel id {0} (expected 0..=3)")]
    InvalidChannel(u8),

    #[error("AEAD encryption/authentication failed")]
    CryptoAuthFailed,

    #[error("LZ4 decompression failed: {0}")]
    DecompressFailed(String),

    #[error("codec / bit-unpack error: {0}")]
    Codec(String),

    #[error("peer {0:?} disconnected or unknown")]
    UnknownPeer(PeerId),

    #[error("transport error: {0}")]
    Transport(String),
}

/// Canonical 16-byte wire header (`TDD-006` §3).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct PacketHeader {
    pub magic_ver: u16,
    pub flags: u8,
    pub channel_id: u8,
    pub packet_seq: u32,
    pub ack_seq: u32,
    pub ack_bits: u32,
}

const _: () = assert!(std::mem::size_of::<PacketHeader>() == PACKET_HEADER_BYTES);

impl PacketHeader {
    #[inline]
    pub const fn new(
        channel_id: u8,
        flags: u8,
        packet_seq: u32,
        ack_seq: u32,
        ack_bits: u32,
    ) -> Self {
        Self {
            magic_ver: PACKET_MAGIC_V2.to_le(),
            flags,
            channel_id,
            packet_seq: packet_seq.to_le(),
            ack_seq: ack_seq.to_le(),
            ack_bits: ack_bits.to_le(),
        }
    }

    pub fn encode_wire(&self, payload: &[u8]) -> Result<Vec<u8>, NetError> {
        if self.channel_id > CH_BULK_COMPRESSED {
            return Err(NetError::InvalidChannel(self.channel_id));
        }
        if payload.len() > MAX_DATAGRAM_PAYLOAD_BYTES {
            return Err(NetError::MtuExceeded(PACKET_HEADER_BYTES + payload.len()));
        }
        let mut out = Vec::with_capacity(PACKET_HEADER_BYTES + payload.len());
        out.extend_from_slice(&self.magic_ver.to_le_bytes());
        out.push(self.flags);
        out.push(self.channel_id);
        out.extend_from_slice(&self.packet_seq.to_le_bytes());
        out.extend_from_slice(&self.ack_seq.to_le_bytes());
        out.extend_from_slice(&self.ack_bits.to_le_bytes());
        out.extend_from_slice(payload);
        Ok(out)
    }

    pub fn decode_wire(bytes: &[u8]) -> Result<(Self, &[u8]), NetError> {
        if bytes.len() < PACKET_HEADER_BYTES {
            return Err(NetError::InvalidHeader(0));
        }
        if bytes.len() > MAX_WIRE_MTU_BYTES {
            return Err(NetError::MtuExceeded(bytes.len()));
        }
        let magic_ver = u16::from_le_bytes([bytes[0], bytes[1]]);
        if magic_ver != PACKET_MAGIC_V2 {
            return Err(NetError::InvalidHeader(magic_ver));
        }
        let flags = bytes[2];
        let channel_id = bytes[3];
        if channel_id > CH_BULK_COMPRESSED {
            return Err(NetError::InvalidChannel(channel_id));
        }
        let packet_seq = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let ack_seq = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let ack_bits = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        Ok((
            Self {
                magic_ver,
                flags,
                channel_id,
                packet_seq,
                ack_seq,
                ack_bits,
            },
            &bytes[PACKET_HEADER_BYTES..],
        ))
    }

    /// Returns `true` if `candidate_seq` is acknowledged by `(self.ack_seq, self.ack_bits)`.
    #[inline]
    pub fn acknowledges(&self, candidate_seq: u32) -> bool {
        if candidate_seq == self.ack_seq {
            return true;
        }
        let diff = self.ack_seq.wrapping_sub(candidate_seq);
        if (1..=32).contains(&diff) {
            let bit = 1u32 << (diff - 1);
            (self.ack_bits & bit) != 0
        } else {
            false
        }
    }
}

/// RFC 1982 wrap-safe 32-bit sequence comparison (`a > b`).
#[inline]
pub const fn seq_gt(a: u32, b: u32) -> bool {
    let diff = a.wrapping_sub(b);
    diff > 0 && diff < 0x8000_0000
}

#[derive(Copy, Clone, Debug, Default)]
struct SentPacketRecord {
    seq: u32,
    sent_time_us: u64,
    snapshot_tick: Option<u32>,
    acked: bool,
}

/// Per-peer 32-packet sliding window sequence/ack tracker driving RTT, jitter, packet loss,
/// and `QuantizedBaselineRing` baseline acks (`TDD-006` §3).
#[derive(Clone, Debug)]
pub struct SequenceTracker {
    next_local_seq: u32,
    has_remote_seq: bool,
    highest_remote_seq: u32,
    remote_recv_bits: u32,
    sent_ring: [SentPacketRecord; 128],
    acked_baseline_tick: u32,
    srtt_ms: f32,
    jitter_ms: f32,
    loss_ewma: f32,
    packets_sent: u64,
    packets_acked: u64,
}

impl Default for SequenceTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl SequenceTracker {
    pub fn new() -> Self {
        Self {
            next_local_seq: 1,
            has_remote_seq: false,
            highest_remote_seq: 0,
            remote_recv_bits: 0,
            sent_ring: [SentPacketRecord::default(); 128],
            acked_baseline_tick: 0,
            srtt_ms: 0.0,
            jitter_ms: 0.0,
            loss_ewma: 0.0,
            packets_sent: 0,
            packets_acked: 0,
        }
    }

    #[inline]
    pub const fn srtt_ms(&self) -> f32 {
        self.srtt_ms
    }

    #[inline]
    pub const fn jitter_ms(&self) -> f32 {
        self.jitter_ms
    }

    #[inline]
    pub const fn loss_rate(&self) -> f32 {
        self.loss_ewma
    }

    #[inline]
    pub const fn acked_baseline_tick(&self) -> u32 {
        self.acked_baseline_tick
    }

    /// Allocates the next outgoing [`PacketHeader`] and records `sent_time_us` + optional `snapshot_tick`.
    pub fn next_outgoing_header(
        &mut self,
        channel_id: u8,
        flags: u8,
        sent_time_us: u64,
        snapshot_tick: Option<u32>,
    ) -> PacketHeader {
        let seq = self.next_local_seq;
        self.next_local_seq = self.next_local_seq.wrapping_add(1);
        if self.next_local_seq == 0 {
            self.next_local_seq = 1;
        }
        let slot = (seq as usize) & 127;
        let prev = self.sent_ring[slot];
        if prev.seq != 0 && !prev.acked {
            self.loss_ewma = self.loss_ewma * 0.96 + 0.04;
        }
        self.sent_ring[slot] = SentPacketRecord {
            seq,
            sent_time_us,
            snapshot_tick,
            acked: false,
        };
        self.packets_sent += 1;

        PacketHeader::new(
            channel_id,
            flags,
            seq,
            self.highest_remote_seq,
            self.remote_recv_bits,
        )
    }

    /// Processes an incoming [`PacketHeader`], updating sliding `ack_bits` and returning all newly
    /// acknowledged local `packet_seq` values. Returns `false` if `header.packet_seq` is a duplicate.
    pub fn on_incoming_header(
        &mut self,
        header: &PacketHeader,
        now_us: u64,
    ) -> (bool, SmallVec<[u32; 8]>) {
        // 1. Update our receive mask for `header.packet_seq`
        let is_new = if !self.has_remote_seq {
            self.has_remote_seq = true;
            self.highest_remote_seq = header.packet_seq;
            self.remote_recv_bits = 0;
            true
        } else if seq_gt(header.packet_seq, self.highest_remote_seq) {
            let shift = header.packet_seq.wrapping_sub(self.highest_remote_seq);
            if shift >= 32 {
                self.remote_recv_bits = if shift == 32 { 1u32 << 31 } else { 0 };
            } else {
                self.remote_recv_bits = (self.remote_recv_bits << shift) | (1u32 << (shift - 1));
            }
            self.highest_remote_seq = header.packet_seq;
            true
        } else if header.packet_seq == self.highest_remote_seq {
            false
        } else {
            let diff = self.highest_remote_seq.wrapping_sub(header.packet_seq);
            if (1..=32).contains(&diff) {
                let bit = 1u32 << (diff - 1);
                let fresh = (self.remote_recv_bits & bit) == 0;
                self.remote_recv_bits |= bit;
                fresh
            } else {
                false
            }
        };

        // 2. Process remote acks (`header.ack_seq` + `header.ack_bits`)
        let mut newly_acked = SmallVec::new();
        if header.ack_seq != 0 {
            for offset in 0..=32u32 {
                let cand_seq = header.ack_seq.wrapping_sub(offset);
                if cand_seq == 0 {
                    continue;
                }
                let is_acked = if offset == 0 {
                    true
                } else {
                    (header.ack_bits & (1u32 << (offset - 1))) != 0
                };
                if !is_acked {
                    continue;
                }
                let slot = (cand_seq as usize) & 127;
                let rec = &mut self.sent_ring[slot];
                if rec.seq == cand_seq && !rec.acked {
                    rec.acked = true;
                    self.packets_acked += 1;
                    self.loss_ewma *= 0.98;
                    newly_acked.push(cand_seq);

                    if let Some(snap_t) = rec.snapshot_tick {
                        if seq_gt(snap_t, self.acked_baseline_tick) || self.acked_baseline_tick == 0
                        {
                            self.acked_baseline_tick = snap_t;
                        }
                    }

                    // Measure RTT strictly on the direct `offset == 0` ack to avoid delayed-ack inflation
                    if offset == 0 && now_us >= rec.sent_time_us {
                        let sample_ms = (now_us - rec.sent_time_us) as f32 / 1000.0;
                        if self.srtt_ms <= 0.001 {
                            self.srtt_ms = sample_ms;
                        } else {
                            let err = (sample_ms - self.srtt_ms).abs();
                            self.jitter_ms = self.jitter_ms * 0.875 + err * 0.125;
                            self.srtt_ms = self.srtt_ms * 0.875 + sample_ms * 0.125;
                        }
                    }
                }
            }
        }

        (is_new, newly_acked)
    }
}

/// 3-tick redundant `InputFrame` upstream bundle (`<= 76 B` payload on Channel 0, `TDD-006` §3).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputBundle {
    pub frames: SmallVec<[InputFrame; 3]>,
}

impl InputBundle {
    pub fn from_recent(recent: &[InputFrame]) -> Self {
        let start = recent.len().saturating_sub(3);
        let mut frames = SmallVec::new();
        frames.extend_from_slice(&recent[start..]);
        Self { frames }
    }

    pub fn encode_bytes(&self) -> Vec<u8> {
        let count = self.frames.len().min(8) as u8;
        let mut out = Vec::with_capacity(4 + (count as usize) * InputFrame::SIZE_BYTES);
        out.push(0xA1); // InputBundle tag
        out.push(count);
        out.extend_from_slice(&[0u8; 2]);
        for f in self.frames.iter().take(count as usize) {
            out.extend_from_slice(bytemuck::bytes_of(f));
        }
        out
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        if bytes.len() < 4 || bytes[0] != 0xA1 {
            return Err(NetError::Codec("invalid InputBundle tag".into()));
        }
        let count = bytes[1] as usize;
        let needed = 4 + count * InputFrame::SIZE_BYTES;
        if bytes.len() < needed {
            return Err(NetError::Codec("truncated InputBundle".into()));
        }
        let mut frames = SmallVec::with_capacity(count);
        for i in 0..count {
            let off = 4 + i * InputFrame::SIZE_BYTES;
            let frame: InputFrame =
                bytemuck::pod_read_unaligned(&bytes[off..off + InputFrame::SIZE_BYTES]);
            frames.push(frame);
        }
        Ok(Self { frames })
    }
}

#[derive(Clone, Debug)]
struct PendingReliableMsg {
    msg_seq: u32,
    channel: u8,
    flags: u8,
    wire_payload: Vec<u8>,
    sent_packet_seqs: SmallVec<[u32; 4]>,
    last_sent_us: u64,
}

#[derive(Clone, Debug)]
struct InflightFragmentAssembly {
    msg_id: u32,
    total_frags: u16,
    received_count: u16,
    chunks: Vec<Option<Vec<u8>>>,
}

/// Reliable ordered (Ch 1), reliable unordered (Ch 2), and `lz4_flex` compressed bulk/fragmented (Ch 3)
/// state machine used over datagram transports (`UdpNetTransport`, `LoopbackNetTransport`, `SimNetBus`).
#[derive(Clone, Debug, Default)]
pub struct ReliableChannelEndpoint {
    next_ch1_ordered_seq: u32,
    next_ch3_bulk_seq: u32,
    next_unordered_msg_seq: u32,
    next_frag_group_id: u32,
    outbox: VecDeque<PendingReliableMsg>,
    expected_ch1_ordered_seq: u32,
    ch1_holdback: BTreeMap<u32, (u8, Vec<u8>)>,
    expected_ch3_bulk_seq: u32,
    ch3_holdback: BTreeMap<u32, (u8, Vec<u8>)>,
    unordered_seen: BTreeSet<u32>,
    unordered_seen_fifo: VecDeque<u32>,
    frag_assemblies: BTreeMap<u32, InflightFragmentAssembly>,
}

impl ReliableChannelEndpoint {
    pub fn new() -> Self {
        Self {
            next_ch1_ordered_seq: 1,
            next_ch3_bulk_seq: 1,
            next_unordered_msg_seq: 1,
            next_frag_group_id: 1,
            outbox: VecDeque::new(),
            expected_ch1_ordered_seq: 1,
            ch1_holdback: BTreeMap::new(),
            expected_ch3_bulk_seq: 1,
            ch3_holdback: BTreeMap::new(),
            unordered_seen: BTreeSet::new(),
            unordered_seen_fifo: VecDeque::new(),
            frag_assemblies: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn pending_count(&self) -> usize {
        self.outbox.len()
    }

    /// Enqueues a reliable message on `channel` (`1`, `2`, or `3`), automatically applying `lz4_flex`
    /// on Channel 3 and splitting payloads `> 1,024 B` into indexed MTU-safe fragments!
    pub fn enqueue_reliable(&mut self, channel: u8, extra_flags: u8, raw_payload: &[u8]) {
        let (body, comp_flag) = if channel == CH_BULK_COMPRESSED {
            (lz4_flex::compress_prepend_size(raw_payload), FLAG_COMPRESSED)
        } else {
            (raw_payload.to_vec(), 0)
        };

        if body.len() <= MAX_FRAGMENT_DATA_BYTES {
            self.push_single_reliable_frame(channel, extra_flags | comp_flag, &body);
        } else {
            let group_id = self.next_frag_group_id;
            self.next_frag_group_id = self.next_frag_group_id.wrapping_add(1).max(1);
            let chunks: Vec<&[u8]> = body.chunks(MAX_FRAGMENT_DATA_BYTES).collect();
            let total = chunks.len() as u16;
            for (idx, part) in chunks.into_iter().enumerate() {
                let mut frag_buf = Vec::with_capacity(8 + part.len());
                frag_buf.extend_from_slice(&group_id.to_le_bytes());
                frag_buf.extend_from_slice(&(idx as u16).to_le_bytes());
                frag_buf.extend_from_slice(&total.to_le_bytes());
                frag_buf.extend_from_slice(part);
                self.push_single_reliable_frame(
                    channel,
                    extra_flags | comp_flag | FLAG_FRAGMENT,
                    &frag_buf,
                );
            }
        }
    }

    fn push_single_reliable_frame(&mut self, channel: u8, flags: u8, chunk: &[u8]) {
        let msg_seq = if channel == CH_RELIABLE_ORDERED {
            let s = self.next_ch1_ordered_seq;
            self.next_ch1_ordered_seq = self.next_ch1_ordered_seq.wrapping_add(1).max(1);
            s
        } else if channel == CH_BULK_COMPRESSED {
            let s = self.next_ch3_bulk_seq;
            self.next_ch3_bulk_seq = self.next_ch3_bulk_seq.wrapping_add(1).max(1);
            s
        } else {
            let s = self.next_unordered_msg_seq;
            self.next_unordered_msg_seq = self.next_unordered_msg_seq.wrapping_add(1).max(1);
            s
        };
        let mut wire_payload = Vec::with_capacity(4 + chunk.len());
        wire_payload.extend_from_slice(&msg_seq.to_le_bytes());
        wire_payload.extend_from_slice(chunk);

        self.outbox.push_back(PendingReliableMsg {
            msg_seq,
            channel,
            flags: flags | FLAG_RELIABLE_ENVELOPE,
            wire_payload,
            sent_packet_seqs: SmallVec::new(),
            last_sent_us: 0,
        });
    }

    /// Marks any reliable messages carried in `acked_packet_seqs` as delivered and removes them from the retransmit queue.
    pub fn on_packets_acked(&mut self, acked_packet_seqs: &[u32]) {
        if acked_packet_seqs.is_empty() {
            return;
        }
        self.outbox.retain(|msg| {
            !msg.sent_packet_seqs
                .iter()
                .any(|pseq| acked_packet_seqs.contains(pseq))
        });
    }

    /// Collects unsent or RTO-expired reliable frames ready to transmit at `now_us` (`rto_us` e.g. `max(rtt * 1.25, 33_334)`).
    pub fn collect_transmit_batch(
        &mut self,
        now_us: u64,
        rto_us: u64,
        max_packets: usize,
        mut alloc_packet_seq: impl FnMut(u8, u8) -> PacketHeader,
    ) -> Vec<(PacketHeader, Vec<u8>)> {
        let mut out = Vec::new();
        for msg in &mut self.outbox {
            if out.len() >= max_packets {
                break;
            }
            let due = msg.sent_packet_seqs.is_empty()
                || now_us.saturating_sub(msg.last_sent_us) >= rto_us;
            if due {
                let hdr = alloc_packet_seq(msg.channel, msg.flags);
                if msg.sent_packet_seqs.len() >= 8 {
                    msg.sent_packet_seqs.remove(0);
                }
                msg.sent_packet_seqs.push(hdr.packet_seq);
                msg.last_sent_us = now_us;
                out.push((hdr, msg.wire_payload.clone()));
            }
        }
        let _ = self.outbox.front().map(|m| m.msg_seq);
        out
    }

    /// Ingests a reliable frame payload (`FLAG_RELIABLE_ENVELOPE`), performing ordered reassembly,
    /// fragment stitching, and `lz4_flex` decompression, returning complete `(channel, flags, message_bytes)`.
    pub fn ingest_reliable_frame(
        &mut self,
        channel: u8,
        flags: u8,
        payload: &[u8],
    ) -> Result<Vec<(u8, u8, Vec<u8>)>, NetError> {
        if payload.len() < 4 {
            return Err(NetError::Codec("truncated reliable envelope".into()));
        }
        let msg_seq = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
        let body = &payload[4..];

        let mut ready_frames: Vec<(u8, u8, Vec<u8>)> = Vec::new();
        if channel == CH_RELIABLE_ORDERED {
            if seq_gt(self.expected_ch1_ordered_seq, msg_seq) {
                return Ok(Vec::new());
            }
            self.ch1_holdback
                .entry(msg_seq)
                .or_insert_with(|| (flags, body.to_vec()));
            while let Some((f_flags, next_body)) =
                self.ch1_holdback.remove(&self.expected_ch1_ordered_seq)
            {
                self.expected_ch1_ordered_seq =
                    self.expected_ch1_ordered_seq.wrapping_add(1).max(1);
                ready_frames.push((channel, f_flags, next_body));
            }
        } else if channel == CH_BULK_COMPRESSED {
            if seq_gt(self.expected_ch3_bulk_seq, msg_seq) {
                return Ok(Vec::new());
            }
            self.ch3_holdback
                .entry(msg_seq)
                .or_insert_with(|| (flags, body.to_vec()));
            while let Some((f_flags, next_body)) =
                self.ch3_holdback.remove(&self.expected_ch3_bulk_seq)
            {
                self.expected_ch3_bulk_seq = self.expected_ch3_bulk_seq.wrapping_add(1).max(1);
                ready_frames.push((channel, f_flags, next_body));
            }
        } else {
            if !self.unordered_seen.insert(msg_seq) {
                return Ok(Vec::new());
            }
            self.unordered_seen_fifo.push_back(msg_seq);
            while self.unordered_seen_fifo.len() > 2048 {
                if let Some(old) = self.unordered_seen_fifo.pop_front() {
                    self.unordered_seen.remove(&old);
                }
            }
            ready_frames.push((channel, flags, body.to_vec()));
        }

        let mut completed = Vec::new();
        for (f_chan, f_flags, frame_bytes) in ready_frames {
            let stitched_opt = if (f_flags & FLAG_FRAGMENT) != 0 {
                self.ingest_fragment_part(&frame_bytes)?
            } else {
                Some(frame_bytes)
            };
            if let Some(stitched) = stitched_opt {
                let decoded = if (f_flags & FLAG_COMPRESSED) != 0 {
                    lz4_flex::decompress_size_prepended(&stitched)
                        .map_err(|e| NetError::DecompressFailed(e.to_string()))?
                } else {
                    stitched
                };
                completed.push((
                    f_chan,
                    f_flags & !(FLAG_FRAGMENT | FLAG_COMPRESSED | FLAG_RELIABLE_ENVELOPE),
                    decoded,
                ));
            }
        }
        Ok(completed)
    }

    fn ingest_fragment_part(&mut self, part: &[u8]) -> Result<Option<Vec<u8>>, NetError> {
        if part.len() < 8 {
            return Err(NetError::Codec("truncated fragment header".into()));
        }
        let group_id = u32::from_le_bytes([part[0], part[1], part[2], part[3]]);
        let idx = u16::from_le_bytes([part[4], part[5]]);
        let total = u16::from_le_bytes([part[6], part[7]]);
        if total == 0 || idx >= total || total > 4096 {
            return Err(NetError::Codec("invalid fragment bounds".into()));
        }
        if !self.frag_assemblies.contains_key(&group_id)
            && self.frag_assemblies.len() >= MAX_INFLIGHT_FRAGMENTS_PER_PEER
        {
            if let Some(&oldest) = self.frag_assemblies.keys().next() {
                self.frag_assemblies.remove(&oldest);
            }
        }
        let entry = self
            .frag_assemblies
            .entry(group_id)
            .or_insert_with(|| InflightFragmentAssembly {
                msg_id: group_id,
                total_frags: total,
                received_count: 0,
                chunks: vec![None; total as usize],
            });
        if entry.total_frags != total {
            return Err(NetError::Codec("mismatched fragment total".into()));
        }
        if entry.chunks[idx as usize].is_none() {
            entry.chunks[idx as usize] = Some(part[8..].to_vec());
            entry.received_count += 1;
        }
        let _ = entry.msg_id;
        if entry.received_count == entry.total_frags {
            let finished = self.frag_assemblies.remove(&group_id).unwrap();
            let total_len: usize = finished
                .chunks
                .iter()
                .map(|c| c.as_ref().map_or(0, Vec::len))
                .sum();
            let mut full = Vec::with_capacity(total_len);
            for c in finished.chunks.into_iter().flatten() {
                full.extend_from_slice(&c);
            }
            return Ok(Some(full));
        }
        Ok(None)
    }
}
