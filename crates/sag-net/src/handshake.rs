//! 2-RTT Stateless HMAC Cookie Handshake, `SchemaMismatch` Gate, & Smooth `FixedClock.ppm_adjust`
//! (`±2%`) Drift Pacer (`TDD-006` §2, §4, `audit-net-build` Q2 & D7).

use sag_kernel::MAX_PPM_ADJUST;
use serde::{Deserialize, Serialize};

use crate::packet::{NetError, PeerId};

/// Canonical disconnect / connection rejection reason (`TDD-006` §4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisconnectReason {
    Graceful,
    Timeout,
    InvalidCookie,
    SchemaMismatch {
        server_schema_hash: u64,
        client_schema_hash: u64,
        server_config_hash: u64,
        client_config_hash: u64,
    },
    ServerFull,
    ProtocolError(String),
}

/// 2-RTT Handshake & Session Control messages carried with `FLAG_HANDSHAKE` (`TDD-006` §2, §4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HandshakeMessage {
    /// RTT 1 Request: Client initiates handshake with random nonce (zero server allocation!).
    ClientHello {
        client_nonce: u64,
        protocol_version: u16,
    },
    /// RTT 1 Response: Server replies with stateless HMAC-BLAKE3 cookie bound to peer endpoint & timestamp.
    ServerCookieChallenge {
        client_nonce: u64,
        timestamp_bucket: u64,
        cookie_hmac: [u8; 32],
    },
    /// RTT 2 Request: Client echoes stateless cookie alongside `schema_registry_hash` & `config_bake_hash`.
    ClientConnectRequest {
        client_nonce: u64,
        timestamp_bucket: u64,
        cookie_hmac: [u8; 32],
        schema_registry_hash: u64,
        config_bake_hash: u64,
        player_name: String,
    },
    /// RTT 2 Accept: Server assigns authoritative `PeerId`, world seed, and tick cadence.
    ServerConnectAccept {
        assigned_peer: PeerId,
        tick_hz: u16,
        world_seed: u64,
        server_tick: u32,
        ppm_adjust: i32,
    },
    /// RTT 2 Reject / Disconnect notification (e.g. `DisconnectReason::SchemaMismatch`).
    RejectOrDisconnect {
        reason: DisconnectReason,
    },
}

impl HandshakeMessage {
    pub fn encode_bytes(&self) -> Result<Vec<u8>, NetError> {
        serde_json::to_vec(self).map_err(|e| NetError::Codec(e.to_string()))
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        serde_json::from_slice(bytes).map_err(|e| NetError::Codec(e.to_string()))
    }
}

/// Computes an RFC 2104 HMAC-BLAKE3 stateless anti-spoofing cookie (`0` server memory before RTT 2!).
pub fn compute_stateless_hmac_cookie(
    secret_key: &[u8; 32],
    peer_endpoint_tag: u64,
    client_nonce: u64,
    timestamp_bucket: u64,
) -> [u8; 32] {
    // Inner & outer RFC 2104 pads XORed with `secret_key` over BLAKE3
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= secret_key[i];
        opad[i] ^= secret_key[i];
    }

    let mut inner = blake3::Hasher::new();
    inner.update(&ipad);
    inner.update(b"sag-net::cookie::v2");
    inner.update(&peer_endpoint_tag.to_le_bytes());
    inner.update(&client_nonce.to_le_bytes());
    inner.update(&timestamp_bucket.to_le_bytes());
    let inner_digest = inner.finalize();

    let mut outer = blake3::Hasher::new();
    outer.update(&opad);
    outer.update(inner_digest.as_bytes());
    *outer.finalize().as_bytes()
}

/// Constant-time 32-byte cookie equality check.
#[inline]
pub fn verify_stateless_hmac_cookie(
    secret_key: &[u8; 32],
    peer_endpoint_tag: u64,
    client_nonce: u64,
    timestamp_bucket: u64,
    current_bucket: u64,
    candidate_hmac: &[u8; 32],
) -> bool {
    if current_bucket.saturating_sub(timestamp_bucket) > 2
        || timestamp_bucket > current_bucket.saturating_add(1)
    {
        return false;
    }
    let expected = compute_stateless_hmac_cookie(
        secret_key,
        peer_endpoint_tag,
        client_nonce,
        timestamp_bucket,
    );
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= expected[i] ^ candidate_hmac[i];
    }
    diff == 0
}

/// Server-side 2-RTT handshake gate enforcing stateless HMAC cookies + `SchemaRegistry` & `BakedConfigTable` hashes.
#[derive(Clone, Debug)]
pub struct ServerHandshakeGate {
    secret_key: [u8; 32],
    pub schema_registry_hash: u64,
    pub config_bake_hash: u64,
    pub world_seed: u64,
    pub tick_hz: u16,
    pub max_clients: u16,
    next_peer_id: u32,
    active_clients: u16,
}

impl ServerHandshakeGate {
    pub fn new(
        secret_seed: u64,
        schema_registry_hash: u64,
        config_bake_hash: u64,
        world_seed: u64,
        tick_hz: u16,
        max_clients: u16,
    ) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"sag-net::ServerHandshakeGate::v2");
        h.update(&secret_seed.to_le_bytes());
        let secret_key = *h.finalize().as_bytes();
        Self {
            secret_key,
            schema_registry_hash,
            config_bake_hash,
            world_seed,
            tick_hz: tick_hz.max(1),
            max_clients: max_clients.max(1),
            next_peer_id: 1,
            active_clients: 0,
        }
    }

    pub fn issue_challenge(
        &self,
        peer_endpoint_tag: u64,
        client_nonce: u64,
        current_bucket: u64,
    ) -> HandshakeMessage {
        let cookie_hmac = compute_stateless_hmac_cookie(
            &self.secret_key,
            peer_endpoint_tag,
            client_nonce,
            current_bucket,
        );
        HandshakeMessage::ServerCookieChallenge {
            client_nonce,
            timestamp_bucket: current_bucket,
            cookie_hmac,
        }
    }

    pub fn validate_connect_request(
        &mut self,
        peer_endpoint_tag: u64,
        current_bucket: u64,
        server_tick: u32,
        req: &HandshakeMessage,
    ) -> Result<(PeerId, HandshakeMessage), DisconnectReason> {
        let HandshakeMessage::ClientConnectRequest {
            client_nonce,
            timestamp_bucket,
            cookie_hmac,
            schema_registry_hash,
            config_bake_hash,
            ..
        } = req
        else {
            return Err(DisconnectReason::ProtocolError(
                "expected ClientConnectRequest".into(),
            ));
        };

        if !verify_stateless_hmac_cookie(
            &self.secret_key,
            peer_endpoint_tag,
            *client_nonce,
            *timestamp_bucket,
            current_bucket,
            cookie_hmac,
        ) {
            return Err(DisconnectReason::InvalidCookie);
        }

        if *schema_registry_hash != self.schema_registry_hash
            || *config_bake_hash != self.config_bake_hash
        {
            return Err(DisconnectReason::SchemaMismatch {
                server_schema_hash: self.schema_registry_hash,
                client_schema_hash: *schema_registry_hash,
                server_config_hash: self.config_bake_hash,
                client_config_hash: *config_bake_hash,
            });
        }

        if self.active_clients >= self.max_clients {
            return Err(DisconnectReason::ServerFull);
        }

        let assigned = PeerId(self.next_peer_id);
        self.next_peer_id = self.next_peer_id.saturating_add(1);
        self.active_clients = self.active_clients.saturating_add(1);

        Ok((
            assigned,
            HandshakeMessage::ServerConnectAccept {
                assigned_peer: assigned,
                tick_hz: self.tick_hz,
                world_seed: self.world_seed,
                server_tick,
                ppm_adjust: 0,
            },
        ))
    }

    pub fn on_peer_disconnected(&mut self) {
        self.active_clients = self.active_clients.saturating_sub(1);
    }
}

/// Server-side client clock drift monitor computing smooth `FixedClock.ppm_adjust` (`±2%` = `±20,000 ppm`)
/// nudges so client `InputFrame` buffers stay centered around `target_lead_ticks` without jitter snaps (`TDD-006` §4).
#[derive(Copy, Clone, Debug)]
pub struct ClockDriftPacer {
    pub target_lead_ticks: f32,
    smoothed_lead_ticks: f32,
    current_ppm: i32,
}

impl Default for ClockDriftPacer {
    fn default() -> Self {
        Self::new(2.0)
    }
}

impl ClockDriftPacer {
    pub const fn new(target_lead_ticks: f32) -> Self {
        Self {
            target_lead_ticks,
            smoothed_lead_ticks: target_lead_ticks,
            current_ppm: 0,
        }
    }

    #[inline]
    pub const fn current_ppm(&self) -> i32 {
        self.current_ppm
    }

    /// Updates smoothed input lead (`latest_client_input_tick - server_tick`) and returns clamped `[-20_000, +20_000]` ppm.
    ///
    /// - If client is behind (`lead < target`), returns **positive** `ppm` (`+ppm` speeds client clock up).
    /// - If client is too far ahead (`lead > target`), returns **negative** `ppm` (`-ppm` slows client clock down).
    pub fn observe_input_lead(&mut self, lead_ticks: i32) -> i32 {
        let clamped_sample = (lead_ticks as f32).clamp(-12.0, 16.0);
        self.smoothed_lead_ticks = self.smoothed_lead_ticks * 0.85 + clamped_sample * 0.15;
        let error = self.target_lead_ticks - self.smoothed_lead_ticks;
        // Deadband within ±0.35 ticks to avoid micro-oscillation; 4,500 ppm per tick of error capped at ±20,000 ppm (±2%).
        let raw_ppm = if error.abs() < 0.35 {
            0
        } else {
            (error * 4_500.0) as i32
        };
        self.current_ppm = raw_ppm.clamp(-MAX_PPM_ADJUST, MAX_PPM_ADJUST);
        self.current_ppm
    }
}
