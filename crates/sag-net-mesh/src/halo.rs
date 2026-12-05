//! `256m` Boundary Ghost Halo (`60 Hz` `MeshHaloProxy` Sightlines, Kinematic Colliders,
//! Cross-Border Projectile Handoff Tickets, and `HitboxHistoryRing` Slices, `TDD-006` §1, §2, §7 Risk #4).

use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use sag_net::{CellRelativeTransform, HistoricalHitbox, HitboxHistoryRing, NetEntityId, NetError};
use sag_world::AuthorityLeaseEpoch;
use serde::{Deserialize, Serialize};

/// Read-only Ghost Halo entity mirrored across `256m` / `64m` server borders at `60 Hz` (`TDD-006` §1, §2).
///
/// Adjacent mesh workers use `MeshHaloProxy` for AI sightline/perception queries, Rapier kinematic
/// collision avoidance, and zero-stall authority handoff promotion!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshHaloProxy {
    pub net_id: NetEntityId,
    pub source_node: u16,
    pub lease_epoch: AuthorityLeaseEpoch,
    pub server_tick: u32,
    pub transform: CellRelativeTransform,
    pub half_extents: Vec3,
    pub health_q8: u8,
    pub is_kinematic_collider: bool,
    pub is_pawn: bool,
}

/// Deterministic cross-border projectile / ray / radial impulse handoff ticket (`TDD-006` §1, §7 Risk #4).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossBorderProjectileTicket {
    pub ticket_id: u64,
    pub shooter_net_id: NetEntityId,
    pub source_node: u16,
    pub target_node: u16,
    pub source_epoch: AuthorityLeaseEpoch,
    pub spawn_tick: u32,
    pub origin: Vec3,
    pub velocity_or_dir: Vec3,
    pub max_range_m: f32,
    pub damage: f32,
    pub client_interp_tick: u32,
    pub is_hitscan: bool,
}

/// `60 Hz` intra-cluster Ghost Halo wire frame exchanged between adjacent `sag-net-mesh` workers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshHaloFrame {
    pub source_node: u16,
    pub server_tick: u32,
    pub proxies: Vec<MeshHaloProxy>,
    pub hitbox_slice: Vec<HistoricalHitbox>,
    pub projectile_tickets: Vec<CrossBorderProjectileTicket>,
}

impl MeshHaloFrame {
    pub fn encode_bytes(&self) -> Result<Vec<u8>, NetError> {
        let mut out = vec![0x48]; // 'H' Ghost Halo tag
        let json = serde_json::to_vec(self).map_err(|e| NetError::Codec(e.to_string()))?;
        out.extend_from_slice(&json);
        Ok(out)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        if bytes.is_empty() || bytes[0] != 0x48 {
            return Err(NetError::Codec("invalid MeshHaloFrame tag".into()));
        }
        serde_json::from_slice(&bytes[1..]).map_err(|e| NetError::Codec(e.to_string()))
    }
}

/// Per-worker `256m` Boundary Ghost Halo cache & idempotent cross-border projectile deduplicator.
#[derive(Clone, Debug, Default)]
pub struct BoundaryGhostHaloBook {
    proxies: BTreeMap<NetEntityId, MeshHaloProxy>,
    processed_tickets: BTreeSet<(u16, u64)>,
    pending_outbound_tickets: Vec<CrossBorderProjectileTicket>,
    next_local_ticket_id: u64,
}

impl BoundaryGhostHaloBook {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn proxy_count(&self) -> usize {
        self.proxies.len()
    }

    #[inline]
    pub fn get_proxy(&self, net_id: NetEntityId) -> Option<&MeshHaloProxy> {
        self.proxies.get(&net_id)
    }

    #[inline]
    pub fn proxies(&self) -> &BTreeMap<NetEntityId, MeshHaloProxy> {
        &self.proxies
    }

    /// Removes a Ghost Halo proxy when this worker promotes it to local authoritative simulation!
    pub fn promote_remove(&mut self, net_id: NetEntityId) -> Option<MeshHaloProxy> {
        self.proxies.remove(&net_id)
    }

    /// Inserts a newly demoted local entity into the Ghost Halo immediately on handoff tick `T`.
    pub fn insert_demoted_proxy(&mut self, proxy: MeshHaloProxy) {
        self.proxies.insert(proxy.net_id, proxy);
    }

    /// Queues a cross-border hitscan or ballistic projectile ticket for `target_node`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_cross_border_projectile(
        &mut self,
        source_node: u16,
        target_node: u16,
        source_epoch: AuthorityLeaseEpoch,
        shooter_net_id: NetEntityId,
        spawn_tick: u32,
        origin: Vec3,
        velocity_or_dir: Vec3,
        max_range_m: f32,
        damage: f32,
        client_interp_tick: u32,
        is_hitscan: bool,
    ) -> u64 {
        self.next_local_ticket_id += 1;
        let id = ((source_node as u64) << 48) | self.next_local_ticket_id;
        self.pending_outbound_tickets
            .push(CrossBorderProjectileTicket {
                ticket_id: id,
                shooter_net_id,
                source_node,
                target_node,
                source_epoch,
                spawn_tick,
                origin,
                velocity_or_dir,
                max_range_m,
                damage,
                client_interp_tick,
                is_hitscan,
            });
        id
    }

    pub fn drain_outbound_tickets(&mut self) -> Vec<CrossBorderProjectileTicket> {
        std::mem::take(&mut self.pending_outbound_tickets)
    }

    /// Ingests an adjacent worker's `60 Hz` `MeshHaloFrame`, rejecting stale epochs, merging
    /// `HitboxHistoryRing` slices for cross-border lag-compensation, and returning deduplicated
    /// projectile tickets addressed to `local_node`!
    pub fn ingest_halo_frame(
        &mut self,
        local_node: u16,
        current_tick: u32,
        local_authoritative_ids: &BTreeSet<NetEntityId>,
        frame: MeshHaloFrame,
        hitbox_ring: &mut HitboxHistoryRing,
    ) -> Vec<CrossBorderProjectileTicket> {
        for proxy in frame.proxies {
            if local_authoritative_ids.contains(&proxy.net_id) {
                continue;
            }
            let accept = self.proxies.get(&proxy.net_id).is_none_or(|prev| {
                proxy.lease_epoch > prev.lease_epoch
                    || (proxy.lease_epoch == prev.lease_epoch
                        && proxy.server_tick >= prev.server_tick)
            });
            if accept {
                self.proxies.insert(proxy.net_id, proxy);
            }
        }

        // Merge remote hitbox poses so cross-border sniper/hitscan shots rewind cleanly (`<= 200 ms`)!
        hitbox_ring.merge_halo_slices(&frame.hitbox_slice);

        // Prune expired Ghost Halo proxies (> 30 ticks stale)
        if current_tick > 30 {
            let min_tick = current_tick - 30;
            self.proxies.retain(|_, p| p.server_tick >= min_tick);
        }

        // Deduplicate cross-border projectile tickets
        let mut accepted_tickets = Vec::new();
        for ticket in frame.projectile_tickets {
            if ticket.target_node == local_node
                && self
                    .processed_tickets
                    .insert((ticket.source_node, ticket.ticket_id))
            {
                accepted_tickets.push(ticket);
            }
        }
        accepted_tickets
    }

    /// Queries all Ghost Halo proxies within `radius_m` of `center` for cross-border AI sightline & avoidance!
    pub fn query_sphere(&self, center: Vec3, radius_m: f32) -> Vec<&MeshHaloProxy> {
        let r2 = radius_m * radius_m;
        self.proxies
            .values()
            .filter(|p| p.transform.to_flat_vec3().distance_squared(center) <= r2)
            .collect()
    }
}
