//! Unified [`NetTopologyDriver`] Trait, Reliable Control Messages, and Live Inspector
//! Telemetry Contracts (`TDD-006` §2, §3, §6).

use sag_kernel::JobPool;
use sag_world::{ArchetypeNetIndex, AuthorityLeaseEpoch, WorldInstance};
use serde::{Deserialize, Serialize};

use crate::codec::{CellRelativeTransform, NetEntityId};
use crate::packet::NetError;
use crate::possession::PossessionEvent;
use crate::transport::NetTransport;

/// Reliable Ordered (Channel 1) structural & session replication messages shared across
/// `sag-net-standard` and `sag-net-mesh` (`TDD-006` §2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ReliableControlMessage {
    SpawnEntity {
        net_id: NetEntityId,
        archetype_index: ArchetypeNetIndex,
        archetype_slug: String,
        initial_transform: CellRelativeTransform,
        is_pawn: bool,
    },
    DespawnEntity {
        net_id: NetEntityId,
    },
    Possession(PossessionEvent),
    ConfigPatch {
        config_name: String,
        field_name: String,
        value_json: String,
        effective_tick: u32,
        new_bake_hash: u64,
    },
    MatchState {
        mode_id: String,
        tick: u32,
        phase: String,
    },
}

impl ReliableControlMessage {
    pub fn encode_bytes(&self) -> Result<Vec<u8>, NetError> {
        let mut out = vec![0xC1];
        let body = serde_json::to_vec(self).map_err(|e| NetError::Codec(e.to_string()))?;
        out.extend_from_slice(&body);
        Ok(out)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        if bytes.is_empty() || bytes[0] != 0xC1 {
            return Err(NetError::Codec(
                "invalid ReliableControlMessage tag".into(),
            ));
        }
        serde_json::from_slice(&bytes[1..]).map_err(|e| NetError::Codec(e.to_string()))
    }
}

/// Live bandwidth, latency, and replication health telemetry exposed to `sag-director` (`F4`) & `sag-server`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TopologyTelemetry {
    pub topology_name: String,
    pub connected_peers: usize,
    pub replicated_entities: usize,
    pub dormant_entities: usize,
    pub downstream_kbps_per_client: f32,
    pub upstream_kbps_per_client: f32,
    pub peak_downstream_kbps: f32,
    pub avg_rtt_ms: f32,
    pub loss_rate: f32,
    pub misprediction_replays: u64,
    pub possession_swaps_completed: u64,
}

/// Single authority zone record displayed in `sag-director`'s `ServerMeshInspector` (`F4`, `TDD-006` §6).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshZoneRecord {
    pub cell: [i32; 3],
    /// `None` for nominal `256m` cell, `Some([sx, sy, sz])` (`0..4`) for `64m` hot-split octant/sub-shard!
    pub sub_octant_64m: Option<[u8; 3]>,
    pub owner_node: u16,
    pub epoch: AuthorityLeaseEpoch,
    pub entity_count: u32,
    pub halo_proxy_count: u32,
    pub cell_cpu_ms: f32,
}

/// Complete live snapshot consumed by `sag-director` `ServerMeshInspector` (`F4`) and 3D viewport overlays.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshZoneInspectorSnapshot {
    pub total_nodes: u16,
    pub connected_clients: u16,
    pub active_256m_cells: usize,
    pub active_64m_hot_splits: usize,
    pub ghost_halo_proxies: usize,
    pub total_fenced_handoffs: u64,
    pub max_handoff_ticks: u32,
    pub rejected_stale_epoch_ops: u64,
    pub downstream_kbps: f32,
    pub zones: Vec<MeshZoneRecord>,
}

/// Canonical plugin topology boundary (`TDD-006` §2–§3).
///
/// Gameplay systems program once against `sag-world` & `sag-net`; projects switch seamlessly
/// between `sag-net-standard` (`2–250p` Direct / `2–8p` Lockstep) and `sag-net-mesh` (`1,000+p`
/// Seamless Dynamic Server Meshing) with zero gameplay code changes!
pub trait NetTopologyDriver: Send + Sync {
    /// Stage 1 (`BusAndNetIngest`): drains incoming transport packets, runs client `PredictionIsland`
    /// reconciliation or server `InputFrame` / `AuthorityHandoffBundle` ingestion *before* simulation advances!
    fn ingest_stage1(&mut self, world: &mut WorldInstance, transport: &mut dyn NetTransport);

    /// Optional post-simulation hook (after Stage 6 `HierarchySync`, before Stage 7 read-only freeze)
    /// used by `sag-net-mesh` workers to emit `<= 1` tick fenced border handoffs cleanly.
    fn post_sim_handoffs(
        &mut self,
        _world: &mut WorldInstance,
        _transport: &mut dyn NetTransport,
    ) {
    }

    /// Stage 7 (`ReplicationAndObs`): freezes read-only `&WorldInstance`, encodes per-client AOI or
    /// `MeshReplicationGraph` + `256m` Ghost Halo deltas across `pool`, and flushes `transport`!
    fn replicate_stage7(
        &mut self,
        world: &WorldInstance,
        pool: &JobPool,
        transport: &mut dyn NetTransport,
    );

    /// Returns the monotonic [`AuthorityLeaseEpoch`] fencing token currently governing `256m` `cell`.
    fn authority_epoch(&self, cell: [i32; 3]) -> AuthorityLeaseEpoch;

    /// Returns live replication telemetry for `sag-director` & server JSON metrics.
    fn telemetry(&self) -> TopologyTelemetry {
        TopologyTelemetry::default()
    }

    /// Returns live `sag-net-mesh` zone, `64m` hot-split, and `256m` Ghost Halo state when applicable.
    fn mesh_inspector_snapshot(&self) -> Option<MeshZoneInspectorSnapshot> {
        None
    }
}
