//! `<= 1` Tick Fenced Authority Handoffs (`AuthorityHandoffBundle` + `CommitRouteSwitch`)
//! Guarded by Monotonic `AuthorityLeaseEpoch(u64)` Split-Brain Fencing (`TDD-006` §2, §3, §7 Risk #2).

use sag_net::{CellRelativeTransform, NetEntityId, NetError, PeerId, QuantizedEntityRecord};
use sag_sdk::InputFrame;
use sag_world::{AuthorityLeaseEpoch, DashState, Health};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::halo::MeshHaloFrame;
use crate::partition::MeshZoneKey;

/// Atomic entity authority transfer bundle sent from `from_node` to `to_node` on border crossing (`<= 1` tick!).
///
/// Preserves the exact 64-bit [`NetEntityId`] (`0` ID churn across server borders!) and carries the
/// strictly monotonic [`AuthorityLeaseEpoch`] fencing token (`TDD-006` §2, §3, §7 Risk #2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuthorityHandoffBundle {
    pub handoff_id: u64,
    pub net_id: NetEntityId,
    pub from_node: u16,
    pub to_node: u16,
    pub target_zone: MeshZoneKey,
    pub lease_epoch: AuthorityLeaseEpoch,
    pub initiated_tick: u32,
    pub transform: CellRelativeTransform,
    pub health: Health,
    pub dash: DashState,
    pub controller_peer: Option<PeerId>,
    pub player_index: u8,
    pub possession_seq: u32,
    pub is_pawn: bool,
}

/// Atomic route-switch commit emitted to `MeshGatewayRouter` & `MeshReplicationGraph` (`TDD-006` §2, §7 Risk #2).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitRouteSwitch {
    pub handoff_id: u64,
    pub net_id: NetEntityId,
    pub controller_peer: Option<PeerId>,
    pub old_owner_node: u16,
    pub new_owner_node: u16,
    pub lease_epoch: AuthorityLeaseEpoch,
    pub initiated_tick: u32,
}

/// Authoritative per-tick entity publication sent from a `MeshWorkerDriver` to `MeshReplicationGraph`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkerEpochEntityPublish {
    pub record: QuantizedEntityRecord,
    pub lease_epoch: AuthorityLeaseEpoch,
}

/// Intra-cluster wire messages exchanged over `FLAG_MESH_INTERNAL` between `MeshGatewayRouter` and `MeshWorkerDriver`s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MeshClusterMessage {
    /// Worker -> Gateway: Registers a standalone `sag-server --mesh-worker` process's `node_id` with `sag-gateway`.
    WorkerRegister {
        node_id: u16,
        total_nodes: u16,
    },
    /// Gateway -> Worker: Spawn a newly connected player's authoritative `Pawn` on its home `MeshNode`.
    GatewaySpawnPlayer {
        assigned_peer: PeerId,
        player_index: u8,
        pawn_net_id: NetEntityId,
        controller_net_id: NetEntityId,
        possession_seq: u32,
        spawn_transform: CellRelativeTransform,
        lease_epoch: AuthorityLeaseEpoch,
    },
    /// Gateway -> Worker: Forwarded client `InputFrame`s routed to the pawn's current authoritative `MeshNode`!
    GatewayRoutedInput {
        assigned_peer: PeerId,
        player_index: u8,
        pawn_net_id: NetEntityId,
        frames: SmallVec<[InputFrame; 4]>,
    },
    /// Worker -> Worker: `<= 1` tick fenced authority transfer when an entity crosses a `256m` or `64m` border!
    Handoff(AuthorityHandoffBundle),
    /// Worker -> Gateway: Commits the new authoritative route (`new_owner_node`, `lease_epoch`) for `net_id` / `controller_peer`.
    RouteSwitch(CommitRouteSwitch),
    /// Worker -> Worker: `60 Hz` `256m` Boundary Ghost Halo frame (`MeshHaloProxy` + `HitboxHistoryRing` + projectiles).
    Halo(MeshHaloFrame),
    /// Worker -> Gateway (`MeshReplicationGraph`): Authoritative state batch fenced by `AuthorityLeaseEpoch`.
    WorkerStateBatch {
        source_node: u16,
        server_tick: u32,
        entity_count: u32,
        halo_proxy_count: u32,
        cell_cpu_ms: f32,
        primary_cell: [i32; 3],
        max_worker_handoff_ticks: u32,
        entities: Vec<WorkerEpochEntityPublish>,
    },
    /// Gateway (`MeshPartitionOrchestrator`) -> Workers: Broadcasts a `64m` hot-cell octant split or merge lease update!
    HotSplitLeaseUpdate {
        cell: [i32; 3],
        is_hot_split: bool,
        lease_epoch: AuthorityLeaseEpoch,
    },
}

impl MeshClusterMessage {
    pub fn encode_bytes(&self) -> Result<Vec<u8>, NetError> {
        let mut out = vec![0x4D]; // 'M' MeshClusterMessage tag
        let json = serde_json::to_vec(self).map_err(|e| NetError::Codec(e.to_string()))?;
        out.extend_from_slice(&json);
        Ok(out)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        if bytes.is_empty() || bytes[0] != 0x4D {
            return Err(NetError::Codec("invalid MeshClusterMessage tag".into()));
        }
        serde_json::from_slice(&bytes[1..]).map_err(|e| NetError::Codec(e.to_string()))
    }
}
