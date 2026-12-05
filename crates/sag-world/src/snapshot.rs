//! Copy-on-Write [`WorldSnapshot`] & [`SnapshotRing`] capturing SoA [`ArchetypeChunk`]s,
//! paged [`EntityMetaTable`], [`TableGraph`], [`SharedStaticPhysics`], [`DynamicPhysicsSnapshot`],
//! and rollback-safe [`BlueprintRuntimeBlob`]s (`TDD-004`).

use crate::chunk::{ArchetypeStore, TableGraph, TableSignature};
use crate::components::{hash_f32, hash_str, ArchetypeRegistry, ComponentRegistry};
use crate::entity::{EcsTableId, EntityId, EntityMetaTable};
use crate::gameplay::GameModeRules;
use crate::hierarchy::HierarchyGraph;
use crate::physics::{DynamicPhysicsSnapshot, SharedStaticPhysics};
use crate::schema::SchemaRegistry;
use crate::sparse::{PagedSparseSet, SparseTable};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// ECS-backed Copy-on-Write Tier-1 Blueprint VM per-entity runtime state (`TDD-004` §4).
///
/// Stored inside `World`'s [`PagedSparseSet<BlueprintRuntimeBlob>`] so `commit_snapshot`,
/// `fork_snapshot`, and `restore_snapshot` rewind FSM states, timers, cooldowns, and blackboards!
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BlueprintRuntimeBlob {
    pub blueprint_id: String,
    pub current_state: String,
    pub state_idx: u16,
    pub state_elapsed_sec: f32,
    pub lost_target_timer: f32,
    pub cooldowns: BTreeMap<String, f32>,
    pub blackboard: BTreeMap<String, f32>,
    pub blackboard_entities: BTreeMap<String, EntityId>,
    #[serde(default)]
    pub entered_initial: bool,
    pub faulted: bool,
}

impl BlueprintRuntimeBlob {
    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hash_str(hasher, &self.blueprint_id);
        hash_str(hasher, &self.current_state);
        hasher.update(&self.state_idx.to_le_bytes());
        hash_f32(hasher, self.state_elapsed_sec);
        hash_f32(hasher, self.lost_target_timer);
        hasher.update(&(self.cooldowns.len() as u32).to_le_bytes());
        for (k, &v) in &self.cooldowns {
            hash_str(hasher, k);
            hash_f32(hasher, v);
        }
        hasher.update(&(self.blackboard.len() as u32).to_le_bytes());
        for (k, &v) in &self.blackboard {
            hash_str(hasher, k);
            hash_f32(hasher, v);
        }
        hasher.update(&(self.blackboard_entities.len() as u32).to_le_bytes());
        for (k, &eid) in &self.blackboard_entities {
            hash_str(hasher, k);
            hasher.update(&eid.raw().to_le_bytes());
        }
        hasher.update(&[u8::from(self.entered_initial), u8::from(self.faulted)]);
    }
}

/// Immutable Copy-on-Write snapshot of an entire [`crate::World`] at a specific simulation tick.
///
/// Capturing a snapshot increments `Arc` ref-counts on active `16 KiB` / `64 KiB` SoA `ChunkPage`s,
/// `4,096`-slot `EntityMetaPage`s, `SharedStaticPhysics`, and `DynamicPhysicsSnapshot` (`O(pages + chunks)`).
#[derive(Clone, Debug)]
pub struct WorldSnapshot {
    pub tick: u64,
    pub state_hash: [u8; 32],
    pub(crate) next_index: u32,
    pub(crate) free_indices: Arc<Vec<u32>>,
    pub(crate) entity_meta: EntityMetaTable,
    pub(crate) archetypes: Vec<ArchetypeStore>,
    pub(crate) low_mask_table: BTreeMap<u64, u32>,
    pub(crate) signature_to_table: Arc<BTreeMap<TableSignature, EcsTableId>>,
    pub(crate) table_graph: Arc<TableGraph>,
    pub(crate) component_registry: Arc<ComponentRegistry>,
    pub(crate) object_archetypes: Arc<ArchetypeRegistry>,
    pub(crate) game_mode_rules: Option<Arc<GameModeRules>>,
    pub(crate) sparse: SparseTable,
    pub(crate) blueprint_runtimes: PagedSparseSet<BlueprintRuntimeBlob>,
    pub(crate) hierarchy: HierarchyGraph,
    pub(crate) schemas: Arc<SchemaRegistry>,
    pub(crate) shared_static_physics: Arc<SharedStaticPhysics>,
    pub(crate) dynamic_physics: Option<Arc<DynamicPhysicsSnapshot>>,
    pub(crate) entity_count: usize,
}

impl WorldSnapshot {
    /// Number of live entities captured in this snapshot.
    #[inline]
    pub fn entity_count(&self) -> usize {
        self.entity_count
    }

    /// Number of archetype stores captured in this snapshot.
    #[inline]
    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }
}

/// Bounded ring buffer of Copy-on-Write [`WorldSnapshot`]s indexed by simulation tick.
///
/// Powers instant AI verification rollback, `sag-director` Timeline Scrubbing, and `sag-net`
/// client prediction reconciliation.
#[derive(Clone, Debug)]
pub struct SnapshotRing {
    max_snapshots: usize,
    snapshots: BTreeMap<u64, WorldSnapshot>,
}

impl Default for SnapshotRing {
    fn default() -> Self {
        Self::new(256)
    }
}

impl SnapshotRing {
    /// Create a snapshot ring retaining up to `max_snapshots` ticks (minimum 1).
    pub fn new(max_snapshots: usize) -> Self {
        Self {
            max_snapshots: max_snapshots.max(1),
            snapshots: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn max_snapshots(&self) -> usize {
        self.max_snapshots
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    /// Commit `snapshot` into the ring, evicting the oldest tick if capacity is exceeded.
    pub fn commit(&mut self, snapshot: WorldSnapshot) {
        self.snapshots.insert(snapshot.tick, snapshot);
        while self.snapshots.len() > self.max_snapshots {
            self.snapshots.pop_first();
        }
    }

    /// Retrieve the snapshot recorded at exact `tick`, if still retained.
    #[inline]
    pub fn get(&self, tick: u64) -> Option<&WorldSnapshot> {
        self.snapshots.get(&tick)
    }

    /// Retrieve the most recently committed snapshot (highest tick).
    #[inline]
    pub fn latest(&self) -> Option<&WorldSnapshot> {
        self.snapshots.values().next_back()
    }

    /// Return all retained snapshot ticks in ascending deterministic order.
    pub fn available_ticks(&self) -> Vec<u64> {
        self.snapshots.keys().copied().collect()
    }

    /// Drop all retained snapshots (releasing shared CoW `Arc` chunk references).
    pub fn clear(&mut self) {
        self.snapshots.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snap(tick: u64) -> WorldSnapshot {
        WorldSnapshot {
            tick,
            state_hash: [tick as u8; 32],
            next_index: 0,
            free_indices: Arc::new(Vec::new()),
            entity_meta: EntityMetaTable::new(),
            archetypes: Vec::new(),
            low_mask_table: BTreeMap::new(),
            signature_to_table: Arc::new(BTreeMap::new()),
            table_graph: Arc::new(TableGraph::default()),
            component_registry: Arc::new(ComponentRegistry::with_builtins()),
            object_archetypes: Arc::new(ArchetypeRegistry::new()),
            game_mode_rules: None,
            sparse: SparseTable::new(),
            blueprint_runtimes: PagedSparseSet::new(),
            hierarchy: HierarchyGraph::new(),
            schemas: Arc::new(SchemaRegistry::new()),
            shared_static_physics: Arc::new(SharedStaticPhysics::default()),
            dynamic_physics: None,
            entity_count: 0,
        }
    }

    #[test]
    fn snapshot_ring_evicts_oldest() {
        let mut ring = SnapshotRing::new(3);
        for t in 1..=5 {
            ring.commit(dummy_snap(t));
        }
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.available_ticks(), vec![3, 4, 5]);
        assert!(ring.get(2).is_none());
        assert_eq!(ring.latest().unwrap().tick, 5);
    }
}
