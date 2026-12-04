use crate::chunk::ArchetypeStore;
use crate::entity::EntityMeta;
use crate::hierarchy::HierarchyGraph;
use crate::schema::SchemaRegistry;
use crate::sparse::SparseTable;
use std::collections::BTreeMap;

/// Immutable Copy-on-Write snapshot of an entire [`crate::World`] at a specific simulation tick.
///
/// Capturing a snapshot only increments `Arc` ref-counts on active 16 KiB SoA chunks (`O(chunks)`),
/// copying zero chunk payloads until subsequent ticks mutate specific chunks.
#[derive(Clone, Debug)]
pub struct WorldSnapshot {
    pub tick: u64,
    pub state_hash: [u8; 32],
    pub(crate) next_index: u32,
    pub(crate) free_indices: Vec<u32>,
    pub(crate) entity_meta: Vec<EntityMeta>,
    pub(crate) archetypes: Vec<ArchetypeStore>,
    pub(crate) archetype_by_mask: BTreeMap<u64, u32>,
    pub(crate) sparse: SparseTable,
    pub(crate) hierarchy: HierarchyGraph,
    pub(crate) schemas: SchemaRegistry,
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
            free_indices: Vec::new(),
            entity_meta: Vec::new(),
            archetypes: Vec::new(),
            archetype_by_mask: BTreeMap::new(),
            sparse: SparseTable::new(),
            hierarchy: HierarchyGraph::new(),
            schemas: SchemaRegistry::new(),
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
