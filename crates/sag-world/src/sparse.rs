//! Copy-on-Write [`PagedSparseSet<T>`] (`4,096`-slot sparse pages + dense `Arc<Vec<T>>`) and
//! inverted-index [`SparseTable`] for O(1) tags, relations, and rollback-safe side components (`TDD-004`).

use crate::components::hash_str;
use crate::entity::{EntityId, ENTITY_META_PAGE_SLOTS};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

const SPARSE_EMPTY: u32 = u32::MAX;

#[derive(Clone)]
struct SparseIndexPage([u32; ENTITY_META_PAGE_SLOTS]);

impl Default for SparseIndexPage {
    fn default() -> Self {
        Self([SPARSE_EMPTY; ENTITY_META_PAGE_SLOTS])
    }
}

/// Generic Copy-on-Write paged sparse set (`TDD-004` §1, §3, §4).
///
/// - **O(1) Lookup / Insert / Swap-Remove** by `EntityId::index()`.
/// - **O(pages) CoW Clone** for `WorldSnapshot` and PIE forks.
/// - Powers ECS-backed `BlueprintRuntimeBlob` storage so `restore_snapshot` rewinds FSM state in O(1)!
#[derive(Clone)]
pub struct PagedSparseSet<T> {
    sparse_pages: Vec<Option<Arc<SparseIndexPage>>>,
    dense_entities: Arc<Vec<EntityId>>,
    dense_values: Arc<Vec<T>>,
}

impl<T: fmt::Debug> fmt::Debug for PagedSparseSet<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PagedSparseSet")
            .field("len", &self.dense_entities.len())
            .field("pages", &self.sparse_pages.len())
            .finish()
    }
}

impl<T> Default for PagedSparseSet<T> {
    fn default() -> Self {
        Self {
            sparse_pages: Vec::new(),
            dense_entities: Arc::new(Vec::new()),
            dense_values: Arc::new(Vec::new()),
        }
    }
}

impl<T: Clone> PagedSparseSet<T> {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }

    #[inline]
    pub fn entities(&self) -> &[EntityId] {
        &self.dense_entities
    }

    #[inline]
    pub fn values(&self) -> &[T] {
        &self.dense_values
    }

    #[inline]
    fn dense_index_of(&self, entity: EntityId) -> Option<usize> {
        if entity.is_invalid() {
            return None;
        }
        let slot = entity.index() as usize;
        let page_idx = slot / ENTITY_META_PAGE_SLOTS;
        let off = slot % ENTITY_META_PAGE_SLOTS;
        let page = self.sparse_pages.get(page_idx)?.as_ref()?;
        let dense_idx = page.0[off];
        if dense_idx == SPARSE_EMPTY {
            return None;
        }
        let d = dense_idx as usize;
        if self.dense_entities.get(d).copied() == Some(entity.canonical()) {
            Some(d)
        } else {
            None
        }
    }

    #[inline]
    pub fn contains(&self, entity: EntityId) -> bool {
        self.dense_index_of(entity).is_some()
    }

    #[inline]
    pub fn get(&self, entity: EntityId) -> Option<&T> {
        let d = self.dense_index_of(entity)?;
        self.dense_values.get(d)
    }

    #[inline]
    pub fn get_mut(&mut self, entity: EntityId) -> Option<&mut T> {
        let d = self.dense_index_of(entity)?;
        if Arc::get_mut(&mut self.dense_values).is_none() {
            let _ = Arc::make_mut(&mut self.dense_values);
        }
        Arc::get_mut(&mut self.dense_values).unwrap().get_mut(d)
    }

    /// Inserts or replaces `value` for `entity`, returning the previous value if present.
    pub fn insert(&mut self, entity: EntityId, value: T) -> Option<T> {
        if entity.is_invalid() {
            return None;
        }
        let canon = entity.canonical();
        if let Some(d) = self.dense_index_of(canon) {
            if Arc::get_mut(&mut self.dense_values).is_none() {
                let _ = Arc::make_mut(&mut self.dense_values);
            }
            let vals = Arc::get_mut(&mut self.dense_values).unwrap();
            return Some(std::mem::replace(&mut vals[d], value));
        }

        let slot = canon.index() as usize;
        let page_idx = slot / ENTITY_META_PAGE_SLOTS;
        let off = slot % ENTITY_META_PAGE_SLOTS;
        if page_idx >= self.sparse_pages.len() {
            self.sparse_pages.resize(page_idx + 1, None);
        }
        let page_arc = self.sparse_pages[page_idx]
            .get_or_insert_with(|| Arc::new(SparseIndexPage::default()));
        let dense_idx = self.dense_entities.len() as u32;
        Arc::make_mut(page_arc).0[off] = dense_idx;

        Arc::make_mut(&mut self.dense_entities).push(canon);
        Arc::make_mut(&mut self.dense_values).push(value);
        None
    }

    /// Swap-removes `entity` in O(1), returning its value if present.
    pub fn remove(&mut self, entity: EntityId) -> Option<T> {
        let canon = entity.canonical();
        let d = self.dense_index_of(canon)?;

        let ents = Arc::make_mut(&mut self.dense_entities);
        let vals = Arc::make_mut(&mut self.dense_values);
        let last = ents.len() - 1;

        let removed_slot = canon.index() as usize;
        if let Some(Some(p)) = self.sparse_pages.get_mut(removed_slot / ENTITY_META_PAGE_SLOTS) {
            Arc::make_mut(p).0[removed_slot % ENTITY_META_PAGE_SLOTS] = SPARSE_EMPTY;
        }

        let removed_val = vals.swap_remove(d);
        ents.swap_remove(d);

        if d != last {
            let moved_ent = ents[d];
            let m_slot = moved_ent.index() as usize;
            if let Some(Some(mp)) = self.sparse_pages.get_mut(m_slot / ENTITY_META_PAGE_SLOTS) {
                Arc::make_mut(mp).0[m_slot % ENTITY_META_PAGE_SLOTS] = d as u32;
            }
        }
        Some(removed_val)
    }

    pub fn clear(&mut self) {
        self.sparse_pages.clear();
        self.dense_entities = Arc::new(Vec::new());
        self.dense_values = Arc::new(Vec::new());
    }
}

/// Directed typed relationship edge from a source entity to `target` (e.g. `InsideVolume`, `NoteAttachedTo`).
#[derive(Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Serialize, Deserialize)]
pub struct Relation {
    pub kind: String,
    pub target: EntityId,
}

impl Relation {
    pub fn new(kind: impl Into<String>, target: EntityId) -> Self {
        Self {
            kind: kind.into(),
            target: target.canonical(),
        }
    }
}

/// Deterministic Copy-on-Write sparse side-table for entity tags and directed relations,
/// with an O(1) inverted `tag_to_entities` index so `entities_with_tag("Player")` never scans the world!
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SparseTable {
    tags: Arc<BTreeMap<EntityId, BTreeSet<String>>>,
    tag_to_entities: Arc<BTreeMap<String, BTreeSet<EntityId>>>,
    relations: Arc<BTreeMap<EntityId, BTreeSet<Relation>>>,
}

#[derive(Serialize, Deserialize)]
struct SparseTableSerde {
    tags: BTreeMap<EntityId, BTreeSet<String>>,
    relations: BTreeMap<EntityId, BTreeSet<Relation>>,
}

impl Serialize for SparseTable {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let helper = SparseTableSerde {
            tags: (*self.tags).clone(),
            relations: (*self.relations).clone(),
        };
        helper.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SparseTable {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let helper = SparseTableSerde::deserialize(deserializer)?;
        let mut inverted: BTreeMap<String, BTreeSet<EntityId>> = BTreeMap::new();
        for (&eid, set) in &helper.tags {
            for t in set {
                inverted.entry(t.clone()).or_default().insert(eid.canonical());
            }
        }
        Ok(Self {
            tags: Arc::new(helper.tags),
            tag_to_entities: Arc::new(inverted),
            relations: Arc::new(helper.relations),
        })
    }
}

impl SparseTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a tag string to `entity`. Returns `true` if the tag was newly inserted.
    pub fn add_tag(&mut self, entity: EntityId, tag: impl Into<String>) -> bool {
        let key = entity.canonical();
        let tag_str = tag.into();
        if self.has_tag(key, &tag_str) {
            return false;
        }
        Arc::make_mut(&mut self.tags)
            .entry(key)
            .or_default()
            .insert(tag_str.clone());
        Arc::make_mut(&mut self.tag_to_entities)
            .entry(tag_str)
            .or_default()
            .insert(key);
        true
    }

    /// Remove a tag string from `entity`. Returns `true` if it was present.
    pub fn remove_tag(&mut self, entity: EntityId, tag: &str) -> bool {
        let key = entity.canonical();
        if !self.has_tag(key, tag) {
            return false;
        }
        let tags = Arc::make_mut(&mut self.tags);
        let mut removed = false;
        if let Some(set) = tags.get_mut(&key) {
            removed = set.remove(tag);
            if set.is_empty() {
                tags.remove(&key);
            }
        }
        if removed {
            let inv = Arc::make_mut(&mut self.tag_to_entities);
            if let Some(eset) = inv.get_mut(tag) {
                eset.remove(&key);
                if eset.is_empty() {
                    inv.remove(tag);
                }
            }
        }
        removed
    }

    /// Return true if `entity` currently carries `tag`.
    #[inline]
    pub fn has_tag(&self, entity: EntityId, tag: &str) -> bool {
        let key = entity.canonical();
        self.tags
            .get(&key)
            .is_some_and(|set| set.contains(tag))
    }

    /// Return all tags on `entity` in deterministic lexicographical order.
    pub fn tags_of(&self, entity: EntityId) -> Vec<&str> {
        let key = entity.canonical();
        self.tags
            .get(&key)
            .map(|set| set.iter().map(String::as_str).collect())
            .unwrap_or_default()
    }

    /// Return all canonical `EntityId`s carrying `tag` in deterministic sorted order in **O(tagged)** time!
    pub fn entities_with_tag(&self, tag: &str) -> Vec<EntityId> {
        self.tag_to_entities
            .get(tag)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Borrow the sorted `BTreeSet<EntityId>` carrying `tag` with zero allocation!
    #[inline]
    pub fn entities_with_tag_set(&self, tag: &str) -> Option<&BTreeSet<EntityId>> {
        self.tag_to_entities.get(tag)
    }

    /// Add a directed relation `(source) --[kind]--> (target)`. Returns `true` if newly inserted.
    pub fn add_relation(
        &mut self,
        source: EntityId,
        kind: impl Into<String>,
        target: EntityId,
    ) -> bool {
        let key = source.canonical();
        let rel = Relation::new(kind, target);
        let relations = Arc::make_mut(&mut self.relations);
        relations.entry(key).or_default().insert(rel)
    }

    /// Remove a directed relation `(source) --[kind]--> (target)`. Returns `true` if removed.
    pub fn remove_relation(&mut self, source: EntityId, kind: &str, target: EntityId) -> bool {
        let key = source.canonical();
        let rel = Relation {
            kind: kind.to_string(),
            target: target.canonical(),
        };
        if !self
            .relations
            .get(&key)
            .is_some_and(|s| s.contains(&rel))
        {
            return false;
        }
        let relations = Arc::make_mut(&mut self.relations);
        if let Some(set) = relations.get_mut(&key) {
            let removed = set.remove(&rel);
            if set.is_empty() {
                relations.remove(&key);
            }
            removed
        } else {
            false
        }
    }

    pub fn relations_of(&self, source: EntityId) -> Vec<&Relation> {
        let key = source.canonical();
        self.relations
            .get(&key)
            .map(|set| set.iter().collect())
            .unwrap_or_default()
    }

    pub fn targets_of(&self, source: EntityId, kind: &str) -> Vec<EntityId> {
        let key = source.canonical();
        self.relations
            .get(&key)
            .map(|set| {
                set.iter()
                    .filter(|r| r.kind == kind)
                    .map(|r| r.target)
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn sources_pointing_to(&self, target: EntityId, kind: Option<&str>) -> Vec<EntityId> {
        let target_key = target.canonical();
        self.relations
            .iter()
            .filter_map(|(&src, set)| {
                let matched = set
                    .iter()
                    .any(|r| r.target == target_key && kind.is_none_or(|k| r.kind == k));
                matched.then_some(src)
            })
            .collect()
    }

    /// Remove all tags, outgoing relations, and incoming relations referencing `entity`.
    pub fn remove_entity(&mut self, entity: EntityId) {
        let key = entity.canonical();
        if let Some(old_tags) = self.tags.get(&key).cloned() {
            Arc::make_mut(&mut self.tags).remove(&key);
            let inv = Arc::make_mut(&mut self.tag_to_entities);
            for t in old_tags {
                if let Some(eset) = inv.get_mut(&t) {
                    eset.remove(&key);
                    if eset.is_empty() {
                        inv.remove(&t);
                    }
                }
            }
        }

        if self.relations.is_empty() {
            return;
        }
        let has_outgoing = self.relations.contains_key(&key);
        let has_incoming = self
            .relations
            .values()
            .any(|set| set.iter().any(|r| r.target == key));
        if has_outgoing || has_incoming {
            let relations = Arc::make_mut(&mut self.relations);
            relations.remove(&key);
            let mut empty_keys = Vec::new();
            for (&src, set) in relations.iter_mut() {
                set.retain(|r| r.target != key);
                if set.is_empty() {
                    empty_keys.push(src);
                }
            }
            for k in empty_keys {
                relations.remove(&k);
            }
        }
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hasher.update(&(self.tags.len() as u64).to_le_bytes());
        for (&id, set) in self.tags.iter() {
            hasher.update(&id.raw().to_le_bytes());
            hasher.update(&(set.len() as u64).to_le_bytes());
            for tag in set {
                hash_str(hasher, tag);
            }
        }

        hasher.update(&(self.relations.len() as u64).to_le_bytes());
        for (&src, set) in self.relations.iter() {
            hasher.update(&src.raw().to_le_bytes());
            hasher.update(&(set.len() as u64).to_le_bytes());
            for rel in set {
                hash_str(hasher, &rel.kind);
                hasher.update(&rel.target.raw().to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_tags_and_relations_deterministic() {
        let mut sparse = SparseTable::new();
        let a = EntityId::new(1, 1, 0, 0);
        let b = EntityId::new(2, 1, 0, 0);
        let vol = EntityId::new(3, 1, 0, 0);

        assert!(sparse.add_tag(a, "enemy"));
        assert!(sparse.add_tag(a, "boss"));
        assert!(!sparse.add_tag(a, "enemy"));
        assert_eq!(sparse.tags_of(a), vec!["boss", "enemy"]);
        assert_eq!(sparse.entities_with_tag("boss"), vec![a]);
        assert!(sparse.has_tag(a.with_flag(EntityId::FLAG_HUMAN_LOCKED), "boss"));

        assert!(sparse.add_relation(a, "InsideVolume", vol));
        assert!(sparse.add_relation(b, "InsideVolume", vol));
        assert_eq!(sparse.targets_of(a, "InsideVolume"), vec![vol]);
        assert_eq!(
            sparse.sources_pointing_to(vol, Some("InsideVolume")),
            vec![a, b]
        );

        let snap = sparse.clone();
        sparse.remove_entity(vol);
        assert!(sparse.targets_of(a, "InsideVolume").is_empty());
        assert_eq!(snap.targets_of(a, "InsideVolume"), vec![vol]);
    }

    #[test]
    fn paged_sparse_set_cow_and_swap_remove() {
        let mut set: PagedSparseSet<String> = PagedSparseSet::new();
        let e1 = EntityId::new(10, 1, 0, 0);
        let e2 = EntityId::new(5000, 1, 0, 0);

        assert!(set.insert(e1, "Idle".into()).is_none());
        assert!(set.insert(e2, "Tracking".into()).is_none());
        assert_eq!(set.len(), 2);

        let snap = set.clone();
        assert_eq!(set.remove(e1).as_deref(), Some("Idle"));
        assert!(!set.contains(e1));
        assert_eq!(set.get(e2).map(String::as_str), Some("Tracking"));

        // CoW snapshot still holds both!
        assert_eq!(snap.get(e1).map(String::as_str), Some("Idle"));
        assert_eq!(snap.get(e2).map(String::as_str), Some("Tracking"));
    }
}
