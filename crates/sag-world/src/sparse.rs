use crate::components::hash_str;
use crate::entity::EntityId;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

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

/// Deterministic sparse side-table for high-churn entity tags (`BTreeSet<String>`)
/// and directed entity relations (`Relation`).
///
/// Backed by `Arc`-wrapped `BTreeMap`s so cloning for snapshots is O(1) until mutated.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SparseTable {
    tags: Arc<BTreeMap<EntityId, BTreeSet<String>>>,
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
        Ok(Self {
            tags: Arc::new(helper.tags),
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
        let tags = Arc::make_mut(&mut self.tags);
        tags.entry(key).or_default().insert(tag.into())
    }

    /// Remove a tag string from `entity`. Returns `true` if it was present.
    pub fn remove_tag(&mut self, entity: EntityId, tag: &str) -> bool {
        let key = entity.canonical();
        if !self.has_tag(key, tag) {
            return false;
        }
        let tags = Arc::make_mut(&mut self.tags);
        if let Some(set) = tags.get_mut(&key) {
            let removed = set.remove(tag);
            if set.is_empty() {
                tags.remove(&key);
            }
            removed
        } else {
            false
        }
    }

    /// Return true if `entity` currently carries `tag`.
    pub fn has_tag(&self, entity: EntityId, tag: &str) -> bool {
        let key = entity.canonical();
        self.tags
            .get(&key)
            .map(|set| set.contains(tag))
            .unwrap_or(false)
    }

    /// Return all tags on `entity` in deterministic lexicographical order.
    pub fn tags_of(&self, entity: EntityId) -> Vec<&str> {
        let key = entity.canonical();
        self.tags
            .get(&key)
            .map(|set| set.iter().map(String::as_str).collect())
            .unwrap_or_default()
    }

    /// Return all canonical `EntityId`s carrying `tag` in deterministic sorted order.
    pub fn entities_with_tag(&self, tag: &str) -> Vec<EntityId> {
        self.tags
            .iter()
            .filter_map(|(&id, set)| set.contains(tag).then_some(id))
            .collect()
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
            .map(|s| s.contains(&rel))
            .unwrap_or(false)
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

    /// Return all outgoing relations for `source` in deterministic sorted order.
    pub fn relations_of(&self, source: EntityId) -> Vec<&Relation> {
        let key = source.canonical();
        self.relations
            .get(&key)
            .map(|set| set.iter().collect())
            .unwrap_or_default()
    }

    /// Return all targets of outgoing relations matching `kind` from `source`.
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

    /// Return all source entities that have an outgoing relation pointing to `target`
    /// (optionally filtered by `kind`).
    pub fn sources_pointing_to(&self, target: EntityId, kind: Option<&str>) -> Vec<EntityId> {
        let target_key = target.canonical();
        self.relations
            .iter()
            .filter_map(|(&src, set)| {
                let matched = set
                    .iter()
                    .any(|r| r.target == target_key && kind.map_or(true, |k| r.kind == k));
                matched.then_some(src)
            })
            .collect()
    }

    /// Remove all tags, outgoing relations, and incoming relations referencing `entity`.
    pub fn remove_entity(&mut self, entity: EntityId) {
        let key = entity.canonical();
        if self.tags.contains_key(&key) {
            Arc::make_mut(&mut self.tags).remove(&key);
        }

        let has_incoming = self
            .relations
            .values()
            .any(|set| set.iter().any(|r| r.target == key));
        if self.relations.contains_key(&key) || has_incoming {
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

    /// Feed all tags and relations into a `blake3::Hasher` in deterministic canonical order.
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
        // CoW snapshot still preserves the original relation
        assert_eq!(snap.targets_of(a, "InsideVolume"), vec![vol]);
    }
}
