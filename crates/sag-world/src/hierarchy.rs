//! Copy-on-Write depth-bucketed [`HierarchyGraph`] with [`SocketHash`] parent-socket
//! attachment and batched import support (`TDD-004` §2 & `OQ-004-11`).

use crate::components::{GlobalTransform, LocalTransform};
use crate::entity::{EntityId, SocketHash};
use crate::error::{WorldError, WorldResult};
use glam::Mat4;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Depth-bucketed parent-child link (with optional `ParentSocket(SocketHash)`).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug, Serialize, Deserialize)]
pub struct HierarchyEntry {
    pub entity: EntityId,
    pub parent: EntityId,
    #[serde(default)]
    pub socket: SocketHash,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
struct HierarchyData {
    levels: Vec<Vec<HierarchyEntry>>,
    parents: BTreeMap<EntityId, (EntityId, SocketHash)>,
    children: BTreeMap<EntityId, BTreeSet<EntityId>>,
    depths: BTreeMap<EntityId, usize>,
    #[serde(default)]
    has_parent_words: Vec<u64>,
    revision: u64,
}

/// Depth-bucketed composable scene hierarchy (`levels[0]` = roots, `levels[1]` = children, ...).
///
/// Wrapped in `Arc<HierarchyData>` so `WorldSnapshot` and `fork_snapshot()` clone the hierarchy
/// in **O(1) (`~15 ns`)** instead of cloning 4 `BTreeMap`s every tick!
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HierarchyGraph {
    inner: Arc<HierarchyData>,
    batch_depth: usize,
    needs_rebuild: bool,
}

#[derive(Serialize, Deserialize)]
struct HierarchySerde {
    levels: Vec<Vec<HierarchyEntry>>,
    parents: BTreeMap<EntityId, EntityId>,
    #[serde(default)]
    sockets: BTreeMap<EntityId, SocketHash>,
    children: BTreeMap<EntityId, BTreeSet<EntityId>>,
    depths: BTreeMap<EntityId, usize>,
}

impl Serialize for HierarchyGraph {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut parents = BTreeMap::new();
        let mut sockets = BTreeMap::new();
        for (&child, &(par, sock)) in &self.inner.parents {
            parents.insert(child, par);
            if sock != SocketHash::NONE {
                sockets.insert(child, sock);
            }
        }
        HierarchySerde {
            levels: self.inner.levels.clone(),
            parents,
            sockets,
            children: self.inner.children.clone(),
            depths: self.inner.depths.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for HierarchyGraph {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let helper = HierarchySerde::deserialize(deserializer)?;
        let mut parents = BTreeMap::new();
        let mut has_parent_words = Vec::new();
        for (child, par) in helper.parents {
            let sock = helper
                .sockets
                .get(&child)
                .copied()
                .unwrap_or(SocketHash::NONE);
            set_bitset_bit(&mut has_parent_words, child.index() as usize);
            parents.insert(child, (par, sock));
        }
        Ok(Self {
            inner: Arc::new(HierarchyData {
                levels: helper.levels,
                parents,
                children: helper.children,
                depths: helper.depths,
                has_parent_words,
                revision: 1,
            }),
            batch_depth: 0,
            needs_rebuild: false,
        })
    }
}

impl HierarchyGraph {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.parents.is_empty()
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.inner.revision
    }

    /// Defers `rebuild_levels()` until [`Self::end_batch`] so bulk manifest imports run in `O(K log K)`!
    pub fn begin_batch(&mut self) {
        self.batch_depth += 1;
    }

    pub fn end_batch(&mut self) {
        if self.batch_depth > 0 {
            self.batch_depth -= 1;
            if self.batch_depth == 0 && self.needs_rebuild {
                self.needs_rebuild = false;
                self.rebuild_levels();
            }
        }
    }

    /// Fast O(1) L1-cache bitset test checking whether `entity` has a parent (without `BTreeMap` lookup!).
    #[inline]
    pub fn has_parent(&self, entity: EntityId) -> bool {
        if entity.is_invalid() {
            return false;
        }
        let idx = entity.index() as usize;
        self.inner
            .has_parent_words
            .get(idx >> 6)
            .is_some_and(|&w| (w & (1u64 << (idx & 63))) != 0)
    }

    /// Returns `true` if any entity in `ids` has a parent using the L1-resident `has_parent_words` bitset.
    #[inline]
    pub fn any_in_slice_has_parent(&self, ids: &[EntityId]) -> bool {
        if self.inner.parents.is_empty() || ids.is_empty() {
            return false;
        }
        ids.iter().any(|&id| self.has_parent(id))
    }

    #[inline]
    pub fn parent_of(&self, entity: EntityId) -> Option<EntityId> {
        if !self.has_parent(entity) {
            return None;
        }
        self.inner.parents.get(&entity.canonical()).map(|&(p, _)| p)
    }

    #[inline]
    pub fn socket_of(&self, entity: EntityId) -> Option<SocketHash> {
        self.inner
            .parents
            .get(&entity.canonical())
            .and_then(|&(_, s)| (s != SocketHash::NONE).then_some(s))
    }

    pub fn children_of(&self, entity: EntityId) -> Vec<EntityId> {
        self.inner
            .children
            .get(&entity.canonical())
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default()
    }

    #[inline]
    pub fn depth_of(&self, entity: EntityId) -> usize {
        self.inner.depths.get(&entity.canonical()).copied().unwrap_or(0)
    }

    #[inline]
    pub fn levels(&self) -> &[Vec<HierarchyEntry>] {
        &self.inner.levels
    }

    pub fn set_parent(&mut self, child: EntityId, parent: EntityId) -> WorldResult<()> {
        self.set_parent_with_socket(child, parent, SocketHash::NONE)
    }

    /// Attach `child` under `parent` (optionally anchored to `socket`), validating acyclicity in O(depth).
    pub fn set_parent_with_socket(
        &mut self,
        child: EntityId,
        parent: EntityId,
        socket: SocketHash,
    ) -> WorldResult<()> {
        let c = child.canonical();
        let p = parent.canonical();

        if c == p {
            return Err(WorldError::HierarchyCycle {
                child: c,
                parent: p,
            });
        }

        let mut cursor = p;
        while let Some(&(anc, _)) = self.inner.parents.get(&cursor) {
            if anc == c {
                return Err(WorldError::HierarchyCycle {
                    child: c,
                    parent: p,
                });
            }
            cursor = anc;
        }

        let data = Arc::make_mut(&mut self.inner);
        if let Some((old_parent, old_sock)) = data.parents.insert(c, (p, socket)) {
            if old_parent == p && old_sock == socket {
                return Ok(());
            }
            if old_parent != p {
                if let Some(siblings) = data.children.get_mut(&old_parent) {
                    siblings.remove(&c);
                    if siblings.is_empty() {
                        data.children.remove(&old_parent);
                    }
                }
            }
        }

        data.children.entry(p).or_default().insert(c);
        set_bitset_bit(&mut data.has_parent_words, c.index() as usize);
        data.revision = data.revision.wrapping_add(1);
        self.schedule_or_rebuild();
        Ok(())
    }

    pub fn clear_parent(&mut self, child: EntityId) {
        let c = child.canonical();
        if !self.inner.parents.contains_key(&c) {
            return;
        }
        let data = Arc::make_mut(&mut self.inner);
        if let Some((old_parent, _)) = data.parents.remove(&c) {
            clear_bitset_bit(&mut data.has_parent_words, c.index() as usize);
            if let Some(siblings) = data.children.get_mut(&old_parent) {
                siblings.remove(&c);
                if siblings.is_empty() {
                    data.children.remove(&old_parent);
                }
            }
            data.revision = data.revision.wrapping_add(1);
            self.schedule_or_rebuild();
        }
    }

    pub fn remove_entity(&mut self, entity: EntityId) {
        let e = entity.canonical();
        if !self.inner.parents.contains_key(&e) && !self.inner.children.contains_key(&e) {
            return;
        }

        let data = Arc::make_mut(&mut self.inner);
        let mut changed = false;

        if let Some((old_parent, _)) = data.parents.remove(&e) {
            changed = true;
            clear_bitset_bit(&mut data.has_parent_words, e.index() as usize);
            if let Some(siblings) = data.children.get_mut(&old_parent) {
                siblings.remove(&e);
                if siblings.is_empty() {
                    data.children.remove(&old_parent);
                }
            }
        }

        if let Some(kids) = data.children.remove(&e) {
            changed = true;
            for kid in kids {
                data.parents.remove(&kid);
                clear_bitset_bit(&mut data.has_parent_words, kid.index() as usize);
            }
        }

        if changed {
            data.revision = data.revision.wrapping_add(1);
            self.schedule_or_rebuild();
        }
    }

    pub fn sync_transforms<FLocal, FGlobalGet, FGlobalSet>(
        &self,
        roots: &[EntityId],
        mut get_local: FLocal,
        mut get_global: FGlobalGet,
        mut set_global: FGlobalSet,
    ) where
        FLocal: FnMut(EntityId) -> Option<LocalTransform>,
        FGlobalGet: FnMut(EntityId) -> Option<GlobalTransform>,
        FGlobalSet: FnMut(EntityId, GlobalTransform),
    {
        for &root in roots {
            let r = root.canonical();
            if self.inner.parents.contains_key(&r) {
                continue;
            }
            if let Some(local) = get_local(r) {
                set_global(r, GlobalTransform::from_matrix(local.to_matrix()));
            }
        }

        for level in self.inner.levels.iter().skip(1) {
            for entry in level {
                let parent_mat = get_global(entry.parent)
                    .map(|g| g.matrix)
                    .unwrap_or(Mat4::IDENTITY);
                let local_mat = get_local(entry.entity)
                    .map(LocalTransform::to_matrix)
                    .unwrap_or(Mat4::IDENTITY);
                set_global(entry.entity, GlobalTransform::from_matrix(parent_mat * local_mat));
            }
        }
    }

    fn schedule_or_rebuild(&mut self) {
        if self.batch_depth > 0 {
            self.needs_rebuild = true;
        } else {
            self.rebuild_levels();
        }
    }

    fn rebuild_levels(&mut self) {
        let data = Arc::make_mut(&mut self.inner);
        data.levels.clear();
        data.depths.clear();

        if data.parents.is_empty() {
            return;
        }

        let mut roots: Vec<EntityId> = data
            .children
            .keys()
            .copied()
            .filter(|id| !data.parents.contains_key(id))
            .collect();
        roots.sort();

        if roots.is_empty() {
            return;
        }

        let mut level0 = Vec::with_capacity(roots.len());
        for &r in &roots {
            data.depths.insert(r, 0);
            level0.push(HierarchyEntry {
                entity: r,
                parent: EntityId::INVALID,
                socket: SocketHash::NONE,
            });
        }
        data.levels.push(level0);

        let mut depth = 0usize;
        while depth < data.levels.len() {
            let mut next_level = Vec::new();
            for entry in &data.levels[depth] {
                if let Some(kids) = data.children.get(&entry.entity) {
                    for &kid in kids {
                        let sock = data
                            .parents
                            .get(&kid)
                            .map(|&(_, s)| s)
                            .unwrap_or(SocketHash::NONE);
                        data.depths.insert(kid, depth + 1);
                        next_level.push(HierarchyEntry {
                            entity: kid,
                            parent: entry.entity,
                            socket: sock,
                        });
                    }
                }
            }
            if !next_level.is_empty() {
                next_level.sort();
                data.levels.push(next_level);
            }
            depth += 1;
        }
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hasher.update(&(self.inner.parents.len() as u64).to_le_bytes());
        for (&child, &(parent, socket)) in &self.inner.parents {
            hasher.update(&child.raw().to_le_bytes());
            hasher.update(&parent.raw().to_le_bytes());
            if socket != SocketHash::NONE {
                hasher.update(&socket.0.to_le_bytes());
            }
        }
    }
}

#[inline]
fn set_bitset_bit(words: &mut Vec<u64>, idx: usize) {
    let w = idx >> 6;
    if words.len() <= w {
        words.resize(w + 1, 0);
    }
    words[w] |= 1u64 << (idx & 63);
}

#[inline]
fn clear_bitset_bit(words: &mut Vec<u64>, idx: usize) {
    let w = idx >> 6;
    if let Some(slot) = words.get_mut(w) {
        *slot &= !(1u64 << (idx & 63));
    }
    while words.last() == Some(&0) {
        words.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn hierarchy_cycle_detection_and_depth_buckets() {
        let mut h = HierarchyGraph::new();
        let a = EntityId::new(1, 1, 0, 0);
        let b = EntityId::new(2, 1, 0, 0);
        let c = EntityId::new(3, 1, 0, 0);

        assert!(matches!(
            h.set_parent(a, a),
            Err(WorldError::HierarchyCycle { .. })
        ));

        h.set_parent(b, a).unwrap();
        h.set_parent(c, b).unwrap();
        assert_eq!(h.depth_of(a), 0);
        assert_eq!(h.depth_of(b), 1);
        assert_eq!(h.depth_of(c), 2);
        assert_eq!(h.levels().len(), 3);

        assert!(matches!(
            h.set_parent(a, c),
            Err(WorldError::HierarchyCycle { .. })
        ));
        assert_eq!(h.parent_of(a), None);
        assert_eq!(h.parent_of(b), Some(a));
        assert_eq!(h.parent_of(c), Some(b));

        let mut locals = BTreeMap::new();
        locals.insert(a, LocalTransform::from_position(Vec3::new(10.0, 0.0, 0.0)));
        locals.insert(b, LocalTransform::from_position(Vec3::new(0.0, 5.0, 0.0)));
        locals.insert(c, LocalTransform::from_position(Vec3::new(0.0, 0.0, 2.0)));

        let globals = std::cell::RefCell::new(BTreeMap::new());
        h.sync_transforms(
            &[a, b, c],
            |id| locals.get(&id).copied(),
            |id| globals.borrow().get(&id).copied(),
            |id, g| {
                globals.borrow_mut().insert(id, g);
            },
        );
        let globals = globals.into_inner();
        assert_eq!(globals[&a].translation(), Vec3::new(10.0, 0.0, 0.0));
        assert_eq!(globals[&b].translation(), Vec3::new(10.0, 5.0, 0.0));
        assert_eq!(globals[&c].translation(), Vec3::new(10.0, 5.0, 2.0));
    }
}
