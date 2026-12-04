use crate::components::{GlobalTransform, LocalTransform};
use crate::entity::EntityId;
use crate::error::{WorldError, WorldResult};
use glam::Mat4;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// 16-byte depth-bucketed parent-child link for lock-free level-by-level transform sweeps.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug, Serialize, Deserialize)]
pub struct HierarchyEntry {
    pub entity: EntityId,
    pub parent: EntityId,
}

/// Depth-bucketed composable scene hierarchy (`levels[0]` = roots, `levels[1]` = children, ...).
///
/// Enforces acyclicity in O(depth) on every `set_parent` mutation (`SAG_E031_HIERARCHY_CYCLE`)
/// and maintains deterministic `BTreeMap` / sorted-bucket ordering.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct HierarchyGraph {
    /// Depth-indexed buckets: `levels[0]` holds roots (`parent == EntityId::INVALID`),
    /// `levels[d]` (`d >= 1`) holds entities whose parent sits in `levels[d - 1]`.
    pub levels: Vec<Vec<HierarchyEntry>>,
    parents: BTreeMap<EntityId, EntityId>,
    children: BTreeMap<EntityId, BTreeSet<EntityId>>,
    depths: BTreeMap<EntityId, usize>,
}

impl HierarchyGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the direct parent of `entity`, if parented.
    #[inline]
    pub fn parent_of(&self, entity: EntityId) -> Option<EntityId> {
        self.parents.get(&entity.canonical()).copied()
    }

    /// Return direct children of `entity` in deterministic sorted `EntityId` order.
    pub fn children_of(&self, entity: EntityId) -> Vec<EntityId> {
        self.children
            .get(&entity.canonical())
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Return the depth of `entity` (`0` for roots or unparented entities).
    #[inline]
    pub fn depth_of(&self, entity: EntityId) -> usize {
        self.depths.get(&entity.canonical()).copied().unwrap_or(0)
    }

    /// Return the depth-bucketed hierarchy levels.
    #[inline]
    pub fn levels(&self) -> &[Vec<HierarchyEntry>] {
        &self.levels
    }

    /// Attach `child` under `parent`, validating acyclicity in O(depth).
    ///
    /// Rejects self-parenting and ancestor cycles with [`WorldError::HierarchyCycle`]
    /// without mutating existing levels.
    pub fn set_parent(&mut self, child: EntityId, parent: EntityId) -> WorldResult<()> {
        let c = child.canonical();
        let p = parent.canonical();

        if c == p {
            return Err(WorldError::HierarchyCycle {
                child: c,
                parent: p,
            });
        }

        // O(depth) walk up `parent`'s ancestor chain to ensure `c` is not an ancestor of `p`.
        let mut cursor = p;
        while let Some(&anc) = self.parents.get(&cursor) {
            if anc == c {
                return Err(WorldError::HierarchyCycle {
                    child: c,
                    parent: p,
                });
            }
            cursor = anc;
        }

        // Detach from previous parent if already parented.
        if let Some(old_parent) = self.parents.insert(c, p) {
            if old_parent == p {
                return Ok(());
            }
            if let Some(siblings) = self.children.get_mut(&old_parent) {
                siblings.remove(&c);
                if siblings.is_empty() {
                    self.children.remove(&old_parent);
                }
            }
        }

        self.children.entry(p).or_default().insert(c);
        self.rebuild_levels();
        Ok(())
    }

    /// Detach `child` from its current parent (promoting it to a root).
    pub fn clear_parent(&mut self, child: EntityId) {
        let c = child.canonical();
        if let Some(old_parent) = self.parents.remove(&c) {
            if let Some(siblings) = self.children.get_mut(&old_parent) {
                siblings.remove(&c);
                if siblings.is_empty() {
                    self.children.remove(&old_parent);
                }
            }
            self.rebuild_levels();
        }
    }

    /// Remove `entity` from the hierarchy graph (detaching its parent link and promoting
    /// any direct children to roots).
    pub fn remove_entity(&mut self, entity: EntityId) {
        let e = entity.canonical();
        let mut changed = false;

        if let Some(old_parent) = self.parents.remove(&e) {
            changed = true;
            if let Some(siblings) = self.children.get_mut(&old_parent) {
                siblings.remove(&e);
                if siblings.is_empty() {
                    self.children.remove(&old_parent);
                }
            }
        }

        if let Some(kids) = self.children.remove(&e) {
            changed = true;
            for kid in kids {
                self.parents.remove(&kid);
            }
        }

        if changed {
            self.rebuild_levels();
        }
    }

    /// Propagate `LocalTransform` -> `GlobalTransform` depth-by-depth across all `levels`.
    ///
    /// Callers supply closures to read local/global transforms and write global transforms,
    /// allowing lock-free level sweeps across ECS storage.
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
        // Level 0: all roots (including unparented entities not tracked in `self.parents`)
        for &root in roots {
            let r = root.canonical();
            if self.parents.contains_key(&r) {
                continue;
            }
            if let Some(local) = get_local(r) {
                set_global(r, GlobalTransform::from_matrix(local.to_matrix()));
            }
        }

        // Levels 1..N: guaranteed parent has already been updated in `depth - 1`
        for depth in 1..self.levels.len() {
            for entry in &self.levels[depth] {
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

    /// Rebuild `levels` and `depths` deterministically from `parents` and `children`.
    fn rebuild_levels(&mut self) {
        self.levels.clear();
        self.depths.clear();

        if self.parents.is_empty() {
            return;
        }

        // Collect all participating roots: entities that have children but no parent.
        let mut roots: Vec<EntityId> = self
            .children
            .keys()
            .copied()
            .filter(|id| !self.parents.contains_key(id))
            .collect();
        roots.sort();

        if roots.is_empty() {
            return;
        }

        let mut level0 = Vec::with_capacity(roots.len());
        for &r in &roots {
            self.depths.insert(r, 0);
            level0.push(HierarchyEntry {
                entity: r,
                parent: EntityId::INVALID,
            });
        }
        self.levels.push(level0);

        let mut depth = 0usize;
        while depth < self.levels.len() {
            let mut next_level = Vec::new();
            for entry in &self.levels[depth] {
                if let Some(kids) = self.children.get(&entry.entity) {
                    for &kid in kids {
                        self.depths.insert(kid, depth + 1);
                        next_level.push(HierarchyEntry {
                            entity: kid,
                            parent: entry.entity,
                        });
                    }
                }
            }
            if !next_level.is_empty() {
                next_level.sort();
                self.levels.push(next_level);
            }
            depth += 1;
        }
    }

    /// Deterministically feed all parent links into `hasher`.
    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hasher.update(&(self.parents.len() as u64).to_le_bytes());
        for (&child, &parent) in &self.parents {
            hasher.update(&child.raw().to_le_bytes());
            hasher.update(&parent.raw().to_le_bytes());
        }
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
        assert_eq!(h.levels.len(), 3);

        // Indirect cycle a -> c -> b -> a must be rejected without corrupting state
        assert!(matches!(
            h.set_parent(a, c),
            Err(WorldError::HierarchyCycle { .. })
        ));
        assert_eq!(h.parent_of(a), None);
        assert_eq!(h.parent_of(b), Some(a));
        assert_eq!(h.parent_of(c), Some(b));

        // Verify depth-by-depth transform sync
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
