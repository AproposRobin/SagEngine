use crate::chunk::ArchetypeStore;
use crate::components::{
    ComponentMask, DashState, GlobalTransform, Health, LocalTransform, PhysicsBody,
    PlayerControlled, SemanticMeta, Velocity, COMP_BIT_DASH_STATE, COMP_BIT_GLOBAL_TRANSFORM,
    COMP_BIT_HEALTH, COMP_BIT_LOCAL_TRANSFORM, COMP_BIT_PHYSICS_BODY, COMP_BIT_PLAYER_CONTROLLED,
    COMP_BIT_SEMANTIC_META, COMP_BIT_VELOCITY, COMP_DASH_STATE, COMP_GLOBAL_TRANSFORM, COMP_HEALTH,
    COMP_LOCAL_TRANSFORM, COMP_PHYSICS_BODY, COMP_PLAYER_CONTROLLED, COMP_SEMANTIC_META,
    COMP_VELOCITY,
};
use crate::entity::{EntityId, EntityMeta, FLAG_HUMAN_LOCKED, FLAG_UNREVIEWED};
use crate::error::{WorldError, WorldResult};
use crate::hierarchy::HierarchyGraph;
use crate::physics::PhysicsWorld;
use crate::schema::SchemaRegistry;
use crate::snapshot::{SnapshotRing, WorldSnapshot};
use crate::sparse::SparseTable;
use glam::Mat4;
use std::collections::BTreeMap;

/// Custom AI-first Archetypal SoA ECS World with Copy-on-Write Snapshots, Depth-Bucketed
/// Hierarchy, Sparse Tags/Relations, Runtime Schema Registry, and Deterministic Rapier3D Bridge.
#[derive(Debug)]
pub struct World {
    tick: u64,
    next_index: u32,
    free_indices: Vec<u32>,
    entity_meta: Vec<EntityMeta>,
    archetypes: Vec<ArchetypeStore>,
    archetype_by_mask: BTreeMap<ComponentMask, u32>,
    sparse: SparseTable,
    hierarchy: HierarchyGraph,
    schemas: SchemaRegistry,
    snapshots: SnapshotRing,
    physics: PhysicsWorld,
    entity_count: usize,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    /// Construct an empty `World` with default snapshot ring capacity (256 ticks) and core schemas.
    pub fn new() -> Self {
        Self::with_snapshot_capacity(256)
    }

    /// Construct an empty `World` with a custom snapshot ring capacity.
    pub fn with_snapshot_capacity(max_snapshots: usize) -> Self {
        let mut archetypes = Vec::new();
        let mut archetype_by_mask = BTreeMap::new();
        archetypes.push(ArchetypeStore::new(0, 0));
        archetype_by_mask.insert(0, 0);

        Self {
            tick: 0,
            next_index: 0,
            free_indices: Vec::new(),
            entity_meta: Vec::new(),
            archetypes,
            archetype_by_mask,
            sparse: SparseTable::new(),
            hierarchy: HierarchyGraph::new(),
            schemas: SchemaRegistry::with_core_schemas(),
            snapshots: SnapshotRing::new(max_snapshots),
            physics: PhysicsWorld::new(),
            entity_count: 0,
        }
    }

    /// Current deterministic simulation tick.
    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Set the simulation tick explicitly (e.g., on manifest load or rewind).
    #[inline]
    pub fn set_tick(&mut self, tick: u64) {
        self.tick = tick;
    }

    /// Advance the simulation tick by 1 and return the new tick.
    #[inline]
    pub fn advance_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Number of currently alive entities.
    #[inline]
    pub fn entity_count(&self) -> usize {
        self.entity_count
    }

    /// Number of allocated archetype stores.
    #[inline]
    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    /// Read-only access to the underlying archetype stores (for inspection / CoW verification).
    #[inline]
    pub fn archetypes(&self) -> &[ArchetypeStore] {
        &self.archetypes
    }

    /// Spawn a new empty entity in partition `0` with flags `0`.
    #[inline]
    pub fn spawn(&mut self) -> EntityId {
        self.spawn_in_partition(0, 0)
    }

    /// Spawn a new empty entity in the given 4-bit `partition` and 4-bit `flags`.
    pub fn spawn_in_partition(&mut self, partition: u8, flags: u8) -> EntityId {
        let flags_masked = flags & 0x0F;
        let (index, generation) = if let Some(idx) = self.free_indices.pop() {
            let gen_val = self.entity_meta[idx as usize].generation;
            (idx, gen_val)
        } else {
            let idx = self.next_index;
            self.next_index = self.next_index.checked_add(1).expect("entity index overflow");
            let gen_val = 1u32;
            self.entity_meta.push(EntityMeta {
                generation: gen_val,
                archetype_id: 0,
                chunk_idx: 0,
                row_idx: 0,
                flags: 0,
                alive: false,
            });
            (idx, gen_val)
        };

        let id = EntityId::new(index, generation, partition, flags_masked);
        let (chunk_idx, row_idx) = self.archetypes[0].push_empty_row(id.canonical());
        self.entity_meta[index as usize] = EntityMeta {
            generation,
            archetype_id: 0,
            chunk_idx,
            row_idx,
            flags: flags_masked,
            alive: true,
        };
        self.entity_count += 1;
        id
    }

    /// Spawn an entity at an exact [`EntityId`] (used by deterministic manifest loading).
    pub fn spawn_with_id(&mut self, id: EntityId) -> WorldResult<EntityId> {
        if id.is_invalid() {
            return Err(WorldError::InvalidOperation(
                "cannot spawn EntityId::INVALID".into(),
            ));
        }
        let idx = id.index() as usize;
        if idx >= self.entity_meta.len() {
            let old_len = self.entity_meta.len();
            for skipped in old_len..idx {
                self.entity_meta.push(EntityMeta {
                    generation: 1,
                    archetype_id: 0,
                    chunk_idx: 0,
                    row_idx: 0,
                    flags: 0,
                    alive: false,
                });
                self.free_indices.push(skipped as u32);
            }
            self.entity_meta.push(EntityMeta::default());
            self.next_index = self.entity_meta.len() as u32;
        } else {
            if self.entity_meta[idx].alive {
                return Err(WorldError::InvalidOperation(format!(
                    "entity slot {} is already occupied",
                    idx
                )));
            }
            if let Some(pos) = self.free_indices.iter().position(|&f| f == id.index()) {
                self.free_indices.remove(pos);
            }
        }

        let (chunk_idx, row_idx) = self.archetypes[0].push_empty_row(id.canonical());
        self.entity_meta[idx] = EntityMeta {
            generation: id.generation(),
            archetype_id: 0,
            chunk_idx,
            row_idx,
            flags: id.flags(),
            alive: true,
        };
        self.entity_count += 1;
        Ok(id)
    }

    /// Despawn `entity`, recycling its index slot and bumping its 24-bit generation counter.
    /// Returns `true` if the entity was alive and removed, or `false` if already dead/stale.
    pub fn despawn(&mut self, entity: EntityId) -> bool {
        let Some(meta) = self.live_meta(entity) else {
            return false;
        };

        let moved = self.archetypes[meta.archetype_id as usize]
            .swap_remove(meta.chunk_idx, meta.row_idx);
        if let Some(moved_id) = moved {
            self.entity_meta[moved_id.index() as usize].row_idx = meta.row_idx;
        }

        self.sparse.remove_entity(entity);
        self.hierarchy.remove_entity(entity);

        let slot = &mut self.entity_meta[entity.index() as usize];
        slot.alive = false;
        slot.flags = 0;
        slot.bump_generation();
        self.free_indices.push(entity.index());
        self.entity_count -= 1;
        true
    }

    /// Return `true` if `entity` refers to a currently alive entity with matching generation.
    #[inline]
    pub fn is_alive(&self, entity: EntityId) -> bool {
        self.live_meta(entity).is_some()
    }

    /// Inspect raw [`EntityMeta`] for a live entity.
    #[inline]
    pub fn entity_meta(&self, entity: EntityId) -> Option<EntityMeta> {
        self.live_meta(entity)
    }

    /// Set one or more 4-bit entity flags on `entity`, returning the updated `EntityId`.
    pub fn set_flag(&mut self, entity: EntityId, flag: u8) -> WorldResult<EntityId> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let new_flags = meta.flags | (flag & 0x0F);
        self.entity_meta[entity.index() as usize].flags = new_flags;
        let canonical = self.canonical_id_for_meta(meta);
        Ok(canonical.with_flags_replaced(new_flags))
    }

    /// Clear one or more 4-bit entity flags on `entity`, returning the updated `EntityId`.
    pub fn clear_flag(&mut self, entity: EntityId, flag: u8) -> WorldResult<EntityId> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let new_flags = meta.flags & !(flag & 0x0F);
        self.entity_meta[entity.index() as usize].flags = new_flags;
        let canonical = self.canonical_id_for_meta(meta);
        Ok(canonical.with_flags_replaced(new_flags))
    }

    /// Check whether `entity` is alive and currently has all bits in `flag` set.
    #[inline]
    pub fn has_flag(&self, entity: EntityId, flag: u8) -> bool {
        let masked = flag & 0x0F;
        masked != 0
            && self
                .live_meta(entity)
                .map(|m| (m.flags & masked) == masked)
                .unwrap_or(false)
    }

    /// Convenience check for `FLAG_HUMAN_LOCKED`.
    #[inline]
    pub fn is_human_locked(&self, entity: EntityId) -> bool {
        self.has_flag(entity, FLAG_HUMAN_LOCKED)
    }

    /// Convenience check for `FLAG_UNREVIEWED`.
    #[inline]
    pub fn is_unreviewed(&self, entity: EntityId) -> bool {
        self.has_flag(entity, FLAG_UNREVIEWED)
    }

    /// Return all live entities stamped with their current flags in deterministic sorted `EntityId` order.
    pub fn entities(&self) -> Vec<EntityId> {
        let mut out = Vec::with_capacity(self.entity_count);
        for arch in &self.archetypes {
            for chunk in arch.chunks() {
                for &canonical in &chunk.entities {
                    let meta = self.entity_meta[canonical.index() as usize];
                    debug_assert!(meta.alive);
                    out.push(canonical.with_flags_replaced(meta.flags));
                }
            }
        }
        out.sort();
        out
    }

    // -------------------------------------------------------------------------
    // Typed Component Getters, Mutable Getters, Setters & Removers
    // -------------------------------------------------------------------------

    pub fn set_local_transform(&mut self, entity: EntityId, value: LocalTransform) -> WorldResult<()> {
        self.set_copy_component(entity, COMP_BIT_LOCAL_TRANSFORM, COMP_LOCAL_TRANSFORM, value)
    }

    #[inline]
    pub fn get_local_transform(&self, entity: EntityId) -> Option<&LocalTransform> {
        self.get_copy_component(entity, COMP_BIT_LOCAL_TRANSFORM)
    }

    #[inline]
    pub fn get_local_transform_mut(&mut self, entity: EntityId) -> Option<&mut LocalTransform> {
        self.get_copy_component_mut(entity, COMP_BIT_LOCAL_TRANSFORM)
    }

    pub fn remove_local_transform(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_bit(entity, COMP_LOCAL_TRANSFORM)
    }

    pub fn set_global_transform(&mut self, entity: EntityId, value: GlobalTransform) -> WorldResult<()> {
        self.set_copy_component(entity, COMP_BIT_GLOBAL_TRANSFORM, COMP_GLOBAL_TRANSFORM, value)
    }

    #[inline]
    pub fn get_global_transform(&self, entity: EntityId) -> Option<&GlobalTransform> {
        self.get_copy_component(entity, COMP_BIT_GLOBAL_TRANSFORM)
    }

    #[inline]
    pub fn get_global_transform_mut(&mut self, entity: EntityId) -> Option<&mut GlobalTransform> {
        self.get_copy_component_mut(entity, COMP_BIT_GLOBAL_TRANSFORM)
    }

    pub fn remove_global_transform(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_bit(entity, COMP_GLOBAL_TRANSFORM)
    }

    pub fn set_velocity(&mut self, entity: EntityId, value: Velocity) -> WorldResult<()> {
        self.set_copy_component(entity, COMP_BIT_VELOCITY, COMP_VELOCITY, value)
    }

    #[inline]
    pub fn get_velocity(&self, entity: EntityId) -> Option<&Velocity> {
        self.get_copy_component(entity, COMP_BIT_VELOCITY)
    }

    #[inline]
    pub fn get_velocity_mut(&mut self, entity: EntityId) -> Option<&mut Velocity> {
        self.get_copy_component_mut(entity, COMP_BIT_VELOCITY)
    }

    pub fn remove_velocity(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_bit(entity, COMP_VELOCITY)
    }

    pub fn set_health(&mut self, entity: EntityId, value: Health) -> WorldResult<()> {
        self.set_copy_component(entity, COMP_BIT_HEALTH, COMP_HEALTH, value)
    }

    #[inline]
    pub fn get_health(&self, entity: EntityId) -> Option<&Health> {
        self.get_copy_component(entity, COMP_BIT_HEALTH)
    }

    #[inline]
    pub fn get_health_mut(&mut self, entity: EntityId) -> Option<&mut Health> {
        self.get_copy_component_mut(entity, COMP_BIT_HEALTH)
    }

    pub fn remove_health(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_bit(entity, COMP_HEALTH)
    }

    pub fn set_dash_state(&mut self, entity: EntityId, value: DashState) -> WorldResult<()> {
        self.set_copy_component(entity, COMP_BIT_DASH_STATE, COMP_DASH_STATE, value)
    }

    #[inline]
    pub fn get_dash_state(&self, entity: EntityId) -> Option<&DashState> {
        self.get_copy_component(entity, COMP_BIT_DASH_STATE)
    }

    #[inline]
    pub fn get_dash_state_mut(&mut self, entity: EntityId) -> Option<&mut DashState> {
        self.get_copy_component_mut(entity, COMP_BIT_DASH_STATE)
    }

    pub fn remove_dash_state(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_bit(entity, COMP_DASH_STATE)
    }

    pub fn set_player_controlled(
        &mut self,
        entity: EntityId,
        value: PlayerControlled,
    ) -> WorldResult<()> {
        self.set_copy_component(
            entity,
            COMP_BIT_PLAYER_CONTROLLED,
            COMP_PLAYER_CONTROLLED,
            value,
        )
    }

    #[inline]
    pub fn get_player_controlled(&self, entity: EntityId) -> Option<&PlayerControlled> {
        self.get_copy_component(entity, COMP_BIT_PLAYER_CONTROLLED)
    }

    #[inline]
    pub fn get_player_controlled_mut(&mut self, entity: EntityId) -> Option<&mut PlayerControlled> {
        self.get_copy_component_mut(entity, COMP_BIT_PLAYER_CONTROLLED)
    }

    pub fn remove_player_controlled(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_bit(entity, COMP_PLAYER_CONTROLLED)
    }

    pub fn set_physics_body(&mut self, entity: EntityId, value: PhysicsBody) -> WorldResult<()> {
        self.set_copy_component(entity, COMP_BIT_PHYSICS_BODY, COMP_PHYSICS_BODY, value)
    }

    #[inline]
    pub fn get_physics_body(&self, entity: EntityId) -> Option<&PhysicsBody> {
        self.get_copy_component(entity, COMP_BIT_PHYSICS_BODY)
    }

    #[inline]
    pub fn get_physics_body_mut(&mut self, entity: EntityId) -> Option<&mut PhysicsBody> {
        self.get_copy_component_mut(entity, COMP_BIT_PHYSICS_BODY)
    }

    pub fn remove_physics_body(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_bit(entity, COMP_PHYSICS_BODY)
    }

    pub fn set_semantic_meta(&mut self, entity: EntityId, value: SemanticMeta) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let old_mask = self.archetypes[meta.archetype_id as usize].component_mask;
        let new_mask = old_mask | COMP_SEMANTIC_META;
        if old_mask != new_mask {
            self.migrate_entity(entity, new_mask)?;
        }
        let meta = self.entity_meta[entity.index() as usize];
        if let Some(slot) = self.archetypes[meta.archetype_id as usize]
            .get_semantic_mut(meta.chunk_idx, meta.row_idx)
        {
            *slot = value;
        }
        Ok(())
    }

    #[inline]
    pub fn get_semantic_meta(&self, entity: EntityId) -> Option<&SemanticMeta> {
        let meta = self.live_meta(entity)?;
        self.archetypes[meta.archetype_id as usize].get_semantic(meta.chunk_idx, meta.row_idx)
    }

    #[inline]
    pub fn get_semantic_meta_mut(&mut self, entity: EntityId) -> Option<&mut SemanticMeta> {
        let meta = self.live_meta(entity)?;
        self.archetypes[meta.archetype_id as usize].get_semantic_mut(meta.chunk_idx, meta.row_idx)
    }

    pub fn remove_semantic_meta(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_bit(entity, COMP_SEMANTIC_META)
    }

    // -------------------------------------------------------------------------
    // High-Throughput Contiguous SoA Batch Sweeps
    // -------------------------------------------------------------------------

    /// Sweep all archetypes containing both `LocalTransform` and `Velocity` directly over
    /// 64-byte aligned contiguous SoA slices.
    pub fn for_each_local_transform_velocity_mut(
        &mut self,
        mut f: impl FnMut(&[EntityId], &mut [LocalTransform], &[Velocity]),
    ) {
        let required = COMP_LOCAL_TRANSFORM | COMP_VELOCITY;
        for arch in &mut self.archetypes {
            if (arch.component_mask & required) == required {
                arch.for_each_chunk_mut_and_ref::<LocalTransform, Velocity>(
                    COMP_BIT_LOCAL_TRANSFORM,
                    COMP_BIT_VELOCITY,
                    &mut f,
                );
            }
        }
    }

    /// Sweep all archetypes containing both `DashState` and `Velocity` directly over SoA slices.
    pub fn for_each_dash_velocity_mut(
        &mut self,
        mut f: impl FnMut(&[EntityId], &mut [DashState], &mut [Velocity]),
    ) {
        let required = COMP_DASH_STATE | COMP_VELOCITY;
        for arch in &mut self.archetypes {
            if (arch.component_mask & required) == required {
                arch.for_each_chunk_pair_mut::<DashState, Velocity>(
                    COMP_BIT_DASH_STATE,
                    COMP_BIT_VELOCITY,
                    &mut f,
                );
            }
        }
    }

    /// Integrate `LocalTransform.position += Velocity.linear * dt` across all matching SoA chunks.
    pub fn integrate_velocities(&mut self, dt: f32) {
        self.for_each_local_transform_velocity_mut(|_ids, transforms, velocities| {
            for (t, v) in transforms.iter_mut().zip(velocities.iter()) {
                t.position += v.linear * dt;
            }
        });
    }

    // -------------------------------------------------------------------------
    // Hierarchy API
    // -------------------------------------------------------------------------

    #[inline]
    pub fn hierarchy(&self) -> &HierarchyGraph {
        &self.hierarchy
    }

    /// Attach `child` under `parent`, rejecting dead entities or cycles (`SAG_E031_HIERARCHY_CYCLE`).
    pub fn set_parent(&mut self, child: EntityId, parent: EntityId) -> WorldResult<()> {
        if !self.is_alive(child) {
            return Err(WorldError::EntityNotFound(child));
        }
        if !self.is_alive(parent) {
            return Err(WorldError::EntityNotFound(parent));
        }
        self.hierarchy.set_parent(child, parent)
    }

    /// Detach `child` from its current parent.
    pub fn clear_parent(&mut self, child: EntityId) -> WorldResult<()> {
        if !self.is_alive(child) {
            return Err(WorldError::EntityNotFound(child));
        }
        self.hierarchy.clear_parent(child);
        Ok(())
    }

    #[inline]
    pub fn parent_of(&self, entity: EntityId) -> Option<EntityId> {
        self.hierarchy.parent_of(entity)
    }

    #[inline]
    pub fn children_of(&self, entity: EntityId) -> Vec<EntityId> {
        self.hierarchy.children_of(entity)
    }

    /// Propagate `LocalTransform` -> `GlobalTransform` depth-by-depth across all hierarchy levels.
    ///
    /// Automatically ensures every entity with a `LocalTransform` also has a `GlobalTransform` column.
    pub fn sync_hierarchy(&mut self) {
        // Ensure all entities with LocalTransform have GlobalTransform allocated.
        let mut need_global = Vec::new();
        for arch in &self.archetypes {
            if (arch.component_mask & COMP_LOCAL_TRANSFORM) != 0
                && (arch.component_mask & COMP_GLOBAL_TRANSFORM) == 0
            {
                for chunk in arch.chunks() {
                    need_global.extend_from_slice(&chunk.entities);
                }
            }
        }
        for id in need_global {
            let _ = self.set_global_transform(id, GlobalTransform::default());
        }

        // Level 0: sweep all root / unparented entities with LocalTransform + GlobalTransform.
        let required = COMP_LOCAL_TRANSFORM | COMP_GLOBAL_TRANSFORM;
        let hierarchy = &self.hierarchy;
        for arch in &mut self.archetypes {
            if (arch.component_mask & required) == required {
                arch.for_each_chunk_mut_and_ref::<GlobalTransform, LocalTransform>(
                    COMP_BIT_GLOBAL_TRANSFORM,
                    COMP_BIT_LOCAL_TRANSFORM,
                    |ids, globals, locals| {
                        for ((&id, g), l) in ids.iter().zip(globals.iter_mut()).zip(locals.iter()) {
                            if hierarchy.parent_of(id).is_none() {
                                g.matrix = l.to_matrix();
                            }
                        }
                    },
                );
            }
        }

        // Levels 1..N: depth-by-depth sweep where every parent's GlobalTransform is already finalized.
        let entity_meta = &self.entity_meta;
        let archetypes = &mut self.archetypes;
        for depth in 1..hierarchy.levels().len() {
            for entry in &hierarchy.levels()[depth] {
                let parent_mat = read_global_mat(entity_meta, archetypes, entry.parent)
                    .unwrap_or(Mat4::IDENTITY);
                let local_mat = read_local_mat(entity_meta, archetypes, entry.entity)
                    .unwrap_or(Mat4::IDENTITY);
                write_global_mat(
                    entity_meta,
                    archetypes,
                    entry.entity,
                    parent_mat * local_mat,
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // Sparse Tags & Relations API
    // -------------------------------------------------------------------------

    #[inline]
    pub fn sparse(&self) -> &SparseTable {
        &self.sparse
    }

    #[inline]
    pub fn sparse_mut(&mut self) -> &mut SparseTable {
        &mut self.sparse
    }

    pub fn add_tag(&mut self, entity: EntityId, tag: impl Into<String>) -> WorldResult<bool> {
        if !self.is_alive(entity) {
            return Err(WorldError::EntityNotFound(entity));
        }
        Ok(self.sparse.add_tag(entity, tag))
    }

    pub fn remove_tag(&mut self, entity: EntityId, tag: &str) -> WorldResult<bool> {
        if !self.is_alive(entity) {
            return Err(WorldError::EntityNotFound(entity));
        }
        Ok(self.sparse.remove_tag(entity, tag))
    }

    #[inline]
    pub fn has_tag(&self, entity: EntityId, tag: &str) -> bool {
        self.is_alive(entity) && self.sparse.has_tag(entity, tag)
    }

    pub fn add_relation(
        &mut self,
        source: EntityId,
        kind: impl Into<String>,
        target: EntityId,
    ) -> WorldResult<bool> {
        if !self.is_alive(source) {
            return Err(WorldError::EntityNotFound(source));
        }
        if !self.is_alive(target) {
            return Err(WorldError::EntityNotFound(target));
        }
        Ok(self.sparse.add_relation(source, kind, target))
    }

    pub fn remove_relation(
        &mut self,
        source: EntityId,
        kind: &str,
        target: EntityId,
    ) -> WorldResult<bool> {
        if !self.is_alive(source) {
            return Err(WorldError::EntityNotFound(source));
        }
        Ok(self.sparse.remove_relation(source, kind, target))
    }

    // -------------------------------------------------------------------------
    // Schema Registry API
    // -------------------------------------------------------------------------

    #[inline]
    pub fn schemas(&self) -> &SchemaRegistry {
        &self.schemas
    }

    #[inline]
    pub fn schemas_mut(&mut self) -> &mut SchemaRegistry {
        &mut self.schemas
    }

    // -------------------------------------------------------------------------
    // CoW Snapshots, Rollback, Forking & Deterministic State Hashing
    // -------------------------------------------------------------------------

    #[inline]
    pub fn snapshots(&self) -> &SnapshotRing {
        &self.snapshots
    }

    /// Capture an O(chunks) Copy-on-Write [`WorldSnapshot`] at the current tick and store it
    /// in the internal [`SnapshotRing`].
    pub fn commit_snapshot(&mut self) -> WorldSnapshot {
        let snap = self.create_snapshot();
        self.snapshots.commit(snap.clone());
        snap
    }

    /// Rewind this world to the exact CoW snapshot stored at `tick`.
    pub fn restore_snapshot(&mut self, tick: u64) -> WorldResult<()> {
        let snap = self
            .snapshots
            .get(tick)
            .cloned()
            .ok_or(WorldError::SnapshotNotFound(tick))?;
        self.restore_from_snapshot(&snap);
        Ok(())
    }

    /// Restore this world from an externally held [`WorldSnapshot`].
    pub fn restore_from_snapshot(&mut self, snap: &WorldSnapshot) {
        self.tick = snap.tick;
        self.next_index = snap.next_index;
        self.free_indices = snap.free_indices.clone();
        self.entity_meta = snap.entity_meta.clone();
        self.archetypes = snap.archetypes.iter().map(ArchetypeStore::clone_cow).collect();
        self.archetype_by_mask = snap.archetype_by_mask.clone();
        self.sparse = snap.sparse.clone();
        self.hierarchy = snap.hierarchy.clone();
        self.schemas = snap.schemas.clone();
        self.entity_count = snap.entity_count;
        // Reset physics cache so next step/rebuild reflects restored entities cleanly.
        self.physics = PhysicsWorld::with_gravity(self.physics.gravity);
    }

    /// Fork an independent `World` sharing all 16 KiB SoA chunks Copy-on-Write (`Arc::clone`).
    ///
    /// Mutating the forked world (e.g., for headless 300-tick AI verification) copies only the
    /// chunks actually modified and never affects the parent `World`.
    pub fn fork_snapshot(&self) -> World {
        World {
            tick: self.tick,
            next_index: self.next_index,
            free_indices: self.free_indices.clone(),
            entity_meta: self.entity_meta.clone(),
            archetypes: self
                .archetypes
                .iter()
                .map(ArchetypeStore::clone_cow)
                .collect(),
            archetype_by_mask: self.archetype_by_mask.clone(),
            sparse: self.sparse.clone(),
            hierarchy: self.hierarchy.clone(),
            schemas: self.schemas.clone(),
            snapshots: SnapshotRing::new(self.snapshots.max_snapshots()),
            physics: PhysicsWorld::with_gravity(self.physics.gravity),
            entity_count: self.entity_count,
        }
    }

    /// Fork a new `World` directly from a historical snapshot retained at `tick`.
    pub fn fork_from_tick(&self, tick: u64) -> WorldResult<World> {
        let snap = self
            .snapshots
            .get(tick)
            .ok_or(WorldError::SnapshotNotFound(tick))?;
        let mut forked = World::with_snapshot_capacity(self.snapshots.max_snapshots());
        forked.physics = PhysicsWorld::with_gravity(self.physics.gravity);
        forked.restore_from_snapshot(snap);
        Ok(forked)
    }

    /// Compute a canonical 256-bit `blake3` state digest across tick, all live entities
    /// (in deterministic sorted `EntityId` order), component payloads, hierarchy, and sparse tables.
    pub fn state_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.tick.to_le_bytes());

        let entities = self.entities();
        hasher.update(&(entities.len() as u64).to_le_bytes());

        for id in entities {
            hasher.update(&id.raw().to_le_bytes());
            let meta = self.entity_meta[id.index() as usize];
            let arch = &self.archetypes[meta.archetype_id as usize];
            hasher.update(&arch.component_mask.to_le_bytes());

            if let Some(c) = arch.get_component::<LocalTransform>(
                COMP_BIT_LOCAL_TRANSFORM,
                meta.chunk_idx,
                meta.row_idx,
            ) {
                c.hash_into(&mut hasher);
            }
            if let Some(c) = arch.get_component::<GlobalTransform>(
                COMP_BIT_GLOBAL_TRANSFORM,
                meta.chunk_idx,
                meta.row_idx,
            ) {
                c.hash_into(&mut hasher);
            }
            if let Some(c) =
                arch.get_component::<Velocity>(COMP_BIT_VELOCITY, meta.chunk_idx, meta.row_idx)
            {
                c.hash_into(&mut hasher);
            }
            if let Some(c) =
                arch.get_component::<Health>(COMP_BIT_HEALTH, meta.chunk_idx, meta.row_idx)
            {
                c.hash_into(&mut hasher);
            }
            if let Some(c) =
                arch.get_component::<DashState>(COMP_BIT_DASH_STATE, meta.chunk_idx, meta.row_idx)
            {
                c.hash_into(&mut hasher);
            }
            if let Some(c) = arch.get_component::<PlayerControlled>(
                COMP_BIT_PLAYER_CONTROLLED,
                meta.chunk_idx,
                meta.row_idx,
            ) {
                c.hash_into(&mut hasher);
            }
            if let Some(c) = arch.get_component::<PhysicsBody>(
                COMP_BIT_PHYSICS_BODY,
                meta.chunk_idx,
                meta.row_idx,
            ) {
                c.hash_into(&mut hasher);
            }
            if let Some(c) = arch.get_semantic(meta.chunk_idx, meta.row_idx) {
                c.hash_into(&mut hasher);
            }
        }

        self.hierarchy.hash_into(&mut hasher);
        self.sparse.hash_into(&mut hasher);

        *hasher.finalize().as_bytes()
    }

    // -------------------------------------------------------------------------
    // Physics Bridge API
    // -------------------------------------------------------------------------

    #[inline]
    pub fn physics(&self) -> &PhysicsWorld {
        &self.physics
    }

    #[inline]
    pub fn physics_mut(&mut self) -> &mut PhysicsWorld {
        &mut self.physics
    }

    /// Rebuild the embedded [`PhysicsWorld`] from this world's current physics entities.
    pub fn rebuild_physics(&mut self) {
        let mut phys = std::mem::take(&mut self.physics);
        phys.rebuild_from_world(self);
        self.physics = phys;
    }

    /// Step the embedded deterministic Rapier3D physics simulation by `dt` seconds.
    pub fn step_physics(&mut self, dt: f32) {
        let mut phys = std::mem::take(&mut self.physics);
        phys.step(self, dt);
        self.physics = phys;
    }

    // -------------------------------------------------------------------------
    // Private Helpers
    // -------------------------------------------------------------------------

    fn create_snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            tick: self.tick,
            state_hash: self.state_hash(),
            next_index: self.next_index,
            free_indices: self.free_indices.clone(),
            entity_meta: self.entity_meta.clone(),
            archetypes: self
                .archetypes
                .iter()
                .map(ArchetypeStore::clone_cow)
                .collect(),
            archetype_by_mask: self.archetype_by_mask.clone(),
            sparse: self.sparse.clone(),
            hierarchy: self.hierarchy.clone(),
            schemas: self.schemas.clone(),
            entity_count: self.entity_count,
        }
    }

    #[inline]
    fn live_meta(&self, entity: EntityId) -> Option<EntityMeta> {
        if entity.is_invalid() {
            return None;
        }
        let meta = *self.entity_meta.get(entity.index() as usize)?;
        if meta.alive && meta.generation == entity.generation() {
            Some(meta)
        } else {
            None
        }
    }

    #[inline]
    fn canonical_id_for_meta(&self, meta: EntityMeta) -> EntityId {
        self.archetypes[meta.archetype_id as usize].chunks()[meta.chunk_idx as usize].entities
            [meta.row_idx as usize]
    }

    fn get_or_create_archetype(&mut self, mask: ComponentMask) -> u32 {
        if let Some(&id) = self.archetype_by_mask.get(&mask) {
            return id;
        }
        let id = self.archetypes.len() as u32;
        self.archetypes.push(ArchetypeStore::new(id, mask));
        self.archetype_by_mask.insert(mask, id);
        id
    }

    fn migrate_entity(&mut self, entity: EntityId, new_mask: ComponentMask) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let old_arch_id = meta.archetype_id;
        if self.archetypes[old_arch_id as usize].component_mask == new_mask {
            return Ok(());
        }

        let new_arch_id = self.get_or_create_archetype(new_mask);
        let canonical = self.canonical_id_for_meta(meta);
        let (new_chunk, new_row) = self.archetypes[new_arch_id as usize].push_empty_row(canonical);

        if old_arch_id < new_arch_id {
            let (left, right) = self.archetypes.split_at_mut(new_arch_id as usize);
            right[0].copy_overlapping_row_from(
                new_chunk,
                new_row,
                &left[old_arch_id as usize],
                meta.chunk_idx,
                meta.row_idx,
            );
        } else {
            let (left, right) = self.archetypes.split_at_mut(old_arch_id as usize);
            left[new_arch_id as usize].copy_overlapping_row_from(
                new_chunk,
                new_row,
                &right[0],
                meta.chunk_idx,
                meta.row_idx,
            );
        }

        let moved = self.archetypes[old_arch_id as usize].swap_remove(meta.chunk_idx, meta.row_idx);
        if let Some(moved_id) = moved {
            self.entity_meta[moved_id.index() as usize].row_idx = meta.row_idx;
        }

        let slot = &mut self.entity_meta[entity.index() as usize];
        slot.archetype_id = new_arch_id;
        slot.chunk_idx = new_chunk;
        slot.row_idx = new_row;
        Ok(())
    }

    fn set_copy_component<T: Copy + 'static>(
        &mut self,
        entity: EntityId,
        bit_index: u8,
        mask_bit: ComponentMask,
        value: T,
    ) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let old_mask = self.archetypes[meta.archetype_id as usize].component_mask;
        let new_mask = old_mask | mask_bit;
        if old_mask != new_mask {
            self.migrate_entity(entity, new_mask)?;
        }
        let meta = self.entity_meta[entity.index() as usize];
        self.archetypes[meta.archetype_id as usize].set_component(
            bit_index,
            meta.chunk_idx,
            meta.row_idx,
            value,
        );
        Ok(())
    }

    #[inline]
    fn get_copy_component<T: Copy + 'static>(&self, entity: EntityId, bit_index: u8) -> Option<&T> {
        let meta = self.live_meta(entity)?;
        self.archetypes[meta.archetype_id as usize].get_component(
            bit_index,
            meta.chunk_idx,
            meta.row_idx,
        )
    }

    #[inline]
    fn get_copy_component_mut<T: Copy + 'static>(
        &mut self,
        entity: EntityId,
        bit_index: u8,
    ) -> Option<&mut T> {
        let meta = self.live_meta(entity)?;
        self.archetypes[meta.archetype_id as usize].get_component_mut(
            bit_index,
            meta.chunk_idx,
            meta.row_idx,
        )
    }

    fn remove_component_bit(
        &mut self,
        entity: EntityId,
        mask_bit: ComponentMask,
    ) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let old_mask = self.archetypes[meta.archetype_id as usize].component_mask;
        let new_mask = old_mask & !mask_bit;
        if old_mask != new_mask {
            self.migrate_entity(entity, new_mask)?;
        }
        Ok(())
    }
}

#[inline]
fn read_local_mat(
    entity_meta: &[EntityMeta],
    archetypes: &[ArchetypeStore],
    entity: EntityId,
) -> Option<Mat4> {
    let meta = *entity_meta.get(entity.index() as usize)?;
    if !meta.alive || meta.generation != entity.generation() {
        return None;
    }
    archetypes[meta.archetype_id as usize]
        .get_component::<LocalTransform>(COMP_BIT_LOCAL_TRANSFORM, meta.chunk_idx, meta.row_idx)
        .map(|l| l.to_matrix())
}

#[inline]
fn read_global_mat(
    entity_meta: &[EntityMeta],
    archetypes: &[ArchetypeStore],
    entity: EntityId,
) -> Option<Mat4> {
    let meta = *entity_meta.get(entity.index() as usize)?;
    if !meta.alive || meta.generation != entity.generation() {
        return None;
    }
    archetypes[meta.archetype_id as usize]
        .get_component::<GlobalTransform>(COMP_BIT_GLOBAL_TRANSFORM, meta.chunk_idx, meta.row_idx)
        .map(|g| g.matrix)
}

#[inline]
fn write_global_mat(
    entity_meta: &[EntityMeta],
    archetypes: &mut [ArchetypeStore],
    entity: EntityId,
    matrix: Mat4,
) {
    let Some(&meta) = entity_meta.get(entity.index() as usize) else {
        return;
    };
    if !meta.alive || meta.generation != entity.generation() {
        return;
    }
    if let Some(g) = archetypes[meta.archetype_id as usize].get_component_mut::<GlobalTransform>(
        COMP_BIT_GLOBAL_TRANSFORM,
        meta.chunk_idx,
        meta.row_idx,
    ) {
        g.matrix = matrix;
    }
}
