//! Dynamic `65,535`-Component Archetypal SoA [`World`] with `TableGraph` O(1) transitions,
//! paged CoW [`EntityMetaTable`], parallel work-stealing chunk execution, dirty-driven hierarchy
//! propagation (`SocketHash` aware), binary `ColumnPatchPlan` live migration, rollback-complete
//! physics + blueprint snapshots, and parallel `LtHash` Merkle `state_hash()` (`TDD-004`).

use crate::cell::WorldPos;
use crate::chunk::{
    signature_from_mask, ArchetypeChunk, ArchetypeStore, ColumnLayout, TableGraph, TableSignature,
};
use crate::components::{
    ArchetypeInstance, ArchetypeRegistry, BodyKind, ComponentMask, ComponentRegistry, DashState,
    GlobalTransform, Health, LocalTransform, PhysicsBody, PlayerControlled, PrevGlobalTransform,
    SemanticMeta, Velocity, COMP_BIT_ARCHETYPE_INSTANCE, COMP_BIT_DASH_STATE,
    COMP_BIT_GLOBAL_TRANSFORM, COMP_BIT_HEALTH, COMP_BIT_LOCAL_TRANSFORM, COMP_BIT_PAWN,
    COMP_BIT_PAWN_INPUT, COMP_BIT_PHYSICS_BODY, COMP_BIT_PLAYER_CONTROLLED,
    COMP_BIT_PLAYER_CONTROLLER, COMP_BIT_PLAYER_START, COMP_BIT_PREV_GLOBAL_TRANSFORM,
    COMP_BIT_VELOCITY, COMP_BIT_WORLD_POS, COMP_DASH_STATE, COMP_GLOBAL_TRANSFORM,
    COMP_ID_ARCHETYPE_INSTANCE, COMP_ID_DASH_STATE, COMP_ID_GLOBAL_TRANSFORM, COMP_ID_HEALTH,
    COMP_ID_LOCAL_TRANSFORM, COMP_ID_PAWN, COMP_ID_PAWN_INPUT, COMP_ID_PHYSICS_BODY,
    COMP_ID_PLAYER_CONTROLLED, COMP_ID_PLAYER_CONTROLLER, COMP_ID_PLAYER_START,
    COMP_ID_PREV_GLOBAL_TRANSFORM, COMP_ID_SEMANTIC_META, COMP_ID_VELOCITY, COMP_ID_WORLD_POS,
    COMP_LOCAL_TRANSFORM, COMP_VELOCITY,
};
use crate::entity::{
    ComponentId, EcsTableId, EntityId, EntityMeta, EntityMetaTable, ObjectArchetypeId, SocketHash,
    FLAG_HUMAN_LOCKED, FLAG_UNREVIEWED,
};
use crate::error::{WorldError, WorldResult};
use crate::gameplay::{GameModeRules, Pawn, PlayerController, PlayerStart};
use crate::hierarchy::HierarchyGraph;
use crate::physics::{PhysicsBackend, PhysicsWorld};
use crate::schema::{ColumnPatchPlan, SchemaRegistry};
use crate::snapshot::{BlueprintRuntimeBlob, SnapshotRing, WorldSnapshot};
use crate::sparse::{PagedSparseSet, SparseTable};
use crate::spatial::SpatialGrid;
use bytemuck::Pod;
use glam::Mat4;
use sag_kernel::JobPool;
use sag_sdk::PawnInputState;
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static NEXT_RUNTIME_SYNC_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn alloc_runtime_sync_id() -> u64 {
    NEXT_RUNTIME_SYNC_ID.fetch_add(1, Ordering::Relaxed)
}

/// Custom AI-first Archetypal SoA ECS World with Copy-on-Write Snapshots, `TableGraph` transitions,
/// Depth-Bucketed Hierarchy, `PagedSparseSet` side storage, Runtime Schema Registry, and Deterministic Rapier3D Bridge.
#[derive(Debug)]
pub struct World {
    tick: u64,
    next_index: u32,
    free_indices: Arc<Vec<u32>>,
    entity_meta: EntityMetaTable,
    archetypes: Vec<ArchetypeStore>,
    low_mask_table: BTreeMap<ComponentMask, u32>,
    signature_to_table: Arc<BTreeMap<TableSignature, EcsTableId>>,
    table_graph: Arc<TableGraph>,
    component_registry: Arc<ComponentRegistry>,
    object_archetypes: Arc<ArchetypeRegistry>,
    game_mode_rules: Option<Arc<GameModeRules>>,
    sparse: SparseTable,
    blueprint_runtimes: PagedSparseSet<BlueprintRuntimeBlob>,
    hierarchy: HierarchyGraph,
    schemas: Arc<SchemaRegistry>,
    snapshots: SnapshotRing,
    physics: PhysicsWorld,
    spatial_grid: SpatialGrid,
    entity_count: usize,
    timeline_epoch: u64,
    runtime_sync_id: u64,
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
        let component_registry = ComponentRegistry::with_builtins();
        let mut archetypes = Vec::new();
        let mut low_mask_table = BTreeMap::new();
        let mut sig_map = BTreeMap::new();

        let empty_sig = TableSignature::new();
        archetypes.push(ArchetypeStore::from_signature(
            EcsTableId(0),
            empty_sig.clone(),
            &component_registry,
        ));
        low_mask_table.insert(0, 0);
        sig_map.insert(empty_sig, EcsTableId(0));

        Self {
            tick: 0,
            next_index: 0,
            free_indices: Arc::new(Vec::new()),
            entity_meta: EntityMetaTable::new(),
            archetypes,
            low_mask_table,
            signature_to_table: Arc::new(sig_map),
            table_graph: Arc::new(TableGraph::default()),
            component_registry: Arc::new(component_registry),
            object_archetypes: Arc::new(ArchetypeRegistry::new()),
            game_mode_rules: None,
            sparse: SparseTable::new(),
            blueprint_runtimes: PagedSparseSet::new(),
            hierarchy: HierarchyGraph::new(),
            schemas: Arc::new(SchemaRegistry::with_core_schemas()),
            snapshots: SnapshotRing::new(max_snapshots),
            physics: PhysicsWorld::new(),
            spatial_grid: SpatialGrid::new(),
            entity_count: 0,
            timeline_epoch: alloc_runtime_sync_id(),
            runtime_sync_id: alloc_runtime_sync_id(),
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

    /// Number of allocated ECS table (`ArchetypeStore`) instances.
    #[inline]
    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    /// Read-only access to the underlying SoA archetype stores.
    #[inline]
    pub fn archetypes(&self) -> &[ArchetypeStore] {
        &self.archetypes
    }

    /// Mutable access to underlying SoA archetype stores (for `sag-plugins` `SagColumnView` execution).
    #[inline]
    pub fn archetypes_mut(&mut self) -> &mut [ArchetypeStore] {
        &mut self.archetypes
    }

    /// Dynamic `0..=65,534` component registry.
    #[inline]
    pub fn component_registry(&self) -> &ComponentRegistry {
        &self.component_registry
    }

    /// Authored Object Archetype registry (`objects/<slug>/archetype.ron`, `XDRIFT-10`).
    #[inline]
    pub fn object_archetypes(&self) -> &ArchetypeRegistry {
        &self.object_archetypes
    }

    #[inline]
    pub fn object_archetypes_mut(&mut self) -> &mut ArchetypeRegistry {
        Arc::make_mut(&mut self.object_archetypes)
    }

    /// Spawn a new empty entity in partition `0` with flags `0`.
    #[inline]
    pub fn spawn(&mut self) -> EntityId {
        self.spawn_in_partition(0, 0)
    }

    /// Spawn a new entity with full 8-bit `domain_partition` (`0..=255`) and 16-bit `flags_u16` (`TDD-004`).
    ///
    /// Returns an immutable [`EntityId`] (`[32b slot | 24b NonZero gen | 8b domain_partition]`);
    /// all mutable flags reside exclusively inside [`EntityMeta`].
    pub fn spawn_v2(&mut self, domain_partition: u8, flags_u16: u16) -> EntityId {
        let low_flags = (flags_u16 as u8) & 0x0F;
        let (index, generation) = if let Some(idx) = self.pop_free_index() {
            let gen_val = self.entity_meta.get(idx as usize).unwrap().generation;
            (idx, gen_val)
        } else {
            let idx = self.next_index;
            assert!(idx < u32::MAX, "entity index overflow (u32::MAX reserved for INVALID)");
            self.next_index = idx + 1;
            let gen_val = 1u32;
            self.entity_meta.push(EntityMeta {
                generation: gen_val,
                alive: false,
                ..Default::default()
            });
            (idx, gen_val)
        };

        let canonical = EntityId::new_canonical(index, generation, domain_partition);
        let (chunk_idx, row_idx) = self.archetypes[0].push_empty_row_with_registry(
            canonical,
            &self.component_registry,
            self.tick,
        );
        *self.entity_meta.get_mut(index as usize).unwrap() = EntityMeta {
            generation,
            archetype_id: 0,
            chunk_idx,
            row_idx,
            flags: low_flags,
            alive: true,
            flags_u16,
            domain_partition,
        };
        self.entity_count += 1;
        canonical
    }

    /// Spawn a new empty entity in the given 8-bit `partition` (`0..=255`) and initial `flags` (`EntityMeta`).
    #[inline]
    pub fn spawn_in_partition(&mut self, partition: u8, flags: u8) -> EntityId {
        let flags_masked = flags & 0x0F;
        self.spawn_v2(partition, u16::from(flags_masked))
    }

    /// Bulk-spawns `count` entities directly into the target SoA table matching `signature`
    /// with zero intermediate `archetypes[0]` migrations!
    pub fn spawn_batch_with_signature(
        &mut self,
        count: usize,
        signature: &[ComponentId],
    ) -> Vec<EntityId> {
        let mut sig = TableSignature::from_slice(signature);
        sig.sort_unstable();
        sig.dedup();
        let table_id = self.get_or_create_table_by_signature(&sig);
        let arch_idx = table_id.0 as usize;

        self.entity_meta.reserve(count);
        let mut out = Vec::with_capacity(count);

        for _ in 0..count {
            let (index, generation) = if let Some(idx) = self.pop_free_index() {
                let gen_val = self.entity_meta.get(idx as usize).unwrap().generation;
                (idx, gen_val)
            } else {
                let idx = self.next_index;
                self.next_index = self.next_index.checked_add(1).expect("entity index overflow");
                let gen_val = 1u32;
                self.entity_meta.push(EntityMeta {
                    generation: gen_val,
                    alive: false,
                    ..Default::default()
                });
                (idx, gen_val)
            };

            let canonical = EntityId::new_canonical(index, generation, 0);
            let (chunk_idx, row_idx) = self.archetypes[arch_idx].push_empty_row_with_registry(
                canonical,
                &self.component_registry,
                self.tick,
            );
            *self.entity_meta.get_mut(index as usize).unwrap() = EntityMeta {
                generation,
                archetype_id: table_id.0,
                chunk_idx,
                row_idx,
                flags: 0,
                alive: true,
                flags_u16: 0,
                domain_partition: 0,
            };
            out.push(canonical);
        }

        self.entity_count += count;
        out
    }

    /// High-speed batch spawn of dynamic kinematic entities (`LocalTransform` + `GlobalTransform` + `Velocity`)
    /// directly into their final SoA chunks!
    pub fn spawn_batch_kinematic(&mut self, specs: &[(LocalTransform, Velocity)]) -> Vec<EntityId> {
        let sig = [
            COMP_ID_LOCAL_TRANSFORM,
            COMP_ID_GLOBAL_TRANSFORM,
            COMP_ID_VELOCITY,
        ];
        let table_id = self.get_or_create_table_by_signature(&sig);
        let arch_idx = table_id.0 as usize;
        let tick = self.tick;

        self.entity_meta.reserve(specs.len());
        let mut out = Vec::with_capacity(specs.len());

        for &(lt, vel) in specs {
            let (index, generation) = if let Some(idx) = self.pop_free_index() {
                let gen_val = self.entity_meta.get(idx as usize).unwrap().generation;
                (idx, gen_val)
            } else {
                let idx = self.next_index;
                self.next_index = self.next_index.checked_add(1).expect("entity index overflow");
                let gen_val = 1u32;
                self.entity_meta.push(EntityMeta {
                    generation: gen_val,
                    alive: false,
                    ..Default::default()
                });
                (idx, gen_val)
            };

            let canonical = EntityId::new_canonical(index, generation, 0);
            let (chunk_idx, row_idx) = self.archetypes[arch_idx].push_empty_row_with_registry(
                canonical,
                &self.component_registry,
                tick,
            );
            let arch = &mut self.archetypes[arch_idx];
            arch.set_component_by_id(COMP_ID_LOCAL_TRANSFORM, chunk_idx, row_idx, lt, tick);
            arch.set_component_by_id(
                COMP_ID_GLOBAL_TRANSFORM,
                chunk_idx,
                row_idx,
                GlobalTransform::from_matrix(lt.to_matrix()),
                tick,
            );
            arch.set_component_by_id(COMP_ID_VELOCITY, chunk_idx, row_idx, vel, tick);

            *self.entity_meta.get_mut(index as usize).unwrap() = EntityMeta {
                generation,
                archetype_id: table_id.0,
                chunk_idx,
                row_idx,
                flags: 0,
                alive: true,
                flags_u16: 0,
                domain_partition: 0,
            };
            out.push(canonical);
        }

        self.entity_count += specs.len();
        out
    }

    /// High-speed batch spawn of static environment colliders (`LocalTransform` + `GlobalTransform` + `PhysicsBody`)
    /// directly into their final SoA chunks (`450,000` static colliders in milliseconds!).
    pub fn spawn_batch_static_colliders(
        &mut self,
        specs: &[(LocalTransform, PhysicsBody)],
    ) -> Vec<EntityId> {
        let sig = [
            COMP_ID_LOCAL_TRANSFORM,
            COMP_ID_GLOBAL_TRANSFORM,
            COMP_ID_PHYSICS_BODY,
        ];
        let table_id = self.get_or_create_table_by_signature(&sig);
        let arch_idx = table_id.0 as usize;
        let tick = self.tick;

        self.entity_meta.reserve(specs.len());
        let mut out = Vec::with_capacity(specs.len());

        for &(lt, pb) in specs {
            let (index, generation) = if let Some(idx) = self.pop_free_index() {
                let gen_val = self.entity_meta.get(idx as usize).unwrap().generation;
                (idx, gen_val)
            } else {
                let idx = self.next_index;
                self.next_index = self.next_index.checked_add(1).expect("entity index overflow");
                let gen_val = 1u32;
                self.entity_meta.push(EntityMeta {
                    generation: gen_val,
                    alive: false,
                    ..Default::default()
                });
                (idx, gen_val)
            };

            let canonical = EntityId::new_canonical(index, generation, 0);
            let (chunk_idx, row_idx) = self.archetypes[arch_idx].push_empty_row_with_registry(
                canonical,
                &self.component_registry,
                tick,
            );
            let arch = &mut self.archetypes[arch_idx];
            arch.set_component_by_id(COMP_ID_LOCAL_TRANSFORM, chunk_idx, row_idx, lt, tick);
            arch.set_component_by_id(
                COMP_ID_GLOBAL_TRANSFORM,
                chunk_idx,
                row_idx,
                GlobalTransform::from_matrix(lt.to_matrix()),
                tick,
            );
            arch.set_component_by_id(COMP_ID_PHYSICS_BODY, chunk_idx, row_idx, pb, tick);

            *self.entity_meta.get_mut(index as usize).unwrap() = EntityMeta {
                generation,
                archetype_id: table_id.0,
                chunk_idx,
                row_idx,
                flags: 0,
                alive: true,
                flags_u16: 0,
                domain_partition: 0,
            };
            out.push(canonical);
        }

        self.entity_count += specs.len();
        out
    }

    /// Spawn an entity at an exact [`EntityId`] (used by deterministic manifest loading).
    ///
    /// Upgrades legacy `generation == 0` handles to `generation = 1` (`NonZero`) automatically.
    pub fn spawn_with_id(&mut self, id: EntityId) -> WorldResult<EntityId> {
        if id.is_invalid() || id.index() == u32::MAX {
            return Err(WorldError::InvalidOperation(
                "cannot spawn EntityId::INVALID".into(),
            ));
        }
        let idx = id.index() as usize;
        let gen = id.generation().max(1);
        let domain_partition = id.partition();
        let canonical = EntityId::new_canonical(id.index(), gen, domain_partition);

        if idx >= self.entity_meta.len() {
            let old_len = self.entity_meta.len();
            self.entity_meta.reserve(idx - old_len + 1);
            for skipped in old_len..idx {
                self.entity_meta.push(EntityMeta {
                    generation: 1,
                    alive: false,
                    ..Default::default()
                });
                Arc::make_mut(&mut self.free_indices).push(skipped as u32);
            }
            self.entity_meta.push(EntityMeta::default());
            self.next_index = self.entity_meta.len() as u32;
        } else {
            if self.entity_meta.get(idx).unwrap().alive {
                return Err(WorldError::InvalidOperation(format!(
                    "entity slot {} is already occupied",
                    idx
                )));
            }
            let free = Arc::make_mut(&mut self.free_indices);
            if let Some(pos) = free.iter().position(|&f| f == id.index()) {
                free.remove(pos);
            }
        }

        let (chunk_idx, row_idx) = self.archetypes[0].push_empty_row_with_registry(
            canonical,
            &self.component_registry,
            self.tick,
        );
        *self.entity_meta.get_mut(idx).unwrap() = EntityMeta {
            generation: gen,
            archetype_id: 0,
            chunk_idx,
            row_idx,
            flags: 0,
            alive: true,
            flags_u16: 0,
            domain_partition,
        };
        self.entity_count += 1;
        Ok(canonical)
    }

    /// Despawn `entity`, automatically unpossessing any bound `PlayerController` / `Pawn`
    /// (`TDD-004` §7 Risk #6), recycling its index slot, and bumping its 24-bit generation counter.
    pub fn despawn(&mut self, entity: EntityId) -> bool {
        if self.live_meta(entity).is_none() {
            return false;
        }

        // Risk #6 invariant: never leave a `PlayerController` or `Pawn` holding a dangling handle!
        if let Some(pawn) = self.get_pawn(entity).copied() {
            if !pawn.controller.is_invalid() && self.is_alive(pawn.controller) {
                let _ = self.unpossess(pawn.controller);
            }
        }
        if let Some(pc) = self.get_player_controller(entity).copied() {
            if !pc.possessed_pawn.is_invalid() && self.is_alive(pc.possessed_pawn) {
                if let Some(p) = self.get_pawn_mut(pc.possessed_pawn) {
                    p.controller = EntityId::INVALID;
                    p.possession_seq = p.possession_seq.wrapping_add(1);
                }
                if let Some(inp) = self.get_pawn_input_mut(pc.possessed_pawn) {
                    *inp = PawnInputState::default();
                }
            }
        }

        let Some(meta) = self.live_meta(entity) else {
            return false;
        };

        let moved = self.archetypes[meta.archetype_id as usize].swap_remove_at_tick(
            meta.chunk_idx,
            meta.row_idx,
            self.tick,
        );
        if let Some(moved_id) = moved {
            if let Some(m_slot) = self.entity_meta.get_mut(moved_id.index() as usize) {
                m_slot.row_idx = meta.row_idx;
            }
        }

        self.sparse.remove_entity(entity);
        self.blueprint_runtimes.remove(entity);
        self.hierarchy.remove_entity(entity);
        self.runtime_sync_id = alloc_runtime_sync_id();

        let slot = self.entity_meta.get_mut(entity.index() as usize).unwrap();
        slot.alive = false;
        slot.flags = 0;
        slot.flags_u16 = 0;
        slot.bump_generation();
        Arc::make_mut(&mut self.free_indices).push(entity.index());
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

    /// Set one or more 4-bit entity flags in [`EntityMeta`], returning the immutable `EntityId`.
    pub fn set_flag(&mut self, entity: EntityId, flag: u8) -> WorldResult<EntityId> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let new_flags = meta.flags | (flag & 0x0F);
        let slot = self.entity_meta.get_mut(entity.index() as usize).unwrap();
        slot.flags = new_flags;
        slot.flags_u16 = (slot.flags_u16 & !0x000F) | u16::from(new_flags);
        Ok(self.canonical_id_for_meta(meta))
    }

    /// Clear one or more 4-bit entity flags in [`EntityMeta`], returning the immutable `EntityId`.
    pub fn clear_flag(&mut self, entity: EntityId, flag: u8) -> WorldResult<EntityId> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let new_flags = meta.flags & !(flag & 0x0F);
        let slot = self.entity_meta.get_mut(entity.index() as usize).unwrap();
        slot.flags = new_flags;
        slot.flags_u16 = (slot.flags_u16 & !0x000F) | u16::from(new_flags);
        Ok(self.canonical_id_for_meta(meta))
    }

    /// Read the low 4-bit flags mirror (`FLAG_REPLICATED`, `FLAG_PERSISTENT`, `FLAG_HUMAN_LOCKED`, `FLAG_UNREVIEWED`) from [`EntityMeta`].
    #[inline]
    pub fn flags(&self, entity: EntityId) -> u8 {
        self.live_meta(entity).map(|m| m.flags).unwrap_or(0)
    }

    /// Set v2.0 `u16` entity flags (`FLAG16_TRANSFORM_LOCKED`, `FLAG16_INSTANCE_LOCKED`, `FLAG16_DORMANT`, etc.).
    pub fn set_flags_u16(&mut self, entity: EntityId, mask: u16) -> WorldResult<()> {
        let _ = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let slot = self.entity_meta.get_mut(entity.index() as usize).unwrap();
        slot.flags_u16 |= mask;
        slot.flags = (slot.flags_u16 as u8) & 0x0F;
        Ok(())
    }

    pub fn clear_flags_u16(&mut self, entity: EntityId, mask: u16) -> WorldResult<()> {
        let _ = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let slot = self.entity_meta.get_mut(entity.index() as usize).unwrap();
        slot.flags_u16 &= !mask;
        slot.flags = (slot.flags_u16 as u8) & 0x0F;
        Ok(())
    }

    #[inline]
    pub fn flags_u16(&self, entity: EntityId) -> u16 {
        self.live_meta(entity).map(|m| m.flags_u16).unwrap_or(0)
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

    /// Return all live immutable [`EntityId`]s in deterministic sorted order.
    pub fn entities(&self) -> Vec<EntityId> {
        let mut out = Vec::with_capacity(self.entity_count);
        for arch in &self.archetypes {
            for chunk in arch.chunks() {
                for &canonical in chunk.entities.iter() {
                    debug_assert!(self.entity_meta.get(canonical.index() as usize).unwrap().alive);
                    out.push(canonical);
                }
            }
        }
        out.sort();
        out
    }

    // -------------------------------------------------------------------------
    // Dynamic `65,535`-Component Registration, Access & Binary Migration API
    // -------------------------------------------------------------------------

    /// Registers a static Rust `#[repr(C)] Pod` component type (`12..=65,534`, idempotent).
    pub fn register_pod_component<T: Pod + Default + Send + Sync + 'static>(
        &mut self,
        name: &str,
    ) -> ComponentId {
        if let Some(id) = self.component_registry.id_by_type::<T>() {
            return id;
        }
        Arc::make_mut(&mut self.component_registry).register_pod::<T>(name)
    }

    /// Registers a `#[sag_component]` `Pod` type, automatically extracting `f32` field byte offsets
    /// for IEEE-754 `-0.0` / `NaN` canonical `state_hash()` digests!
    pub fn register_sag_component<
        T: Pod + Default + sag_sdk::SagComponentMeta + Send + Sync + 'static,
    >(
        &mut self,
    ) -> ComponentId {
        Arc::make_mut(&mut self.component_registry).register_sag_component::<T>()
    }

    /// Updates canonical `f32` word byte offsets for dynamic `Pod` component `id` (`>= 12`).
    pub fn set_component_f32_byte_offsets(&mut self, id: ComponentId, offsets: &[u16]) {
        Arc::make_mut(&mut self.component_registry).set_f32_byte_offsets(id, offsets);
    }

    /// Registers a dynamic `Pod` component from a WASM plugin's `PluginManifestDto`.
    pub fn register_raw_pod_component(
        &mut self,
        name: &str,
        elem_size: usize,
        elem_align: usize,
        default_bytes: Option<&[u8]>,
    ) -> ComponentId {
        Arc::make_mut(&mut self.component_registry).register_raw_pod(
            name,
            elem_size,
            elem_align,
            default_bytes,
        )
    }

    /// Attaches or updates any registered `Pod` component `cid` (`0..=65,534`) on `entity`.
    pub fn set_pod_component<T: Pod + Copy + 'static>(
        &mut self,
        entity: EntityId,
        cid: ComponentId,
        value: T,
    ) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        if !self.archetypes[meta.archetype_id as usize].has_component(cid) {
            let dst_table = self.resolve_add_component(EcsTableId(meta.archetype_id), cid);
            self.migrate_entity_to_table(entity, dst_table)?;
        }
        let meta = *self.entity_meta.get(entity.index() as usize).unwrap();
        let ok = self.archetypes[meta.archetype_id as usize].set_component_by_id(
            cid,
            meta.chunk_idx,
            meta.row_idx,
            value,
            self.tick,
        );
        if !ok {
            return Err(WorldError::InvalidOperation(format!(
                "ComponentId({}) missing column in table {}",
                cid.0, meta.archetype_id
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn get_pod_component<T: Pod + Copy + 'static>(
        &self,
        entity: EntityId,
        cid: ComponentId,
    ) -> Option<&T> {
        let meta = self.live_meta(entity)?;
        self.archetypes[meta.archetype_id as usize].get_component_by_id::<T>(
            cid,
            meta.chunk_idx,
            meta.row_idx,
        )
    }

    #[inline]
    pub fn get_pod_component_mut<T: Pod + Copy + 'static>(
        &mut self,
        entity: EntityId,
        cid: ComponentId,
    ) -> Option<&mut T> {
        let meta = self.live_meta(entity)?;
        let tick = self.tick;
        self.archetypes[meta.archetype_id as usize].get_component_mut_by_id::<T>(
            cid,
            meta.chunk_idx,
            meta.row_idx,
            tick,
        )
    }

    /// Writes raw `Pod` bytes for dynamically registered plugin components without static Rust types!
    pub fn set_raw_pod_component(
        &mut self,
        entity: EntityId,
        cid: ComponentId,
        bytes: &[u8],
    ) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        if !self.archetypes[meta.archetype_id as usize].has_component(cid) {
            let dst_table = self.resolve_add_component(EcsTableId(meta.archetype_id), cid);
            self.migrate_entity_to_table(entity, dst_table)?;
        }
        let meta = *self.entity_meta.get(entity.index() as usize).unwrap();
        let arch = &mut self.archetypes[meta.archetype_id as usize];
        let col = *arch.column_layout_by_id(cid).ok_or_else(|| {
            WorldError::InvalidOperation(format!("ComponentId({}) has no Pod column", cid.0))
        })?;
        if bytes.len() != col.elem_size {
            return Err(WorldError::InvalidOperation(format!(
                "ComponentId({}) expected {} bytes, got {}",
                cid.0,
                col.elem_size,
                bytes.len()
            )));
        }
        arch.chunks_mut()[meta.chunk_idx as usize].write_raw(&col, meta.row_idx, bytes, self.tick);
        Ok(())
    }

    #[inline]
    pub fn get_raw_pod_component(&self, entity: EntityId, cid: ComponentId) -> Option<&[u8]> {
        let meta = self.live_meta(entity)?;
        let arch = &self.archetypes[meta.archetype_id as usize];
        let col = arch.column_layout_by_id(cid)?;
        Some(arch.chunks()[meta.chunk_idx as usize].read_raw(col, meta.row_idx))
    }

    pub fn remove_component_by_id(&mut self, entity: EntityId, cid: ComponentId) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        if self.archetypes[meta.archetype_id as usize].has_component(cid) {
            let dst_table = self.resolve_remove_component(EcsTableId(meta.archetype_id), cid);
            self.migrate_entity_to_table(entity, dst_table)?;
        }
        Ok(())
    }

    /// Executes binary `ColumnPatchPlan` live migration across all SoA chunks containing `cid`,
    /// safely repacking rows & updating `EntityMeta` even if `dst_elem_size` changes chunk capacity!
    pub fn migrate_component_column(
        &mut self,
        cid: ComponentId,
        new_align: usize,
        default_bytes: &[u8],
        plan: &ColumnPatchPlan,
    ) -> usize {
        let Some(name) = self.component_registry.get(cid).map(|i| i.name.clone()) else {
            return 0;
        };
        Arc::make_mut(&mut self.component_registry).register_raw_pod(
            &name,
            plan.dst_elem_size,
            new_align,
            Some(default_bytes),
        );

        let mut total_migrated = 0usize;
        let tick = self.tick;
        let mut patch_buf = vec![0u8; plan.dst_elem_size.max(1)];

        for table_idx in 0..self.archetypes.len() {
            if !self.archetypes[table_idx].has_component(cid) {
                continue;
            }
            let old_store = &self.archetypes[table_idx];
            let Some(&old_target_col) = old_store.column_layout_by_id(cid) else {
                continue;
            };
            let mut fresh_store = ArchetypeStore::from_signature(
                old_store.table_id,
                old_store.signature.clone(),
                &self.component_registry,
            );
            let new_target_col = *fresh_store
                .column_layout_by_id(cid)
                .expect("migrated table must still contain target column");

            for old_chunk in old_store.chunks() {
                for old_row in 0..old_chunk.len {
                    let eid = old_chunk.entities[old_row as usize];
                    let (dst_c, dst_r) = fresh_store.push_empty_row_with_registry(
                        eid,
                        &self.component_registry,
                        tick,
                    );

                    // Copy all OTHER columns verbatim
                    for oc in &old_store.columns {
                        if oc.component_id == cid {
                            continue;
                        }
                        if let Some(&nc) = fresh_store.column_layout_by_id(oc.component_id) {
                            let raw = old_chunk.read_raw(oc, old_row);
                            fresh_store.chunks_mut()[dst_c as usize]
                                .write_raw(&nc, dst_r, raw, tick);
                        }
                    }

                    // Apply binary ColumnPatchPlan to `cid`!
                    let src_raw = old_chunk.read_raw(&old_target_col, old_row);
                    if plan.dst_elem_size > 0 {
                        plan.apply_to_column(src_raw, &mut patch_buf[..plan.dst_elem_size], 1);
                        fresh_store.chunks_mut()[dst_c as usize].write_raw(
                            &new_target_col,
                            dst_r,
                            &patch_buf[..plan.dst_elem_size],
                            tick,
                        );
                    }

                    if let Some(ref sem_vec) = old_chunk.semantic {
                        if let Some(sem) = sem_vec.get(old_row as usize) {
                            if let Some(dst_sem) = fresh_store.get_semantic_mut(dst_c, dst_r) {
                                *dst_sem = sem.clone();
                            }
                        }
                    }

                    if let Some(meta) = self.entity_meta.get_mut(eid.index() as usize) {
                        meta.chunk_idx = dst_c;
                        meta.row_idx = dst_r;
                    }
                    total_migrated += 1;
                }
            }

            self.archetypes[table_idx] = fresh_store;
        }

        total_migrated
    }

    // -------------------------------------------------------------------------
    // Typed Core Component Getters, Mutable Getters, Setters & Removers
    // -------------------------------------------------------------------------

    pub fn set_local_transform(
        &mut self,
        entity: EntityId,
        value: LocalTransform,
    ) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_LOCAL_TRANSFORM, value)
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
        self.remove_component_by_id(entity, COMP_ID_LOCAL_TRANSFORM)
    }

    pub fn set_global_transform(
        &mut self,
        entity: EntityId,
        value: GlobalTransform,
    ) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_GLOBAL_TRANSFORM, value)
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
        self.remove_component_by_id(entity, COMP_ID_GLOBAL_TRANSFORM)
    }

    pub fn set_prev_global_transform(
        &mut self,
        entity: EntityId,
        value: PrevGlobalTransform,
    ) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_PREV_GLOBAL_TRANSFORM, value)
    }

    #[inline]
    pub fn get_prev_global_transform(&self, entity: EntityId) -> Option<&PrevGlobalTransform> {
        self.get_copy_component(entity, COMP_BIT_PREV_GLOBAL_TRANSFORM)
    }

    pub fn set_world_pos(&mut self, entity: EntityId, value: WorldPos) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_WORLD_POS, value.normalize())
    }

    #[inline]
    pub fn get_world_pos(&self, entity: EntityId) -> Option<&WorldPos> {
        self.get_copy_component(entity, COMP_BIT_WORLD_POS)
    }

    #[inline]
    pub fn get_world_pos_mut(&mut self, entity: EntityId) -> Option<&mut WorldPos> {
        self.get_copy_component_mut(entity, COMP_BIT_WORLD_POS)
    }

    pub fn remove_world_pos(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_by_id(entity, COMP_ID_WORLD_POS)
    }

    pub fn set_pawn_input(&mut self, entity: EntityId, value: PawnInputState) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_PAWN_INPUT, value)
    }

    #[inline]
    pub fn get_pawn_input(&self, entity: EntityId) -> Option<&PawnInputState> {
        self.get_copy_component(entity, COMP_BIT_PAWN_INPUT)
    }

    #[inline]
    pub fn get_pawn_input_mut(&mut self, entity: EntityId) -> Option<&mut PawnInputState> {
        self.get_copy_component_mut(entity, COMP_BIT_PAWN_INPUT)
    }

    pub fn set_archetype_instance(
        &mut self,
        entity: EntityId,
        value: ArchetypeInstance,
    ) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_ARCHETYPE_INSTANCE, value)
    }

    #[inline]
    pub fn get_archetype_instance(&self, entity: EntityId) -> Option<&ArchetypeInstance> {
        self.get_copy_component(entity, COMP_BIT_ARCHETYPE_INSTANCE)
    }

    #[inline]
    pub fn get_archetype_instance_mut(
        &mut self,
        entity: EntityId,
    ) -> Option<&mut ArchetypeInstance> {
        self.get_copy_component_mut(entity, COMP_BIT_ARCHETYPE_INSTANCE)
    }

    pub fn set_player_start(&mut self, entity: EntityId, value: PlayerStart) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_PLAYER_START, value)
    }

    #[inline]
    pub fn get_player_start(&self, entity: EntityId) -> Option<&PlayerStart> {
        self.get_copy_component(entity, COMP_BIT_PLAYER_START)
    }

    pub fn set_player_controller(
        &mut self,
        entity: EntityId,
        value: PlayerController,
    ) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_PLAYER_CONTROLLER, value)
    }

    #[inline]
    pub fn get_player_controller(&self, entity: EntityId) -> Option<&PlayerController> {
        self.get_copy_component(entity, COMP_BIT_PLAYER_CONTROLLER)
    }

    #[inline]
    pub fn get_player_controller_mut(
        &mut self,
        entity: EntityId,
    ) -> Option<&mut PlayerController> {
        self.get_copy_component_mut(entity, COMP_BIT_PLAYER_CONTROLLER)
    }

    pub fn set_pawn(&mut self, entity: EntityId, value: Pawn) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_PAWN, value)
    }

    #[inline]
    pub fn get_pawn(&self, entity: EntityId) -> Option<&Pawn> {
        self.get_copy_component(entity, COMP_BIT_PAWN)
    }

    #[inline]
    pub fn get_pawn_mut(&mut self, entity: EntityId) -> Option<&mut Pawn> {
        self.get_copy_component_mut(entity, COMP_BIT_PAWN)
    }

    #[inline]
    pub fn game_mode_rules(&self) -> Option<&GameModeRules> {
        self.game_mode_rules.as_deref()
    }

    #[inline]
    pub fn set_game_mode_rules(&mut self, rules: Option<GameModeRules>) {
        self.game_mode_rules = rules.map(Arc::new);
    }

    /// Returns all alive entities carrying `cid` in deterministic sorted `EntityId` order.
    pub fn entities_with_component(&self, cid: ComponentId) -> Vec<EntityId> {
        let mut out = Vec::new();
        for arch in &self.archetypes {
            if !arch.has_component(cid) {
                continue;
            }
            for chunk in arch.chunks() {
                out.extend_from_slice(&chunk.entities[..chunk.len as usize]);
            }
        }
        out.sort_unstable();
        out
    }

    /// Returns all alive entities instantiated from `arch_id` in sorted `EntityId` order.
    pub fn entities_of_object_archetype(&self, arch_id: ObjectArchetypeId) -> Vec<EntityId> {
        let mut out = Vec::new();
        for arch in &self.archetypes {
            let Some(col) = arch.column_layout(COMP_BIT_ARCHETYPE_INSTANCE) else {
                continue;
            };
            for chunk in arch.chunks() {
                let len = chunk.len as usize;
                let slice = chunk.column_slice::<ArchetypeInstance>(col);
                for row in 0..len {
                    if slice[row].archetype_id == arch_id {
                        out.push(chunk.entities[row]);
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Deterministically binds `controller` to `pawn`, bumping `possession_seq += 1` and zeroing
    /// `PawnInputState` (`TDD-004` §2, §4).
    pub fn possess(&mut self, controller: EntityId, pawn: EntityId) -> WorldResult<u32> {
        if !self.is_alive(controller) {
            return Err(WorldError::EntityNotFound(controller));
        }
        if !self.is_alive(pawn) {
            return Err(WorldError::EntityNotFound(pawn));
        }

        if let Some(cur_pc) = self.get_player_controller(controller).copied() {
            if !cur_pc.possessed_pawn.is_invalid() && cur_pc.possessed_pawn != pawn {
                let _ = self.unpossess(controller);
            }
        }
        if let Some(cur_pawn) = self.get_pawn(pawn).copied() {
            if !cur_pawn.controller.is_invalid()
                && cur_pawn.controller != controller
                && self.is_alive(cur_pawn.controller)
            {
                let _ = self.unpossess(cur_pawn.controller);
            }
        } else {
            self.set_pawn(pawn, Pawn::default())?;
        }

        if self.get_pawn_input(pawn).is_none() {
            self.set_pawn_input(pawn, PawnInputState::default())?;
        }

        let new_seq = {
            let pc = self
                .get_player_controller_mut(controller)
                .ok_or_else(|| {
                    WorldError::InvalidOperation("entity lacks PlayerController".into())
                })?;
            let seq = pc.possession_seq.wrapping_add(1).max(1);
            pc.possession_seq = seq;
            pc.possessed_pawn = pawn;
            pc.is_spectator = 0;
            seq
        };

        if let Some(p) = self.get_pawn_mut(pawn) {
            p.controller = controller;
            p.possession_seq = new_seq;
        }
        if let Some(inp) = self.get_pawn_input_mut(pawn) {
            *inp = PawnInputState {
                possession_seq: new_seq,
                ..PawnInputState::default()
            };
        }

        Ok(new_seq)
    }

    /// Unpossesses `controller`'s active `Pawn`, incrementing `possession_seq += 1` and zeroing
    /// `PawnInputState` (`TDD-004` §2, §7 Risk #6).
    pub fn unpossess(&mut self, controller: EntityId) -> WorldResult<Option<EntityId>> {
        if !self.is_alive(controller) {
            return Err(WorldError::EntityNotFound(controller));
        }
        let (prev_pawn, next_seq) = {
            let Some(pc) = self.get_player_controller_mut(controller) else {
                return Ok(None);
            };
            let old = pc.possessed_pawn;
            pc.possessed_pawn = EntityId::INVALID;
            pc.possession_seq = pc.possession_seq.wrapping_add(1).max(1);
            (old, pc.possession_seq)
        };

        if !prev_pawn.is_invalid() && self.is_alive(prev_pawn) {
            if let Some(p) = self.get_pawn_mut(prev_pawn) {
                if p.controller == controller {
                    p.controller = EntityId::INVALID;
                    p.possession_seq = next_seq;
                }
            }
            if let Some(inp) = self.get_pawn_input_mut(prev_pawn) {
                *inp = PawnInputState::default();
            }
            return Ok(Some(prev_pawn));
        }

        Ok(None)
    }

    /// Stage 2 (`FixedSimPre`): Routes validated per-player 24-byte `sag_sdk::InputFrame`s from
    /// each `PlayerController` into its possessed `Pawn`'s `PawnInputState` (`TDD-004` §2, §4).
    pub fn route_controller_inputs(&mut self, inputs: &[(u8, sag_sdk::InputFrame)]) {
        let controllers = self.entities_with_component(COMP_ID_PLAYER_CONTROLLER);
        for ctrl_id in controllers {
            let Some(pc) = self.get_player_controller(ctrl_id).copied() else {
                continue;
            };
            if pc.possessed_pawn.is_invalid() || !self.is_alive(pc.possessed_pawn) {
                continue;
            }
            let Some((_, frame)) = inputs.iter().find(|&&(p, _)| p == pc.player_index) else {
                continue;
            };
            if frame.possession_seq != 0 && frame.possession_seq != pc.possession_seq {
                continue;
            }
            let prev_bits = self
                .get_pawn_input(pc.possessed_pawn)
                .map(|s| s.action_bits)
                .unwrap_or(0);
            let mut next_state = frame.to_pawn_input_state(prev_bits);
            next_state.possession_seq = pc.possession_seq;

            if let Some(pc_mut) = self.get_player_controller_mut(ctrl_id) {
                pc_mut.view_yaw_rad = next_state.aim_yaw_rad;
                pc_mut.view_pitch_rad = next_state.aim_pitch_rad;
            }
            if let Some(inp_mut) = self.get_pawn_input_mut(pc.possessed_pawn) {
                *inp_mut = next_state;
            }
        }
    }

    /// Stage 5 (`FixedSimPhysics`): Executes swept `KinematicCharacterController` locomotion for
    /// all possessed `Pawn`s against `SharedStaticPhysics` + dynamic colliders (`TDD-004` §1, §2).
    pub fn step_kcc_pawns(&mut self, dt: f32, gravity_down: f32) {
        let dt_clamped = dt.max(1.0e-4);
        let pawns = self.entities_with_component(COMP_ID_PAWN);
        for pawn_id in pawns {
            let Some(pawn) = self.get_pawn(pawn_id).copied() else {
                continue;
            };
            if !pawn.is_possessed() || pawn.is_spectator != 0 {
                continue;
            }
            let cur_lt = self
                .get_local_transform(pawn_id)
                .copied()
                .unwrap_or_default();
            let cur_vel = self.get_velocity(pawn_id).copied().unwrap_or_default();
            let input = self.get_pawn_input(pawn_id).copied().unwrap_or_default();
            let dash_active = self
                .get_dash_state(pawn_id)
                .is_some_and(|d| d.active_timer > 0.0);

            let wish = if input.move_axis[0].abs() > 1e-4 || input.move_axis[2].abs() > 1e-4 {
                input.wish_dir_3d()
            } else {
                glam::Vec3::ZERO
            };
            let mut next_lin = cur_vel.linear;
            if !dash_active {
                next_lin.x = wish.x * pawn.move_speed;
                next_lin.z = wish.z * pawn.move_speed;
            }
            if pawn.grounded != 0 && input.just_pressed(sag_sdk::ACTION_JUMP) {
                next_lin.y = pawn.jump_speed;
            } else {
                next_lin.y -= gravity_down.max(0.0) * dt_clamped;
            }

            let desired_disp = next_lin * dt_clamped;
            let move_res = self.physics.move_capsule_swept(
                cur_lt.position,
                pawn.capsule_radius,
                pawn.capsule_half_height,
                pawn.step_offset,
                desired_disp,
                dt_clamped,
                Some(pawn_id),
            );

            let new_pos = cur_lt.position + move_res.corrected_movement;
            if move_res.grounded && next_lin.y < 0.0 {
                next_lin.y = 0.0;
            }

            if let Some(lt_mut) = self.get_local_transform_mut(pawn_id) {
                lt_mut.position = new_pos;
                if wish.length_squared() > 1e-4 {
                    let yaw = sag_kernel::math::atan2_f32(-wish.x, -wish.z);
                    lt_mut.rotation = glam::Quat::from_rotation_y(yaw);
                }
            }
            let lt_now = self.get_local_transform(pawn_id).copied().unwrap_or_default();
            if let Some(gt_mut) = self.get_global_transform_mut(pawn_id) {
                gt_mut.matrix = lt_now.to_matrix();
            }
            if let Some(vel_mut) = self.get_velocity_mut(pawn_id) {
                vel_mut.linear = next_lin;
            }
            if let Some(p_mut) = self.get_pawn_mut(pawn_id) {
                p_mut.grounded = u8::from(move_res.grounded);
            }
            if let Some(pc_mut) = self.get_player_controlled_mut(pawn_id) {
                pc_mut.grounded = move_res.grounded;
            }
        }
    }

    pub fn set_velocity(&mut self, entity: EntityId, value: Velocity) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_VELOCITY, value)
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
        self.remove_component_by_id(entity, COMP_ID_VELOCITY)
    }

    pub fn set_health(&mut self, entity: EntityId, value: Health) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_HEALTH, value)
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
        self.remove_component_by_id(entity, COMP_ID_HEALTH)
    }

    pub fn set_dash_state(&mut self, entity: EntityId, value: DashState) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_DASH_STATE, value)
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
        self.remove_component_by_id(entity, COMP_ID_DASH_STATE)
    }

    pub fn set_player_controlled(
        &mut self,
        entity: EntityId,
        value: PlayerControlled,
    ) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_PLAYER_CONTROLLED, value)
    }

    #[inline]
    pub fn get_player_controlled(&self, entity: EntityId) -> Option<&PlayerControlled> {
        self.get_copy_component(entity, COMP_BIT_PLAYER_CONTROLLED)
    }

    #[inline]
    pub fn get_player_controlled_mut(
        &mut self,
        entity: EntityId,
    ) -> Option<&mut PlayerControlled> {
        self.get_copy_component_mut(entity, COMP_BIT_PLAYER_CONTROLLED)
    }

    pub fn remove_player_controlled(&mut self, entity: EntityId) -> WorldResult<()> {
        self.remove_component_by_id(entity, COMP_ID_PLAYER_CONTROLLED)
    }

    pub fn set_physics_body(&mut self, entity: EntityId, value: PhysicsBody) -> WorldResult<()> {
        self.set_copy_by_id(entity, COMP_ID_PHYSICS_BODY, value)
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
        self.remove_component_by_id(entity, COMP_ID_PHYSICS_BODY)
    }

    pub fn set_semantic_meta(&mut self, entity: EntityId, value: SemanticMeta) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        if !self.archetypes[meta.archetype_id as usize].has_component(COMP_ID_SEMANTIC_META) {
            let dst_table =
                self.resolve_add_component(EcsTableId(meta.archetype_id), COMP_ID_SEMANTIC_META);
            self.migrate_entity_to_table(entity, dst_table)?;
        }
        let meta = *self.entity_meta.get(entity.index() as usize).unwrap();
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
        self.remove_component_by_id(entity, COMP_ID_SEMANTIC_META)
    }

    // -------------------------------------------------------------------------
    // High-Throughput Contiguous & Parallel Work-Stealing SoA Sweeps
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

    /// Parallel work-stealing kinematic integration across `pool` (`TDD-004` Exit Gate #3).
    ///
    /// Automatically skips `BodyKind::Dynamic` rigid bodies (which are integrated by `rapier3d`
    /// in `step_physics`) and updates root `GlobalTransform`s in a single flat work-stealing pass!
    pub fn integrate_velocities_parallel(&mut self, dt: f32, pool: &JobPool) {
        #[derive(Copy, Clone)]
        struct IntegrateJob {
            chunk_addr: usize,
            col_lt: ColumnLayout,
            col_vel: ColumnLayout,
            col_gt: Option<ColumnLayout>,
            col_wp: Option<ColumnLayout>,
            col_pb: Option<ColumnLayout>,
            may_have_children: bool,
        }

        let required = COMP_LOCAL_TRANSFORM | COMP_VELOCITY;
        let tick = self.tick;
        let hierarchy = &self.hierarchy;
        let hier_empty = hierarchy.is_empty();
        let hier_rev = hierarchy.revision();

        let mut arch_has_children: SmallVec<[bool; 16]> =
            SmallVec::from_elem(false, self.archetypes.len());
        if !hier_empty {
            for level in hierarchy.levels().iter().skip(1) {
                for entry in level {
                    if let Some(m) = self.entity_meta.get(entry.entity.index() as usize) {
                        if m.alive {
                            arch_has_children[m.archetype_id as usize] = true;
                        }
                    }
                }
            }
        }

        let mut jobs = Vec::with_capacity(1024);
        for (arch_idx, arch) in self.archetypes.iter_mut().enumerate() {
            if (arch.component_mask & required) != required {
                continue;
            }
            let Some(&col_lt) = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM) else {
                continue;
            };
            let Some(&col_vel) = arch.column_layout(COMP_BIT_VELOCITY) else {
                continue;
            };
            let col_gt = arch.column_layout(COMP_BIT_GLOBAL_TRANSFORM).copied();
            let col_wp = arch.column_layout(COMP_BIT_WORLD_POS).copied();
            let col_pb = arch.column_layout(COMP_BIT_PHYSICS_BODY).copied();
            let may_have_children = arch_has_children[arch_idx];

            for chunk in arch.chunks_mut() {
                if !chunk.is_empty() {
                    jobs.push(IntegrateJob {
                        chunk_addr: chunk as *mut ArchetypeChunk as usize,
                        col_lt,
                        col_vel,
                        col_gt,
                        col_wp,
                        col_pb,
                        may_have_children,
                    });
                }
            }
        }

        if jobs.is_empty() {
            return;
        }

        let num_tasks = (pool.thread_count() * 2).min(jobs.len()).max(1);
        let base = jobs.len() / num_tasks;
        let rem = jobs.len() % num_tasks;
        let jobs_ref = &jobs;

        pool.execute_tasks(num_tasks, |_worker, task_idx| {
            let start = task_idx * base + task_idx.min(rem);
            let count = base + usize::from(task_idx < rem);

            for job in &jobs_ref[start..start + count] {
                // SAFETY: Each `IntegrateJob` points to a distinct `ArchetypeChunk`, and `task_idx`
                // owns the disjoint slice `start..start + count` exclusively.
                let chunk = unsafe { &mut *(job.chunk_addr as *mut ArchetypeChunk) };
                let len = chunk.len as usize;
                if len == 0 {
                    continue;
                }
                if let Some(c_pb) = job.col_pb {
                    let pbs = chunk.column_slice::<PhysicsBody>(&c_pb);
                    if pbs.iter().all(|pb| pb.kind == BodyKind::Dynamic) {
                        continue;
                    }
                }

                let gt_axes_valid =
                    chunk.last_hierarchy_sync_tick != 0 && chunk.last_hierarchy_revision == hier_rev;

                chunk.mark_col_all_rows_dirty(&job.col_lt, tick);
                if let Some(ref c_gt) = job.col_gt {
                    chunk.mark_col_all_rows_dirty(c_gt, tick);
                }
                if let Some(ref c_wp) = job.col_wp {
                    chunk.mark_col_all_rows_dirty(c_wp, tick);
                }

                // Fast fused hot-path for root-only non-physics chunks (`99%+` of dynamic entities):
                // avoids `chunk.entities` heap pointer chase AND fuses `LT + Vel -> GT.w_axis` in 1 register pass!
                if !job.may_have_children && job.col_pb.is_none() && job.col_wp.is_none() {
                    let bytes = chunk.page.make_mut_bytes();
                    unsafe {
                        let lts = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(job.col_lt.byte_offset) as *mut LocalTransform,
                            len,
                        );
                        let vels = std::slice::from_raw_parts(
                            bytes.as_ptr().add(job.col_vel.byte_offset) as *const Velocity,
                            len,
                        );
                        if let Some(c_gt) = job.col_gt {
                            let gts = std::slice::from_raw_parts_mut(
                                bytes.as_mut_ptr().add(c_gt.byte_offset) as *mut GlobalTransform,
                                len,
                            );
                            if gt_axes_valid {
                                for i in 0..len {
                                    let pos = lts[i].position + vels[i].linear * dt;
                                    lts[i].position = pos;
                                    gts[i].matrix.w_axis = pos.extend(1.0);
                                }
                            } else {
                                for i in 0..len {
                                    lts[i].position += vels[i].linear * dt;
                                    gts[i].matrix = lts[i].to_matrix();
                                }
                            }
                            chunk.last_hierarchy_sync_tick = 1;
                            chunk.last_hierarchy_revision = hier_rev;
                        } else {
                            for i in 0..len {
                                lts[i].position += vels[i].linear * dt;
                            }
                        }
                    }
                    continue;
                }

                let all_roots =
                    !job.may_have_children || !hierarchy.any_in_slice_has_parent(&chunk.entities[..len]);
                let ids_opt = (!all_roots).then(|| &chunk.entities[..len]);
                let bytes = chunk.page.make_mut_bytes();
                unsafe {
                    let lts = std::slice::from_raw_parts_mut(
                        bytes.as_mut_ptr().add(job.col_lt.byte_offset) as *mut LocalTransform,
                        len,
                    );
                    let vels = std::slice::from_raw_parts(
                        bytes.as_ptr().add(job.col_vel.byte_offset) as *const Velocity,
                        len,
                    );
                    let pbs_opt = job.col_pb.map(|c_pb| {
                        std::slice::from_raw_parts(
                            bytes.as_ptr().add(c_pb.byte_offset) as *const PhysicsBody,
                            len,
                        )
                    });

                    if let Some(pbs) = pbs_opt {
                        for i in 0..len {
                            if pbs[i].kind != BodyKind::Dynamic {
                                lts[i].position += vels[i].linear * dt;
                            }
                        }
                    } else {
                        for i in 0..len {
                            lts[i].position += vels[i].linear * dt;
                        }
                    }

                    if let Some(c_wp) = job.col_wp {
                        let wps = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(c_wp.byte_offset) as *mut WorldPos,
                            len,
                        );
                        if let Some(pbs) = pbs_opt {
                            for i in 0..len {
                                if pbs[i].kind != BodyKind::Dynamic {
                                    wps[i] = wps[i].translate(vels[i].linear * dt);
                                }
                            }
                        } else {
                            for i in 0..len {
                                wps[i] = wps[i].translate(vels[i].linear * dt);
                            }
                        }
                    }

                    if let Some(c_gt) = job.col_gt {
                        let gts = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(c_gt.byte_offset) as *mut GlobalTransform,
                            len,
                        );
                        if gt_axes_valid {
                            if let Some(ids) = ids_opt {
                                for i in 0..len {
                                    if !hierarchy.has_parent(ids[i]) {
                                        gts[i].matrix.w_axis = lts[i].position.extend(1.0);
                                    }
                                }
                            } else {
                                for i in 0..len {
                                    gts[i].matrix.w_axis = lts[i].position.extend(1.0);
                                }
                            }
                        } else if let Some(ids) = ids_opt {
                            for i in 0..len {
                                if !hierarchy.has_parent(ids[i]) {
                                    gts[i].matrix = lts[i].to_matrix();
                                }
                            }
                        } else {
                            for i in 0..len {
                                gts[i].matrix = lts[i].to_matrix();
                            }
                        }
                        chunk.last_hierarchy_sync_tick = 1;
                        chunk.last_hierarchy_revision = hier_rev;
                    }
                }
            }
        });
    }

    /// Full deterministic parallel simulation step (`advance_tick` + work-stealing SoA velocity/WorldPos
    /// integration + incremental Rapier3D physics + parallel CSR `SpatialGrid` + dirty-driven parallel
    /// hierarchy propagation).
    ///
    /// Produces **100% bit-identical `state_hash()` across `1`, `4`, `8`, and `16` threads**!
    pub fn step_simulation_parallel(&mut self, dt: f32, pool: &JobPool) {
        self.advance_tick();
        self.integrate_velocities_parallel(dt, pool);
        let has_any_physics = self.physics.body_count() > 0
            || self
                .archetypes
                .iter()
                .any(|a| a.has_component(COMP_ID_PHYSICS_BODY) && a.entity_count() > 0);
        if has_any_physics {
            self.step_physics(dt);
        }
        self.sync_hierarchy_with_pool(pool);
        self.rebuild_spatial_grid_with_pool(pool);
    }

    // -------------------------------------------------------------------------
    // Spatial Grid API
    // -------------------------------------------------------------------------

    #[inline]
    pub fn spatial_grid(&self) -> &SpatialGrid {
        &self.spatial_grid
    }

    /// Rebuilds the deterministic 2-pass CSR [`SpatialGrid`] in parallel across `pool`.
    pub fn rebuild_spatial_grid_with_pool(&mut self, pool: &JobPool) {
        let hier_rev = self.hierarchy.revision();
        let mut arch_has_children: SmallVec<[bool; 16]> =
            SmallVec::from_elem(false, self.archetypes.len());
        if !self.hierarchy.is_empty() {
            for level in self.hierarchy.levels().iter().skip(1) {
                for entry in level {
                    if let Some(m) = self.entity_meta.get(entry.entity.index() as usize) {
                        if m.alive {
                            arch_has_children[m.archetype_id as usize] = true;
                        }
                    }
                }
            }
        }

        let mut views = Vec::with_capacity(1024);
        for (arch_idx, arch) in self.archetypes.iter().enumerate() {
            let Some(&col_lt) = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM) else {
                continue;
            };
            let col_gt = arch.column_layout(COMP_BIT_GLOBAL_TRANSFORM).copied();
            let has_children = arch_has_children[arch_idx];
            for chunk in arch.chunks() {
                if !chunk.is_empty() {
                    // When a root-only chunk is already synced (`GT.translation == LT.position`),
                    // reading 48B `LocalTransform` instead of 64B `GlobalTransform` cuts DRAM traffic by 25%!
                    let effective_gt = if !has_children
                        && chunk.last_hierarchy_sync_tick != 0
                        && chunk.last_hierarchy_revision == hier_rev
                    {
                        None
                    } else {
                        col_gt
                    };
                    views.push((chunk, col_lt, effective_gt));
                }
            }
        }
        let mut grid = std::mem::take(&mut self.spatial_grid);
        grid.rebuild_from_chunks_parallel(&views, pool);
        self.spatial_grid = grid;
    }
    /// Rebuilds the deterministic 2-pass CSR [`SpatialGrid`] (`16m` fine buckets, zero `HashMap`s).
    pub fn rebuild_spatial_grid(&mut self) {
        let mut batches: Vec<Vec<(EntityId, glam::Vec3)>> = Vec::new();
        for arch in &self.archetypes {
            let Some(col_lt) = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM) else {
                continue;
            };
            let col_gt = arch.column_layout(COMP_BIT_GLOBAL_TRANSFORM);
            for chunk in arch.chunks() {
                if chunk.is_empty() {
                    continue;
                }
                let mut batch = Vec::with_capacity(chunk.len as usize);
                if let Some(c_gt) = col_gt {
                    let gts = chunk.column_slice::<GlobalTransform>(c_gt);
                    for i in 0..(chunk.len as usize) {
                        batch.push((chunk.entities[i].canonical(), gts[i].translation()));
                    }
                } else {
                    let lts = chunk.column_slice::<LocalTransform>(col_lt);
                    for i in 0..(chunk.len as usize) {
                        batch.push((chunk.entities[i].canonical(), lts[i].position));
                    }
                }
                batches.push(batch);
            }
        }
        self.spatial_grid.rebuild_from_ordered_batches(&batches);
    }

    // -------------------------------------------------------------------------
    // Hierarchy API (`SocketHash` & Dirty-Driven Propagation)
    // -------------------------------------------------------------------------

    #[inline]
    pub fn hierarchy(&self) -> &HierarchyGraph {
        &self.hierarchy
    }

    pub fn begin_hierarchy_batch(&mut self) {
        self.hierarchy.begin_batch();
    }

    pub fn end_hierarchy_batch(&mut self) {
        self.hierarchy.end_batch();
    }

    /// Attach `child` under `parent`, rejecting dead entities or cycles (`SAG_E031_HIERARCHY_CYCLE`).
    pub fn set_parent(&mut self, child: EntityId, parent: EntityId) -> WorldResult<()> {
        self.set_parent_with_socket(child, parent, SocketHash::NONE)
    }

    /// Attach `child` under `parent` anchored to named socket `socket` (`OQ-004-11`).
    pub fn set_parent_with_socket(
        &mut self,
        child: EntityId,
        parent: EntityId,
        socket: SocketHash,
    ) -> WorldResult<()> {
        if !self.is_alive(child) {
            return Err(WorldError::EntityNotFound(child));
        }
        if !self.is_alive(parent) {
            return Err(WorldError::EntityNotFound(parent));
        }
        self.hierarchy.set_parent_with_socket(child, parent, socket)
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

    /// Resolves the world-space transform of `entity` (or a named `socket` on `entity`'s
    /// [`ObjectArchetypeManifest`], `OQ-004-11`), walking parent hierarchy + parent sockets
    /// even if `sync_hierarchy()` has not run yet this tick!
    pub fn socket_world_transform(
        &self,
        entity: EntityId,
        socket: SocketHash,
    ) -> Option<LocalTransform> {
        if !self.is_alive(entity) {
            return None;
        }
        let mut world_mat = self.compute_entity_world_matrix(entity)?;
        if socket != SocketHash::NONE {
            let inst = self.get_archetype_instance(entity)?;
            let sock_mat = self.object_archetypes.get(inst.archetype_id)?.socket_matrix(socket)?;
            world_mat *= sock_mat;
        }
        let (scale, rotation, position) = world_mat.to_scale_rotation_translation();
        Some(LocalTransform {
            position,
            rotation,
            scale,
        })
    }

    pub(crate) fn compute_entity_world_matrix(&self, entity: EntityId) -> Option<Mat4> {
        if !self.is_alive(entity) {
            return None;
        }
        let local_mat = self
            .get_local_transform(entity)
            .map(|lt| lt.to_matrix())
            .or_else(|| self.get_global_transform(entity).map(|gt| gt.matrix))?;

        let Some(parent) = self.hierarchy.parent_of(entity) else {
            return Some(local_mat);
        };
        let mut parent_world = self
            .compute_entity_world_matrix(parent)
            .unwrap_or(Mat4::IDENTITY);
        let parent_sock = self
            .hierarchy
            .socket_of(entity)
            .unwrap_or(SocketHash::NONE);
        if parent_sock != SocketHash::NONE {
            if let Some(sock_mat) = read_socket_mat(
                &self.entity_meta,
                &self.archetypes,
                &self.object_archetypes,
                parent,
                parent_sock,
            ) {
                parent_world *= sock_mat;
            }
        }
        Some(parent_world * local_mat)
    }

    fn ensure_global_transforms(&mut self) {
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
    }

    /// Propagate `LocalTransform` -> `GlobalTransform` depth-by-depth with dirty-chunk skipping
    /// and `SocketHash` resolution!
    pub fn sync_hierarchy(&mut self) {
        self.ensure_global_transforms();

        let required = COMP_LOCAL_TRANSFORM | COMP_GLOBAL_TRANSFORM;
        let hierarchy = &self.hierarchy;
        let hier_rev = hierarchy.revision();
        let tick = self.tick;

        for arch in &mut self.archetypes {
            if (arch.component_mask & required) != required {
                continue;
            }
            let (Some(&col_gt), Some(&col_lt)) = (
                arch.column_layout(COMP_BIT_GLOBAL_TRANSFORM),
                arch.column_layout(COMP_BIT_LOCAL_TRANSFORM),
            ) else {
                continue;
            };
            for chunk in arch.chunks_mut() {
                if chunk.is_empty() {
                    continue;
                }
                if chunk.last_hierarchy_sync_tick != 0 && chunk.last_hierarchy_revision == hier_rev
                {
                    continue;
                }
                let (ids, globals, locals) = chunk
                    .entities_and_column_mut_and_ref::<GlobalTransform, LocalTransform>(
                        &col_gt, &col_lt, tick,
                    );
                for ((&id, g), l) in ids.iter().zip(globals.iter_mut()).zip(locals.iter()) {
                    if !hierarchy.has_parent(id) {
                        g.matrix = l.to_matrix();
                    }
                }
                chunk.last_hierarchy_sync_tick = 1;
                chunk.last_hierarchy_revision = hier_rev;
            }
        }

        self.propagate_child_levels(tick, None);
    }

    /// Parallel work-stealing `sync_hierarchy` across `pool` (`TDD-004` §3.1).
    pub fn sync_hierarchy_with_pool(&mut self, pool: &JobPool) {
        self.ensure_global_transforms();

        let required = COMP_LOCAL_TRANSFORM | COMP_GLOBAL_TRANSFORM;
        let hierarchy = &self.hierarchy;
        let hier_empty = hierarchy.is_empty();
        let hier_rev = hierarchy.revision();
        let tick = self.tick;

        let mut dirty_jobs: SmallVec<[(usize, ColumnLayout, ColumnLayout); 32]> = SmallVec::new();
        for arch in &mut self.archetypes {
            if (arch.component_mask & required) != required {
                continue;
            }
            let (Some(&col_gt), Some(&col_lt)) = (
                arch.column_layout(COMP_BIT_GLOBAL_TRANSFORM),
                arch.column_layout(COMP_BIT_LOCAL_TRANSFORM),
            ) else {
                continue;
            };
            for chunk in arch.chunks_mut() {
                if !chunk.is_empty()
                    && (chunk.last_hierarchy_sync_tick == 0
                        || chunk.last_hierarchy_revision != hier_rev)
                {
                    dirty_jobs.push((chunk as *mut ArchetypeChunk as usize, col_gt, col_lt));
                }
            }
        }

        let sync_one_chunk = |chunk_addr: usize, col_gt: &ColumnLayout, col_lt: &ColumnLayout| {
            let chunk = unsafe { &mut *(chunk_addr as *mut ArchetypeChunk) };
            let (ids, globals, locals) = chunk
                .entities_and_column_mut_and_ref::<GlobalTransform, LocalTransform>(
                    col_gt, col_lt, tick,
                );
            if hier_empty {
                for (g, l) in globals.iter_mut().zip(locals.iter()) {
                    g.matrix = l.to_matrix();
                }
            } else {
                for ((&id, g), l) in ids.iter().zip(globals.iter_mut()).zip(locals.iter()) {
                    if !hierarchy.has_parent(id) {
                        g.matrix = l.to_matrix();
                    }
                }
            }
            chunk.last_hierarchy_sync_tick = 1;
            chunk.last_hierarchy_revision = hier_rev;
        };

        if dirty_jobs.len() <= 2 {
            for &(addr, ref col_gt, ref col_lt) in &dirty_jobs {
                sync_one_chunk(addr, col_gt, col_lt);
            }
        } else {
            let num_tasks = (pool.thread_count() * 2).min(dirty_jobs.len()).max(1);
            let base = dirty_jobs.len() / num_tasks;
            let rem = dirty_jobs.len() % num_tasks;
            let jobs_ref = &dirty_jobs;
            pool.execute_tasks(num_tasks, |_worker, task_idx| {
                let start = task_idx * base + task_idx.min(rem);
                let count = base + usize::from(task_idx < rem);
                for &(addr, ref col_gt, ref col_lt) in &jobs_ref[start..start + count] {
                    sync_one_chunk(addr, col_gt, col_lt);
                }
            });
        }

        self.propagate_child_levels(tick, Some(pool));
    }

    fn propagate_child_levels(&mut self, tick: u64, pool: Option<&JobPool>) {
        let levels = self.hierarchy.levels();
        if levels.len() <= 1 {
            return;
        }
        let entity_meta = &self.entity_meta;
        let obj_archs = &self.object_archetypes;
        let archetypes = &mut self.archetypes;

        type ArchHierarchyCols = (
            Option<ColumnLayout>,
            Option<ColumnLayout>,
            Option<ColumnLayout>,
        );
        let arch_cols: SmallVec<[ArchHierarchyCols; 16]> = archetypes
            .iter()
            .map(|a| {
                (
                    a.column_layout(COMP_BIT_LOCAL_TRANSFORM).copied(),
                    a.column_layout(COMP_BIT_GLOBAL_TRANSFORM).copied(),
                    a.column_layout(COMP_BIT_ARCHETYPE_INSTANCE).copied(),
                )
            })
            .collect();

        let mut world_mats = Vec::new();
        for level in levels.iter().skip(1) {
            if let Some(pool) = pool.filter(|p| p.thread_count() > 1 && level.len() >= 256) {
                world_mats.resize(level.len(), Mat4::IDENTITY);
                let arch_ref: &[ArchetypeStore] = &*archetypes;
                let cols_ref = &arch_cols;
                pool.par_chunks_mut(&mut world_mats, 256, |_worker, start, out_slice| {
                    for (offset, dst_mat) in out_slice.iter_mut().enumerate() {
                        let entry = &level[start + offset];
                        let mut parent_mat = Mat4::IDENTITY;
                        if let Some(&p_meta) = entity_meta.get(entry.parent.index() as usize) {
                            if p_meta.alive && p_meta.generation == entry.parent.generation() {
                                let p_arch_idx = p_meta.archetype_id as usize;
                                let p_chunk =
                                    &arch_ref[p_arch_idx].chunks()[p_meta.chunk_idx as usize];
                                if let Some(ref c_gt) = cols_ref[p_arch_idx].1 {
                                    if let Some(gt) =
                                        p_chunk.get::<GlobalTransform>(c_gt, p_meta.row_idx)
                                    {
                                        parent_mat = gt.matrix;
                                    }
                                }
                                if entry.socket != SocketHash::NONE {
                                    if let Some(ref c_ai) = cols_ref[p_arch_idx].2 {
                                        if let Some(inst) =
                                            p_chunk.get::<ArchetypeInstance>(c_ai, p_meta.row_idx)
                                        {
                                            if let Some(sock_mat) = obj_archs
                                                .get(inst.archetype_id)
                                                .and_then(|oa| oa.socket_matrix(entry.socket))
                                            {
                                                parent_mat *= sock_mat;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let mut local_mat = Mat4::IDENTITY;
                        if let Some(&c_meta) = entity_meta.get(entry.entity.index() as usize) {
                            if c_meta.alive && c_meta.generation == entry.entity.generation() {
                                let c_arch_idx = c_meta.archetype_id as usize;
                                if let Some(ref c_lt) = cols_ref[c_arch_idx].0 {
                                    let c_chunk =
                                        &arch_ref[c_arch_idx].chunks()[c_meta.chunk_idx as usize];
                                    if let Some(l) =
                                        c_chunk.get::<LocalTransform>(c_lt, c_meta.row_idx)
                                    {
                                        local_mat = l.to_matrix();
                                    }
                                }
                            }
                        }
                        *dst_mat = parent_mat * local_mat;
                    }
                });

                for (entry, &mat) in level.iter().zip(world_mats.iter()) {
                    let Some(&c_meta) = entity_meta.get(entry.entity.index() as usize) else {
                        continue;
                    };
                    if !c_meta.alive || c_meta.generation != entry.entity.generation() {
                        continue;
                    }
                    let c_arch_idx = c_meta.archetype_id as usize;
                    let Some(ref c_gt) = arch_cols[c_arch_idx].1 else {
                        continue;
                    };
                    let c_chunk =
                        &mut archetypes[c_arch_idx].chunks_mut()[c_meta.chunk_idx as usize];
                    if let Some(gt) = c_chunk.get_mut::<GlobalTransform>(c_gt, c_meta.row_idx, tick)
                    {
                        gt.matrix = mat;
                    }
                }
                continue;
            }

            for entry in level {
                let mut parent_mat = Mat4::IDENTITY;
                if let Some(&p_meta) = entity_meta.get(entry.parent.index() as usize) {
                    if p_meta.alive && p_meta.generation == entry.parent.generation() {
                        let p_arch_idx = p_meta.archetype_id as usize;
                        let p_chunk = &archetypes[p_arch_idx].chunks()[p_meta.chunk_idx as usize];
                        if let Some(ref c_gt) = arch_cols[p_arch_idx].1 {
                            if let Some(gt) = p_chunk.get::<GlobalTransform>(c_gt, p_meta.row_idx) {
                                parent_mat = gt.matrix;
                            }
                        }
                        if entry.socket != SocketHash::NONE {
                            if let Some(ref c_ai) = arch_cols[p_arch_idx].2 {
                                if let Some(inst) =
                                    p_chunk.get::<ArchetypeInstance>(c_ai, p_meta.row_idx)
                                {
                                    if let Some(sock_mat) = obj_archs
                                        .get(inst.archetype_id)
                                        .and_then(|oa| oa.socket_matrix(entry.socket))
                                    {
                                        parent_mat *= sock_mat;
                                    }
                                }
                            }
                        }
                    }
                }

                let Some(&c_meta) = entity_meta.get(entry.entity.index() as usize) else {
                    continue;
                };
                if !c_meta.alive || c_meta.generation != entry.entity.generation() {
                    continue;
                }
                let c_arch_idx = c_meta.archetype_id as usize;
                let Some(ref c_gt) = arch_cols[c_arch_idx].1 else {
                    continue;
                };
                let c_chunk = &mut archetypes[c_arch_idx].chunks_mut()[c_meta.chunk_idx as usize];
                let local_mat = arch_cols[c_arch_idx]
                    .0
                    .as_ref()
                    .and_then(|c_lt| c_chunk.get::<LocalTransform>(c_lt, c_meta.row_idx))
                    .map(|l| l.to_matrix())
                    .unwrap_or(Mat4::IDENTITY);
                if let Some(gt) = c_chunk.get_mut::<GlobalTransform>(c_gt, c_meta.row_idx, tick) {
                    gt.matrix = parent_mat * local_mat;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Sparse Tags, Relations & Rollback-Safe Blueprint Runtimes
    // -------------------------------------------------------------------------

    #[inline]
    pub fn sparse(&self) -> &SparseTable {
        &self.sparse
    }

    #[inline]
    pub fn sparse_mut(&mut self) -> &mut SparseTable {
        &mut self.sparse
    }

    #[inline]
    pub fn blueprint_runtimes(&self) -> &PagedSparseSet<BlueprintRuntimeBlob> {
        &self.blueprint_runtimes
    }

    /// Monotonic world-timeline identifier bumped on new worlds, `restore_from_snapshot`, and
    /// `fork_snapshot` so external caches (`BlueprintVm`) discard stale pre-restore pending queues
    /// while preserving in-timeline `attach`/`detach` across ordinary `despawn` calls.
    #[inline]
    pub fn timeline_epoch(&self) -> u64 {
        self.timeline_epoch
    }

    /// Monotonic structural sync token bumped whenever `blueprint_runtimes`, `despawn`, or
    /// `restore_from_snapshot` mutates `World`'s runtime set externally.
    #[inline]
    pub fn runtime_sync_id(&self) -> u64 {
        self.runtime_sync_id
    }

    #[inline]
    pub fn blueprint_runtimes_mut(&mut self) -> &mut PagedSparseSet<BlueprintRuntimeBlob> {
        self.runtime_sync_id = alloc_runtime_sync_id();
        &mut self.blueprint_runtimes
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
        Arc::make_mut(&mut self.schemas)
    }

    // -------------------------------------------------------------------------
    // CoW Snapshots, Rollback, Forking & Parallel `LtHash` `state_hash()`
    // -------------------------------------------------------------------------

    #[inline]
    pub fn snapshots(&self) -> &SnapshotRing {
        &self.snapshots
    }

    /// Capture an `O(pages + chunks)` Copy-on-Write [`WorldSnapshot`] (including `SharedStaticPhysics`,
    /// `DynamicPhysicsSnapshot`, and `BlueprintRuntimeBlob`s) and store it in [`SnapshotRing`].
    pub fn commit_snapshot(&mut self) -> WorldSnapshot {
        let snap = self.create_snapshot();
        self.snapshots.commit(snap.clone());
        snap
    }

    /// Rewind this world (including full Rapier dynamic solver manifolds & Blueprint FSM state!)
    /// to the exact CoW snapshot stored at `tick`.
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
        self.free_indices = Arc::clone(&snap.free_indices);
        self.entity_meta = snap.entity_meta.clone();
        self.archetypes = snap.archetypes.iter().map(ArchetypeStore::clone_cow).collect();
        self.low_mask_table = snap.low_mask_table.clone();
        self.signature_to_table = Arc::clone(&snap.signature_to_table);
        self.table_graph = Arc::clone(&snap.table_graph);
        self.component_registry = Arc::clone(&snap.component_registry);
        self.object_archetypes = Arc::clone(&snap.object_archetypes);
        self.game_mode_rules = snap.game_mode_rules.as_ref().map(Arc::clone);
        self.sparse = snap.sparse.clone();
        self.blueprint_runtimes = snap.blueprint_runtimes.clone();
        self.hierarchy = snap.hierarchy.clone();
        self.schemas = Arc::clone(&snap.schemas);
        self.entity_count = snap.entity_count;
        self.timeline_epoch = alloc_runtime_sync_id();
        self.runtime_sync_id = alloc_runtime_sync_id();
        self.physics.restore_dynamic_state(
            Arc::clone(&snap.shared_static_physics),
            snap.dynamic_physics.as_ref().map(Arc::clone),
        );
    }

    /// Fork an independent `World` sharing all `ChunkPage`s, `EntityMetaPage`s, and `SharedStaticPhysics`
    /// zero-copy via `Arc::clone`!
    pub fn fork_snapshot(&self) -> World {
        let mut forked_phys = PhysicsWorld::with_gravity(self.physics.gravity);
        forked_phys.restore_dynamic_state(
            Arc::clone(self.physics.shared_static()),
            self.physics.snapshot_dynamic_state(),
        );

        World {
            tick: self.tick,
            next_index: self.next_index,
            free_indices: Arc::clone(&self.free_indices),
            entity_meta: self.entity_meta.clone(),
            archetypes: self
                .archetypes
                .iter()
                .map(ArchetypeStore::clone_cow)
                .collect(),
            low_mask_table: self.low_mask_table.clone(),
            signature_to_table: Arc::clone(&self.signature_to_table),
            table_graph: Arc::clone(&self.table_graph),
            component_registry: Arc::clone(&self.component_registry),
            object_archetypes: Arc::clone(&self.object_archetypes),
            game_mode_rules: self.game_mode_rules.as_ref().map(Arc::clone),
            sparse: self.sparse.clone(),
            blueprint_runtimes: self.blueprint_runtimes.clone(),
            hierarchy: self.hierarchy.clone(),
            schemas: Arc::clone(&self.schemas),
            snapshots: SnapshotRing::new(self.snapshots.max_snapshots()),
            physics: forked_phys,
            spatial_grid: SpatialGrid::new(),
            entity_count: self.entity_count,
            timeline_epoch: alloc_runtime_sync_id(),
            runtime_sync_id: alloc_runtime_sync_id(),
        }
    }

    /// Fork a new `World` directly from a historical snapshot retained at `tick`.
    pub fn fork_from_tick(&self, tick: u64) -> WorldResult<World> {
        let snap = self
            .snapshots
            .get(tick)
            .ok_or(WorldError::SnapshotNotFound(tick))?;
        let mut forked = World::with_snapshot_capacity(self.snapshots.max_snapshots());
        forked.physics.gravity = self.physics.gravity;
        forked.restore_from_snapshot(snap);
        Ok(forked)
    }

    /// Ensures `SharedStaticPhysics` is built once on `EditorAuthored` before forking PIE worlds.
    pub fn ensure_shared_static_physics(&mut self) {
        if self.physics.shared_static().entity_to_collider.is_empty() {
            let has_static = self
                .archetypes
                .iter()
                .any(|a| a.has_component(COMP_ID_PHYSICS_BODY) && a.entity_count() > 0);
            if has_static {
                let mut phys = std::mem::take(&mut self.physics);
                phys.build_static_only_from_world(self);
                self.physics = phys;
            }
        }
    }

    /// Sub-millisecond / `< 5 ms` @ `500k` Copy-on-Write PIE fork (`TDD-004` §2, §5):
    /// clones `Arc<ChunkPage>`, `Arc<EntityMetaPage>`, and `Arc<SharedStaticPhysics>` in O(chunks + pages)
    /// without duplicating 450,000+ static solver maps!
    pub fn fork_for_pie(&self) -> World {
        World {
            tick: self.tick,
            next_index: self.next_index,
            free_indices: Arc::clone(&self.free_indices),
            entity_meta: self.entity_meta.clone(),
            archetypes: self
                .archetypes
                .iter()
                .map(ArchetypeStore::clone_cow)
                .collect(),
            low_mask_table: self.low_mask_table.clone(),
            signature_to_table: Arc::clone(&self.signature_to_table),
            table_graph: Arc::clone(&self.table_graph),
            component_registry: Arc::clone(&self.component_registry),
            object_archetypes: Arc::clone(&self.object_archetypes),
            game_mode_rules: self.game_mode_rules.as_ref().map(Arc::clone),
            sparse: self.sparse.clone(),
            blueprint_runtimes: self.blueprint_runtimes.clone(),
            hierarchy: self.hierarchy.clone(),
            schemas: Arc::clone(&self.schemas),
            snapshots: SnapshotRing::new(64),
            physics: self.physics.fork_for_pie(),
            spatial_grid: SpatialGrid::new(),
            entity_count: self.entity_count,
            timeline_epoch: alloc_runtime_sync_id(),
            runtime_sync_id: alloc_runtime_sync_id(),
        }
    }

    /// Compute canonical 256-bit `BLAKE3` + Bellare-Micciancio `LtHash` state digest.
    ///
    /// Order-independent across chunk/row layout AND 100% bit-identical to
    /// [`Self::state_hash_with_pool`] across `1`, `4`, `8`, and `16` worker threads!
    pub fn state_hash(&self) -> [u8; 32] {
        let mut chunk_lt = [0u64; 4];
        for arch in &self.archetypes {
            for chunk in arch.chunks() {
                if chunk.is_empty() {
                    continue;
                }
                let lt = chunk.compute_or_get_lt_hash(
                    &arch.signature,
                    &arch.columns,
                    &self.component_registry,
                    |_| 0,
                );
                add_lt_hash(&mut chunk_lt, lt);
            }
        }
        self.finalize_state_hash_from_chunk_lt(chunk_lt)
    }

    /// Parallel work-stealing `state_hash` across `pool` (`1`, `4`, `8`, `16` threads produce
    /// **100% bit-identical** `[u8; 32]` digests to [`Self::state_hash`]!).
    pub fn state_hash_with_pool(&self, pool: &JobPool) -> [u8; 32] {
        let mut chunk_lt = [0u64; 4];
        let reg = &*self.component_registry;
        for arch in &self.archetypes {
            let chunks = arch.chunks();
            if chunks.is_empty() {
                continue;
            }
            let sig = &arch.signature;
            let cols = &arch.columns;
            let partials =
                pool.par_map_chunks_deterministic(chunks.len(), 8, |_worker, range| {
                    let mut local_lt = [0u64; 4];
                    for chunk in &chunks[range] {
                        if !chunk.is_empty() {
                            add_lt_hash(
                                &mut local_lt,
                                chunk.compute_or_get_lt_hash(sig, cols, reg, |_| 0),
                            );
                        }
                    }
                    local_lt
                });
            for lt in partials {
                add_lt_hash(&mut chunk_lt, lt);
            }
        }
        self.finalize_state_hash_from_chunk_lt(chunk_lt)
    }

    fn finalize_state_hash_from_chunk_lt(&self, chunk_lt: [u64; 4]) -> [u8; 32] {
        // Compute order-independent LtHash of non-zero EntityMeta flags & non-zero domain partitions
        let mut flags_lt = [0u64; 4];
        let total_slots = self.entity_meta.len();
        let mut h = blake3::Hasher::new();
        for (p_idx, page) in self.entity_meta.pages().iter().enumerate() {
            let base = p_idx * crate::entity::ENTITY_META_PAGE_SLOTS;
            let count = (total_slots - base).min(crate::entity::ENTITY_META_PAGE_SLOTS);
            for (off, meta) in page.slots[..count].iter().enumerate() {
                if meta.alive && (meta.flags_u16 != 0 || meta.domain_partition != 0) {
                    let idx = (base + off) as u32;
                    let canonical =
                        EntityId::new_canonical(idx, meta.generation, meta.domain_partition);
                    h.reset();
                    h.update(b"sag-world::meta-flags::v2");
                    h.update(&canonical.raw().to_le_bytes());
                    h.update(&meta.flags_u16.to_le_bytes());
                    h.update(&[meta.domain_partition]);
                    let b = h.finalize();
                    let bytes = b.as_bytes();
                    flags_lt[0] =
                        flags_lt[0].wrapping_add(u64::from_le_bytes(bytes[0..8].try_into().unwrap()));
                    flags_lt[1] = flags_lt[1]
                        .wrapping_add(u64::from_le_bytes(bytes[8..16].try_into().unwrap()));
                    flags_lt[2] = flags_lt[2]
                        .wrapping_add(u64::from_le_bytes(bytes[16..24].try_into().unwrap()));
                    flags_lt[3] = flags_lt[3]
                        .wrapping_add(u64::from_le_bytes(bytes[24..32].try_into().unwrap()));
                }
            }
        }

        // Order-independent LtHash of BlueprintRuntimeBlob entries
        let mut bp_lt = [0u64; 4];
        if !self.blueprint_runtimes.is_empty() {
            for (&eid, blob) in self
                .blueprint_runtimes
                .entities()
                .iter()
                .zip(self.blueprint_runtimes.values().iter())
            {
                h.reset();
                h.update(b"sag-world::bp-runtime::v2");
                h.update(&eid.canonical().raw().to_le_bytes());
                blob.hash_into(&mut h);
                let b = h.finalize();
                let bytes = b.as_bytes();
                bp_lt[0] =
                    bp_lt[0].wrapping_add(u64::from_le_bytes(bytes[0..8].try_into().unwrap()));
                bp_lt[1] =
                    bp_lt[1].wrapping_add(u64::from_le_bytes(bytes[8..16].try_into().unwrap()));
                bp_lt[2] =
                    bp_lt[2].wrapping_add(u64::from_le_bytes(bytes[16..24].try_into().unwrap()));
                bp_lt[3] =
                    bp_lt[3].wrapping_add(u64::from_le_bytes(bytes[24..32].try_into().unwrap()));
            }
        }

        let mut root = blake3::Hasher::new();
        root.update(b"sag-world::state-hash::v2");
        root.update(&self.tick.to_le_bytes());
        root.update(&(self.entity_count as u64).to_le_bytes());
        for lane in chunk_lt {
            root.update(&lane.to_le_bytes());
        }
        for lane in flags_lt {
            root.update(&lane.to_le_bytes());
        }
        for lane in bp_lt {
            root.update(&lane.to_le_bytes());
        }
        self.hierarchy.hash_into(&mut root);
        self.sparse.hash_into(&mut root);
        *root.finalize().as_bytes()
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

    /// Incrementally synchronize added/removed/mutated physics bodies without resetting contact manifolds.
    pub fn sync_physics_incremental(&mut self) {
        let mut phys = std::mem::take(&mut self.physics);
        phys.sync_incremental(self);
        self.physics = phys;
    }

    /// Temporarily splits out the embedded [`PhysicsWorld`] so systems (such as `BlueprintVm::tick_all`)
    /// can borrow `&mut World` and `&PhysicsWorld` simultaneously without copying!
    pub fn with_world_and_physics<R>(&mut self, f: impl FnOnce(&mut World, &PhysicsWorld) -> R) -> R {
        let phys = std::mem::take(&mut self.physics);
        let res = f(self, &phys);
        self.physics = phys;
        res
    }

    /// Step the embedded deterministic Rapier3D physics simulation by `dt` seconds.
    pub fn step_physics(&mut self, dt: f32) {
        let mut phys = std::mem::take(&mut self.physics);
        phys.step(self, dt);
        self.physics = phys;
    }

    // -------------------------------------------------------------------------
    // Private TableGraph & Migration Helpers
    // -------------------------------------------------------------------------

    #[inline]
    fn pop_free_index(&mut self) -> Option<u32> {
        if self.free_indices.is_empty() {
            None
        } else {
            Arc::make_mut(&mut self.free_indices).pop()
        }
    }

    fn create_snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            tick: self.tick,
            state_hash: self.state_hash(),
            next_index: self.next_index,
            free_indices: Arc::clone(&self.free_indices),
            entity_meta: self.entity_meta.clone(),
            archetypes: self
                .archetypes
                .iter()
                .map(ArchetypeStore::clone_cow)
                .collect(),
            low_mask_table: self.low_mask_table.clone(),
            signature_to_table: Arc::clone(&self.signature_to_table),
            table_graph: Arc::clone(&self.table_graph),
            component_registry: Arc::clone(&self.component_registry),
            object_archetypes: Arc::clone(&self.object_archetypes),
            game_mode_rules: self.game_mode_rules.as_ref().map(Arc::clone),
            sparse: self.sparse.clone(),
            blueprint_runtimes: self.blueprint_runtimes.clone(),
            hierarchy: self.hierarchy.clone(),
            schemas: Arc::clone(&self.schemas),
            shared_static_physics: Arc::clone(self.physics.shared_static()),
            dynamic_physics: self.physics.snapshot_dynamic_state(),
            entity_count: self.entity_count,
        }
    }

    #[inline]
    fn live_meta(&self, entity: EntityId) -> Option<EntityMeta> {
        if entity.is_invalid() {
            return None;
        }
        let meta = *self.entity_meta.get(entity.index() as usize)?;
        if meta.alive
            && meta.generation == entity.generation()
            && meta.domain_partition == entity.partition()
        {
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

    pub(crate) fn get_or_create_table_by_signature(&mut self, sig: &[ComponentId]) -> EcsTableId {
        let mut canonical_sig = TableSignature::from_slice(sig);
        canonical_sig.sort_unstable();
        canonical_sig.dedup();

        // Fast path for pure low-64 component masks
        let all_low = canonical_sig.iter().all(|c| c.0 < 64);
        if all_low {
            let mut mask = 0u64;
            for &c in &canonical_sig {
                mask |= 1u64 << c.0;
            }
            if let Some(&id) = self.low_mask_table.get(&mask) {
                return EcsTableId(id);
            }
        }

        if let Some(&tid) = self.signature_to_table.get(&canonical_sig) {
            return tid;
        }

        let new_id = EcsTableId(self.archetypes.len() as u32);
        let store =
            ArchetypeStore::from_signature(new_id, canonical_sig.clone(), &self.component_registry);
        if all_low {
            self.low_mask_table.insert(store.component_mask, new_id.0);
        }
        self.archetypes.push(store);
        Arc::make_mut(&mut self.signature_to_table).insert(canonical_sig, new_id);
        new_id
    }

    fn resolve_add_component(&mut self, src: EcsTableId, cid: ComponentId) -> EcsTableId {
        if let Some(&dst) = self.table_graph.add_edges.get(&(src, cid)) {
            return dst;
        }
        let mut next_sig = self.archetypes[src.0 as usize].signature.clone();
        if let Err(pos) = next_sig.binary_search(&cid) {
            next_sig.insert(pos, cid);
        }
        let dst = self.get_or_create_table_by_signature(&next_sig);
        let graph = Arc::make_mut(&mut self.table_graph);
        graph.add_edges.insert((src, cid), dst);
        graph.remove_edges.insert((dst, cid), src);
        dst
    }

    fn resolve_remove_component(&mut self, src: EcsTableId, cid: ComponentId) -> EcsTableId {
        if let Some(&dst) = self.table_graph.remove_edges.get(&(src, cid)) {
            return dst;
        }
        let mut next_sig = self.archetypes[src.0 as usize].signature.clone();
        if let Ok(pos) = next_sig.binary_search(&cid) {
            next_sig.remove(pos);
        }
        let dst = self.get_or_create_table_by_signature(&next_sig);
        let graph = Arc::make_mut(&mut self.table_graph);
        graph.remove_edges.insert((src, cid), dst);
        graph.add_edges.insert((dst, cid), src);
        dst
    }

    #[allow(dead_code)]
    fn get_or_create_archetype(&mut self, mask: ComponentMask) -> u32 {
        if let Some(&id) = self.low_mask_table.get(&mask) {
            return id;
        }
        let sig = signature_from_mask(mask);
        self.get_or_create_table_by_signature(&sig).0
    }

    fn migrate_entity_to_table(&mut self, entity: EntityId, dst_table: EcsTableId) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        let old_arch_id = meta.archetype_id;
        let new_arch_id = dst_table.0;
        if old_arch_id == new_arch_id {
            return Ok(());
        }

        let canonical = self.canonical_id_for_meta(meta);
        let tick = self.tick;
        let (new_chunk, new_row) = self.archetypes[new_arch_id as usize]
            .push_empty_row_with_registry(canonical, &self.component_registry, tick);

        if old_arch_id < new_arch_id {
            let (left, right) = self.archetypes.split_at_mut(new_arch_id as usize);
            right[0].copy_overlapping_row_from(
                new_chunk,
                new_row,
                &left[old_arch_id as usize],
                meta.chunk_idx,
                meta.row_idx,
                tick,
            );
        } else {
            let (left, right) = self.archetypes.split_at_mut(old_arch_id as usize);
            left[new_arch_id as usize].copy_overlapping_row_from(
                new_chunk,
                new_row,
                &right[0],
                meta.chunk_idx,
                meta.row_idx,
                tick,
            );
        }

        let moved = self.archetypes[old_arch_id as usize].swap_remove_at_tick(
            meta.chunk_idx,
            meta.row_idx,
            tick,
        );
        if let Some(moved_id) = moved {
            if let Some(m_slot) = self.entity_meta.get_mut(moved_id.index() as usize) {
                m_slot.row_idx = meta.row_idx;
            }
        }

        let slot = self.entity_meta.get_mut(entity.index() as usize).unwrap();
        slot.archetype_id = new_arch_id;
        slot.chunk_idx = new_chunk;
        slot.row_idx = new_row;
        Ok(())
    }

    fn set_copy_by_id<T: Copy + 'static>(
        &mut self,
        entity: EntityId,
        cid: ComponentId,
        value: T,
    ) -> WorldResult<()> {
        let meta = self
            .live_meta(entity)
            .ok_or(WorldError::EntityNotFound(entity))?;
        if !self.archetypes[meta.archetype_id as usize].has_component(cid) {
            let dst_table = self.resolve_add_component(EcsTableId(meta.archetype_id), cid);
            self.migrate_entity_to_table(entity, dst_table)?;
        }
        let meta = *self.entity_meta.get(entity.index() as usize).unwrap();
        self.archetypes[meta.archetype_id as usize].set_component_by_id(
            cid,
            meta.chunk_idx,
            meta.row_idx,
            value,
            self.tick,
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
        let tick = self.tick;
        self.archetypes[meta.archetype_id as usize].get_component_mut_by_id(
            ComponentId(u16::from(bit_index)),
            meta.chunk_idx,
            meta.row_idx,
            tick,
        )
    }
}

#[inline]
fn add_lt_hash(acc: &mut [u64; 4], other: [u64; 4]) {
    acc[0] = acc[0].wrapping_add(other[0]);
    acc[1] = acc[1].wrapping_add(other[1]);
    acc[2] = acc[2].wrapping_add(other[2]);
    acc[3] = acc[3].wrapping_add(other[3]);
}

#[inline]
fn read_socket_mat(
    entity_meta: &EntityMetaTable,
    archetypes: &[ArchetypeStore],
    obj_archs: &ArchetypeRegistry,
    parent: EntityId,
    socket: SocketHash,
) -> Option<Mat4> {
    let meta = *entity_meta.get(parent.index() as usize)?;
    if !meta.alive || meta.generation != parent.generation() {
        return None;
    }
    let inst = archetypes[meta.archetype_id as usize].get_component::<ArchetypeInstance>(
        COMP_BIT_ARCHETYPE_INSTANCE,
        meta.chunk_idx,
        meta.row_idx,
    )?;
    obj_archs.get(inst.archetype_id)?.socket_matrix(socket)
}
