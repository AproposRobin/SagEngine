//! Generational `EntityId(u64)`, CoW-paged `EntityMetaTable`, and disambiguated
//! `ComponentId(u16)`, `EcsTableId(u32)`, `ObjectArchetypeId(u64)`, and `SocketHash(u32)` (`TDD-004`).

use sag_kernel::{hash_str_u32, hash_str_u64};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;

/// Entity is replicated across the network (`sag-net`).
pub const FLAG_REPLICATED: u8 = 1 << 0;
/// Entity is persisted into deterministic RON level manifests.
pub const FLAG_PERSISTENT: u8 = 1 << 1;
/// Entity is pinned/locked by a human director (`sag-director`); AI mutations rejected unless overridden.
pub const FLAG_HUMAN_LOCKED: u8 = 1 << 2;
/// Entity has unreviewed AI changes highlighted in the Viewport Information Bridge.
pub const FLAG_UNREVIEWED: u8 = 1 << 3;

/// v2.0 `u16` entity flag: gizmo-placed transform is locked while `ObjectArchetype` component propagation remains allowed (`OQ-004-04`).
pub const FLAG16_REPLICATED: u16 = FLAG_REPLICATED as u16;
pub const FLAG16_PERSISTENT: u16 = FLAG_PERSISTENT as u16;
pub const FLAG16_HUMAN_LOCKED: u16 = FLAG_HUMAN_LOCKED as u16;
pub const FLAG16_UNREVIEWED: u16 = FLAG_UNREVIEWED as u16;
pub const FLAG16_TRANSFORM_LOCKED: u16 = 1 << 4;
pub const FLAG16_INSTANCE_LOCKED: u16 = 1 << 5;
pub const FLAG16_DORMANT: u16 = 1 << 6;

const INDEX_MASK: u64 = 0xFFFF_FFFF;
const GEN_SHIFT: u32 = 32;
const GEN_MASK: u64 = 0x00FF_FFFF;
const PARTITION_SHIFT: u32 = 56;
const PARTITION_MASK: u64 = 0xFF;

/// Number of `EntityMeta` slots per Copy-on-Write page (`4,096` slots = `80 KiB` per page).
pub const ENTITY_META_PAGE_SLOTS: usize = 4096;

/// Dynamic ECS component identifier (`0..=65,534`, `u16::MAX` reserved as invalid).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct ComponentId(pub u16);

impl ComponentId {
    pub const INVALID: Self = Self(u16::MAX);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Transient internal ECS SoA structural table index (`XDRIFT-10` — distinct from [`ObjectArchetypeId`]).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct EcsTableId(pub u32);

/// Canonical authored Object Archetype identifier (`objects/<slug>/archetype.ron`, 64-bit `BLAKE3`).
#[derive(
    Copy,
    Clone,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    Hash,
    Debug,
    Default,
    bytemuck::Pod,
    bytemuck::Zeroable,
    Serialize,
    Deserialize,
)]
#[repr(transparent)]
pub struct ObjectArchetypeId(pub u64);

impl ObjectArchetypeId {
    pub const NONE: Self = Self(0);

    #[inline]
    pub fn from_slug(slug: &str) -> Self {
        let h = hash_str_u64(slug);
        Self(if h == 0 { 1 } else { h })
    }
}

/// Dense wire index assigned by `ArchetypeRegistry` for compact 4-byte `sag-net` spawn messages (`TDD-004`).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct ArchetypeNetIndex(pub u32);

/// Deterministic 32-bit `BLAKE3` socket identifier (`"muzzle"`, `"head"`, `"seat_driver"`).
#[derive(
    Copy,
    Clone,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    Hash,
    Debug,
    Default,
    bytemuck::Pod,
    bytemuck::Zeroable,
    Serialize,
    Deserialize,
)]
#[repr(transparent)]
pub struct SocketHash(pub u32);

impl SocketHash {
    pub const NONE: Self = Self(0);

    #[inline]
    pub fn from_name(name: &str) -> Self {
        let h = hash_str_u32(name);
        Self(if h == 0 { 1 } else { h })
    }
}

/// Immutable generational 64-bit Entity handle (`[32b slot | 24b NonZero gen | 8b domain_partition]`, `TDD-004` §3.1).
///
/// Bits `0..32` encode the 32-bit slot `index`, bits `32..56` encode the 24-bit `NonZero` `generation`
/// (`1..=0x00FF_FFFF`), and bits `56..64` encode the full 8-bit `domain_partition` (`0..=255`:
/// `0` = Editor, `1` = Server dynamic, `2..=254` = `WorldCell` streaming, `255` = Client local),
/// reserving `u64::MAX` (`slot == u32::MAX, gen == 0x00FF_FFFF, partition == 255`) for [`Self::INVALID`].
/// All mutable entity flags (`FLAG16_*`) reside exclusively in [`EntityMeta`] inside CoW [`EntityMetaPage`]s.
#[derive(
    Copy,
    Clone,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    Hash,
    Debug,
    Default,
    bytemuck::Pod,
    bytemuck::Zeroable,
    Serialize,
    Deserialize,
)]
#[repr(transparent)]
pub struct EntityId(pub u64);

impl EntityId {
    /// Sentinel value representing no entity (uses `u64::MAX`, never allocated by `World::spawn`).
    pub const INVALID: EntityId = EntityId(u64::MAX);

    pub const FLAG_REPLICATED: u8 = FLAG_REPLICATED;
    pub const FLAG_PERSISTENT: u8 = FLAG_PERSISTENT;
    pub const FLAG_HUMAN_LOCKED: u8 = FLAG_HUMAN_LOCKED;
    pub const FLAG_UNREVIEWED: u8 = FLAG_UNREVIEWED;

    /// Pack `(index, generation, domain_partition)` into an immutable 64-bit `EntityId`.
    ///
    /// Note: `_flags` is accepted as an ignored compatibility parameter for untouched v1 callers;
    /// mutable flags are stored in [`EntityMeta`] rather than mutating the 64-bit handle.
    #[inline]
    pub const fn new(index: u32, generation: u32, partition: u8, _flags: u8) -> Self {
        Self::new_canonical(index, generation, partition)
    }

    /// Construct an immutable canonical v2.0 `EntityId` (`[32b slot | 24b NonZero gen | 8b domain_partition]`).
    #[inline]
    pub const fn new_canonical(index: u32, generation: u32, domain_partition: u8) -> Self {
        let idx = index as u64;
        let masked_gen = (generation as u64) & GEN_MASK;
        let gen_nz = if masked_gen == 0 { 1 } else { masked_gen };
        let gen_bits = gen_nz << GEN_SHIFT;
        let part_bits = ((domain_partition as u64) & PARTITION_MASK) << PARTITION_SHIFT;
        Self(idx | gen_bits | part_bits)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn index(self) -> u32 {
        (self.0 & INDEX_MASK) as u32
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        ((self.0 >> GEN_SHIFT) & GEN_MASK) as u32
    }

    #[inline]
    pub const fn partition(self) -> u8 {
        ((self.0 >> PARTITION_SHIFT) & PARTITION_MASK) as u8
    }

    #[inline]
    pub const fn domain_partition(self) -> u8 {
        self.partition()
    }

    /// Compatibility shim returning `0` (all mutable flags live in [`EntityMeta`] via `World::flags` / `World::flags_u16`).
    #[inline]
    pub const fn flags(self) -> u8 {
        0
    }

    /// Non-mutating compatibility shim returning `self` without corrupting `domain_partition`.
    #[inline]
    pub const fn with_flag(self, _flag: u8) -> Self {
        self
    }

    /// Non-mutating compatibility shim returning `self` without corrupting `domain_partition`.
    #[inline]
    pub const fn without_flag(self, _flag: u8) -> Self {
        self
    }

    /// Non-mutating compatibility shim returning `self` without corrupting `domain_partition`.
    #[inline]
    pub const fn with_flags_replaced(self, _flags: u8) -> Self {
        self
    }

    /// Compatibility shim returning `false` on bare handles (query `World::has_flag` for live [`EntityMeta`] flags).
    #[inline]
    pub const fn has_flag(self, _flag: u8) -> bool {
        false
    }

    /// Compatibility shim returning `false` on bare handles (query `World::is_human_locked`).
    #[inline]
    pub const fn is_human_locked(self) -> bool {
        false
    }

    /// Compatibility shim returning `false` on bare handles (query `World::is_unreviewed`).
    #[inline]
    pub const fn is_unreviewed(self) -> bool {
        false
    }

    /// Identity helper (`EntityId` is permanently canonical and immutable in v2.0).
    #[inline]
    pub const fn canonical(self) -> Self {
        self
    }

    /// Upgrades a legacy v1 `generation == 0` raw 64-bit entity handle (such as persisted IDs in
    /// `world/revisers/*.ron` or `.sag_cache/ledger.jsonl`) to its canonical v2.0 `generation = 1`
    /// [`EntityId`], while leaving `INVALID` and `generation >= 1` handles (with full 8-bit
    /// `domain_partition`) untouched.
    #[inline]
    pub const fn upgrade_legacy_v1_raw(raw: u64) -> Self {
        if raw == Self::INVALID.0 {
            return Self::INVALID;
        }
        let id = Self(raw);
        if id.generation() == 0 {
            let legacy_part = ((raw >> PARTITION_SHIFT) & 0x0F) as u8;
            Self::new_canonical(id.index(), 1, legacy_part)
        } else {
            id
        }
    }

    #[inline]
    pub const fn is_invalid(self) -> bool {
        self.0 == Self::INVALID.0
    }
}

impl fmt::Display for EntityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            write!(f, "Entity(INVALID)")
        } else {
            write!(
                f,
                "Entity(idx={}, gen={}, part={})",
                self.index(),
                self.generation(),
                self.partition()
            )
        }
    }
}

/// Dense per-slot metadata table entry for O(1) zero-hash entity lookup.
#[derive(Copy, Clone, Eq, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct EntityMeta {
    pub generation: u32,
    pub archetype_id: u32,
    pub chunk_idx: u32,
    pub row_idx: u16,
    /// Legacy 4-bit mirror (`flags_u16 as u8 & 0x0F`).
    pub flags: u8,
    pub alive: bool,
    /// Full v2.0 `u16` entity flags (`FLAG16_TRANSFORM_LOCKED`, `FLAG16_INSTANCE_LOCKED`, `FLAG16_DORMANT`, etc.).
    #[serde(default)]
    pub flags_u16: u16,
    /// Full 8-bit spatial/authority domain partition (`0` = Editor, `1` = Server dynamic, `2..254` = `WorldCell`, `255` = Client local).
    #[serde(default)]
    pub domain_partition: u8,
}

impl EntityMeta {
    /// Wrap-safe increment of the 24-bit generation counter (skipping 0 on wrap so live generations are `NonZero`).
    #[inline]
    pub fn bump_generation(&mut self) {
        let next = (self.generation.wrapping_add(1)) & (GEN_MASK as u32);
        self.generation = if next == 0 { 1 } else { next };
    }
}

/// Maximum representable 24-bit generation value (`0x00FF_FFFF`).
pub const MAX_GENERATION: u32 = GEN_MASK as u32;

/// 4,096-slot Copy-on-Write page of [`EntityMeta`] records (`TDD-004` §3.1).
#[derive(Clone)]
pub struct EntityMetaPage {
    pub slots: [EntityMeta; ENTITY_META_PAGE_SLOTS],
}

impl Default for EntityMetaPage {
    fn default() -> Self {
        Self {
            slots: [EntityMeta::default(); ENTITY_META_PAGE_SLOTS],
        }
    }
}

impl fmt::Debug for EntityMetaPage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EntityMetaPage")
            .field("slots", &ENTITY_META_PAGE_SLOTS)
            .finish()
    }
}

/// Paged Copy-on-Write entity metadata table (`O(pages)` snapshot/PIE fork instead of `O(entities)` `Vec` clone!).
#[derive(Clone, Debug, Default)]
pub struct EntityMetaTable {
    pages: Vec<Arc<EntityMetaPage>>,
    len: usize,
}

impl EntityMetaTable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    #[inline]
    pub fn pages(&self) -> &[Arc<EntityMetaPage>] {
        &self.pages
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<&EntityMeta> {
        if idx >= self.len {
            return None;
        }
        let page_idx = idx / ENTITY_META_PAGE_SLOTS;
        let slot_idx = idx % ENTITY_META_PAGE_SLOTS;
        self.pages.get(page_idx).map(|p| &p.slots[slot_idx])
    }

    #[inline]
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut EntityMeta> {
        if idx >= self.len {
            return None;
        }
        let page_idx = idx / ENTITY_META_PAGE_SLOTS;
        let slot_idx = idx % ENTITY_META_PAGE_SLOTS;
        let page_arc = self.pages.get_mut(page_idx)?;
        if Arc::get_mut(page_arc).is_none() {
            let _ = Arc::make_mut(page_arc);
        }
        Some(&mut Arc::get_mut(page_arc).unwrap().slots[slot_idx])
    }

    pub fn push(&mut self, meta: EntityMeta) -> u32 {
        let idx = self.len;
        let page_idx = idx / ENTITY_META_PAGE_SLOTS;
        let slot_idx = idx % ENTITY_META_PAGE_SLOTS;
        if page_idx >= self.pages.len() {
            self.pages.push(Arc::new(EntityMetaPage::default()));
        }
        let page = Arc::make_mut(&mut self.pages[page_idx]);
        page.slots[slot_idx] = meta;
        self.len += 1;
        idx as u32
    }

    /// Reserves `additional` slots in bulk so `spawn_batch` touches each page's `Arc` refcount once.
    pub fn reserve(&mut self, additional: usize) {
        let target_pages = self.len.saturating_add(additional).div_ceil(ENTITY_META_PAGE_SLOTS);
        if target_pages > self.pages.len() {
            self.pages.reserve(target_pages - self.pages.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_id_immutable_8bit_partition_and_compat_helpers() {
        for part in [0u8, 1, 15, 16, 128, 200, 254, 255] {
            let id = EntityId::new(
                0xDEAD_BEEF,
                0x00AB_CDEF,
                part,
                FLAG_REPLICATED | FLAG_HUMAN_LOCKED,
            );
            assert!(!id.is_invalid());
            assert_eq!(id.index(), 0xDEAD_BEEF);
            assert_eq!(id.generation(), 0x00AB_CDEF);
            assert_eq!(id.partition(), part);
            assert_eq!(id.domain_partition(), part);
            assert_eq!(id.flags(), 0);

            // Compatibility helpers never mutate bits or corrupt upper partition nibble `16..=255`!
            let marked = id.with_flag(FLAG_UNREVIEWED);
            assert_eq!(marked, id);
            assert_eq!(marked.partition(), part);

            let unlocked = marked.without_flag(FLAG_HUMAN_LOCKED);
            assert_eq!(unlocked, id);
            assert_eq!(unlocked.canonical(), id);
            assert_eq!(unlocked.with_flags_replaced(0x0F), id);
        }

        // Generation 0 is promoted to NonZero 1 on construction
        let zero_gen = EntityId::new_canonical(42, 0, 254);
        assert_eq!(zero_gen.index(), 42);
        assert_eq!(zero_gen.generation(), 1);
        assert_eq!(zero_gen.partition(), 254);
        assert!(EntityId::INVALID.is_invalid());
    }

    #[test]
    fn entity_id_truncates_overflow_generation_and_preserves_full_u8_partition() {
        let id = EntityId::new(7, 0xFFFF_FFFF, 0xFF, 0xFF);
        assert_eq!(id.index(), 7);
        assert_eq!(id.generation(), MAX_GENERATION);
        assert_eq!(id.partition(), 0xFF);
        assert_eq!(id.flags(), 0);
    }

    #[test]
    fn paged_entity_meta_cow_shares_clean_pages() {
        let mut table = EntityMetaTable::new();
        for i in 0..5000 {
            table.push(EntityMeta {
                generation: 1,
                chunk_idx: i,
                alive: true,
                ..Default::default()
            });
        }
        assert_eq!(table.page_count(), 2);

        let snap = table.clone();
        // Mutate slot 4500 (page 1) -> page 0 remains shared!
        table.get_mut(4500).unwrap().flags_u16 = FLAG16_TRANSFORM_LOCKED;
        assert!(Arc::ptr_eq(&table.pages[0], &snap.pages[0]));
        assert!(!Arc::ptr_eq(&table.pages[1], &snap.pages[1]));
        assert_eq!(snap.get(4500).unwrap().flags_u16, 0);
    }
}
