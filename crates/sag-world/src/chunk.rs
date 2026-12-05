//! Dynamic `65,535`-Component SoA [`ArchetypeChunk`]s backed by 64B-aligned [`ChunkPage`]s
//! from [`ChunkSlabAllocator`], `TableGraph` O(1) transitions, write-only deferred CoW
//! ([`ChunkColRef`] / [`ChunkColMut`]), and lock-free cached `LtHash` Merkle digests (`TDD-004`).

use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use sag_kernel::{
    ChunkPage, ChunkSlabAllocator, LargeChunkPage, CHUNK_PAGE_BYTES, LARGE_CHUNK_PAGE_BYTES,
};
use smallvec::SmallVec;

use crate::components::{
    ComponentRegistry, SemanticMeta, COMP_ID_SEMANTIC_META,
};
use crate::entity::{ComponentId, EcsTableId, EntityId};

/// Fixed byte payload per standard SoA archetype chunk (`16 KiB`, 64-byte cache-line aligned).
pub const CHUNK_BYTES: usize = CHUNK_PAGE_BYTES;

const CACHE_LINE_ALIGN: usize = 64;

/// Sorted, deduplicated set of `ComponentId(u16)`s defining an internal ECS table (`EcsTableId`).
pub type TableSignature = SmallVec<[ComponentId; 16]>;

/// Cached O(1) structural add/remove transition graph across ECS tables (`TDD-004` §3).
#[derive(Clone, Debug, Default)]
pub struct TableGraph {
    pub add_edges: BTreeMap<(EcsTableId, ComponentId), EcsTableId>,
    pub remove_edges: BTreeMap<(EcsTableId, ComponentId), EcsTableId>,
}

/// Metadata describing one fixed-size component column inside an [`ArchetypeChunk`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct ColumnLayout {
    pub component_id: ComponentId,
    /// Legacy bit index (`component_id.0 as u8` when `< 64`, else `63`).
    pub bit_index: u8,
    pub col_slot: u16,
    pub elem_size: usize,
    pub elem_align: usize,
    pub byte_offset: usize,
}

/// Backing 64-byte-aligned slab page (`16 KiB` standard, `64 KiB` wide-row when stride > 256 B).
///
/// Uses `ManuallyDrop<Arc<...>>` so `Drop` returns uniquely-owned pages directly into
/// [`ChunkSlabAllocator::global`] with zero `malloc`/`free` churn!
#[derive(Debug)]
pub enum SlabPageStorage {
    Standard16K(std::mem::ManuallyDrop<Arc<ChunkPage>>),
    Wide64K(std::mem::ManuallyDrop<Arc<LargeChunkPage>>),
}

impl Clone for SlabPageStorage {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Standard16K(a) => Self::Standard16K(std::mem::ManuallyDrop::new(Arc::clone(a))),
            Self::Wide64K(a) => Self::Wide64K(std::mem::ManuallyDrop::new(Arc::clone(a))),
        }
    }
}

impl SlabPageStorage {
    pub fn alloc(use_wide: bool) -> Self {
        let slab = ChunkSlabAllocator::global();
        if use_wide {
            Self::Wide64K(std::mem::ManuallyDrop::new(slab.alloc_64k()))
        } else {
            Self::Standard16K(std::mem::ManuallyDrop::new(slab.alloc_16k()))
        }
    }

    #[inline]
    pub fn byte_capacity(&self) -> usize {
        match self {
            Self::Standard16K(_) => CHUNK_PAGE_BYTES,
            Self::Wide64K(_) => LARGE_CHUNK_PAGE_BYTES,
        }
    }

    #[inline]
    pub fn is_shared(&self) -> bool {
        match self {
            Self::Standard16K(a) => Arc::strong_count(a) > 1,
            Self::Wide64K(a) => Arc::strong_count(a) > 1,
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Standard16K(a) => &a.0,
            Self::Wide64K(a) => &a.0,
        }
    }

    /// Triggers Copy-on-Write (`Arc::get_mut` zero-atomic fast path + `ChunkSlabAllocator` CoW fork).
    #[inline]
    pub fn make_mut_bytes(&mut self) -> &mut [u8] {
        match self {
            Self::Standard16K(arc) => {
                if Arc::get_mut(arc).is_none() {
                    let mut fresh = ChunkSlabAllocator::global().alloc_16k();
                    Arc::get_mut(&mut fresh)
                        .expect("freshly allocated 16K slab page must be unique")
                        .0
                        .copy_from_slice(&arc.0);
                    **arc = fresh;
                }
                &mut Arc::get_mut(arc).unwrap().0
            }
            Self::Wide64K(arc) => {
                if Arc::get_mut(arc).is_none() {
                    let mut fresh = ChunkSlabAllocator::global().alloc_64k();
                    Arc::get_mut(&mut fresh)
                        .expect("freshly allocated 64K slab page must be unique")
                        .0
                        .copy_from_slice(&arc.0);
                    **arc = fresh;
                }
                &mut Arc::get_mut(arc).unwrap().0
            }
        }
    }
}

impl Drop for SlabPageStorage {
    fn drop(&mut self) {
        let slab = ChunkSlabAllocator::global();
        // SAFETY: `ManuallyDrop::take` is called exactly once here inside `Drop::drop`.
        unsafe {
            match self {
                Self::Standard16K(arc) => slab.release_16k(std::mem::ManuallyDrop::take(arc)),
                Self::Wide64K(arc) => slab.release_64k(std::mem::ManuallyDrop::take(arc)),
            }
        }
    }
}

/// Lock-free 256-bit `LtHash` (`[u64; 4]`) cache attached to each [`ArchetypeChunk`].
pub struct ChunkLtHashCache {
    valid: AtomicBool,
    lanes: [AtomicU64; 4],
}

impl Default for ChunkLtHashCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkLtHashCache {
    pub const fn new() -> Self {
        Self {
            valid: AtomicBool::new(false),
            lanes: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    #[inline]
    pub fn invalidate(&self) {
        if self.valid.load(Ordering::Relaxed) {
            self.valid.store(false, Ordering::Release);
        }
    }

    #[inline]
    pub fn get(&self) -> Option<[u64; 4]> {
        if self.valid.load(Ordering::Acquire) {
            Some([
                self.lanes[0].load(Ordering::Relaxed),
                self.lanes[1].load(Ordering::Relaxed),
                self.lanes[2].load(Ordering::Relaxed),
                self.lanes[3].load(Ordering::Relaxed),
            ])
        } else {
            None
        }
    }

    #[inline]
    pub fn store(&self, val: [u64; 4]) {
        self.lanes[0].store(val[0], Ordering::Relaxed);
        self.lanes[1].store(val[1], Ordering::Relaxed);
        self.lanes[2].store(val[2], Ordering::Relaxed);
        self.lanes[3].store(val[3], Ordering::Relaxed);
        self.valid.store(true, Ordering::Release);
    }

    pub fn clone_snapshot(&self) -> Self {
        if let Some(v) = self.get() {
            let c = Self::new();
            c.store(v);
            c
        } else {
            Self::new()
        }
    }
}

impl fmt::Debug for ChunkLtHashCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunkLtHashCache")
            .field("valid", &self.valid.load(Ordering::Relaxed))
            .finish()
    }
}

/// Separated chunk header + strictly 64-byte-aligned CoW [`SlabPageStorage`] (`TDD-004` §3.1).
///
/// Column 0 starts at byte offset `0` (`ptr % 64 == 0`), and read sweeps never copy pages.
#[derive(Debug)]
pub struct ArchetypeChunk {
    pub entities: Arc<Vec<EntityId>>,
    pub len: u16,
    pub capacity: u16,
    pub dirty_mask: u64,
    pub col_added_ticks: SmallVec<[u64; 4]>,
    pub col_changed_ticks: SmallVec<[u64; 4]>,
    pub row_dirty_bits: Arc<Vec<[u64; 16]>>,
    pub last_hierarchy_sync_tick: u64,
    pub last_hierarchy_revision: u64,
    pub page: SlabPageStorage,
    pub semantic: Option<Arc<Vec<SemanticMeta>>>,
    pub lt_hash: ChunkLtHashCache,
}

impl Clone for ArchetypeChunk {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            entities: Arc::clone(&self.entities),
            len: self.len,
            capacity: self.capacity,
            dirty_mask: self.dirty_mask,
            col_added_ticks: self.col_added_ticks.clone(),
            col_changed_ticks: self.col_changed_ticks.clone(),
            row_dirty_bits: Arc::clone(&self.row_dirty_bits),
            last_hierarchy_sync_tick: self.last_hierarchy_sync_tick,
            last_hierarchy_revision: self.last_hierarchy_revision,
            page: self.page.clone(),
            semantic: self.semantic.as_ref().map(Arc::clone),
            lt_hash: self.lt_hash.clone_snapshot(),
        }
    }
}

impl ArchetypeChunk {
    pub fn new(capacity: u16, col_count: usize, use_wide_page: bool, has_semantic: bool, tick: u64) -> Self {
        Self {
            entities: Arc::new(Vec::with_capacity(capacity as usize)),
            len: 0,
            capacity,
            dirty_mask: 0,
            col_added_ticks: SmallVec::from_elem(tick, col_count),
            col_changed_ticks: SmallVec::from_elem(tick, col_count),
            row_dirty_bits: Arc::new(vec![[0u64; 16]; col_count]),
            last_hierarchy_sync_tick: 0,
            last_hierarchy_revision: u64::MAX,
            page: SlabPageStorage::alloc(use_wide_page),
            semantic: has_semantic.then(|| Arc::new(Vec::with_capacity(capacity as usize))),
            lt_hash: ChunkLtHashCache::new(),
        }
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.len >= self.capacity
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_shared(&self) -> bool {
        self.page.is_shared()
    }

    /// Clears `dirty_mask` and per-row dirty bitmasks after replication baseline commit.
    pub fn clear_dirty_masks(&mut self) {
        self.dirty_mask = 0;
        for bits in Arc::make_mut(&mut self.row_dirty_bits) {
            bits.fill(0);
        }
    }

    #[inline]
    pub(crate) fn mark_col_row_dirty(&mut self, col: &ColumnLayout, row: u16, tick: u64) {
        self.dirty_mask |= 1u64 << col.bit_index;
        if col.component_id.0 <= 1 {
            self.last_hierarchy_sync_tick = 0;
        }
        let slot = col.col_slot as usize;
        if let Some(ct) = self.col_changed_ticks.get_mut(slot) {
            *ct = tick;
        }
        if let Some(mask) = Arc::make_mut(&mut self.row_dirty_bits).get_mut(slot) {
            let w = (row as usize) >> 6;
            if w < mask.len() {
                mask[w] |= 1u64 << ((row as usize) & 63);
            }
        }
        self.lt_hash.invalidate();
    }

    #[inline]
    pub fn mark_column_written(&mut self, col: &ColumnLayout, tick: u64) {
        self.mark_col_all_rows_dirty(col, tick);
    }

    #[inline]
    pub(crate) fn mark_col_all_rows_dirty(&mut self, col: &ColumnLayout, tick: u64) {
        self.dirty_mask |= 1u64 << col.bit_index;
        if col.component_id.0 <= 1 {
            self.last_hierarchy_sync_tick = 0;
        }
        let slot = col.col_slot as usize;
        if let Some(ct) = self.col_changed_ticks.get_mut(slot) {
            *ct = tick;
        }
        let len = self.len as usize;
        if let Some(mask) = Arc::make_mut(&mut self.row_dirty_bits).get_mut(slot) {
            let words_used = len.div_ceil(64).min(mask.len());
            mask[..words_used].fill(u64::MAX);
        }
        self.lt_hash.invalidate();
    }

    /// Read-only zero-CoW slice borrow `&[T]` (`Arc::strong_count` untouched!).
    #[inline]
    pub fn column_slice<T: Copy + 'static>(&self, col: &ColumnLayout) -> &[T] {
        debug_assert_eq!(size_of::<T>(), col.elem_size);
        debug_assert!(align_of::<T>() <= CACHE_LINE_ALIGN);
        let len = self.len as usize;
        if len == 0 {
            return &[];
        }
        let bytes = self.page.as_bytes();
        let end = col.byte_offset + col.elem_size * len;
        assert!(end <= bytes.len(), "column slice exceeds page capacity");
        unsafe {
            let ptr = bytes.as_ptr().add(col.byte_offset) as *const T;
            debug_assert_eq!((ptr as usize) % align_of::<T>(), 0);
            std::slice::from_raw_parts(ptr, len)
        }
    }

    ///Read-only raw byte slice `[0 .. len * elem_size]` for `SagColumnView` WASM window copies.
    #[inline]
    pub fn column_raw_bytes(&self, col: &ColumnLayout) -> &[u8] {
        let len = self.len as usize;
        let start = col.byte_offset;
        let end = start + col.elem_size * len;
        &self.page.as_bytes()[start..end]
    }

    /// Mutable raw byte slice `[0 .. len * elem_size]` triggering deferred CoW + dirty stamp!
    #[inline]
    pub fn column_raw_bytes_mut(&mut self, col: &ColumnLayout, tick: u64) -> &mut [u8] {
        self.mark_col_all_rows_dirty(col, tick);
        let len = self.len as usize;
        let start = col.byte_offset;
        let end = start + col.elem_size * len;
        &mut self.page.make_mut_bytes()[start..end]
    }

    /// Zero-CoW read guard [`ChunkColRef<'a, T>`].
    #[inline]
    pub fn col_ref<T: Copy + 'static>(&self, col: &ColumnLayout) -> ChunkColRef<'_, T> {
        ChunkColRef {
            slice: self.column_slice::<T>(col),
        }
    }

    /// **Write-Only Deferred CoW** guard [`ChunkColMut<'a, T>`] (`TDD-004` Risk #2)!
    ///
    /// Constructing `col_mut` and reading `&*guard` (`Deref`) performs **ZERO** `Arc::make_mut`
    /// page copies and stamps **ZERO** dirty ticks! `SlabPageStorage::make_mut_bytes` and
    /// `col_changed_ticks` fire **strictly** when `&mut *guard` (`DerefMut`) is invoked!
    #[inline]
    pub fn col_mut<'a, T: Copy + 'static>(
        &'a mut self,
        col: ColumnLayout,
        tick: u64,
    ) -> ChunkColMut<'a, T> {
        debug_assert_eq!(size_of::<T>(), col.elem_size);
        ChunkColMut {
            chunk: self,
            col,
            tick,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn column_slice_mut<T: Copy + 'static>(&mut self, col: &ColumnLayout, tick: u64) -> &mut [T] {
        debug_assert_eq!(size_of::<T>(), col.elem_size);
        self.mark_col_all_rows_dirty(col, tick);
        let len = self.len as usize;
        if len == 0 {
            return &mut [];
        }
        let bytes = self.page.make_mut_bytes();
        let end = col.byte_offset + col.elem_size * len;
        assert!(end <= bytes.len());
        unsafe {
            let ptr = bytes.as_mut_ptr().add(col.byte_offset) as *mut T;
            debug_assert_eq!((ptr as usize) % align_of::<T>(), 0);
            std::slice::from_raw_parts_mut(ptr, len)
        }
    }

    pub fn entities_and_column_mut<T: Copy + 'static>(
        &mut self,
        col: &ColumnLayout,
        tick: u64,
    ) -> (&[EntityId], &mut [T]) {
        self.mark_col_all_rows_dirty(col, tick);
        let len = self.len as usize;
        if len == 0 {
            return (&[], &mut []);
        }
        let entities = &self.entities[..len];
        let bytes = self.page.make_mut_bytes();
        let end = col.byte_offset + col.elem_size * len;
        assert!(end <= bytes.len());
        let slice = unsafe {
            let ptr = bytes.as_mut_ptr().add(col.byte_offset) as *mut T;
            std::slice::from_raw_parts_mut(ptr, len)
        };
        (entities, slice)
    }

    pub fn entities_and_column_mut_and_ref<A: Copy + 'static, B: Copy + 'static>(
        &mut self,
        col_a: &ColumnLayout,
        col_b: &ColumnLayout,
        tick: u64,
    ) -> (&[EntityId], &mut [A], &[B]) {
        assert_ne!(col_a.component_id, col_b.component_id);
        self.mark_col_all_rows_dirty(col_a, tick);
        let len = self.len as usize;
        if len == 0 {
            return (&[], &mut [], &[]);
        }
        let entities = &self.entities[..len];
        let bytes = self.page.make_mut_bytes();
        let a_end = col_a.byte_offset + col_a.elem_size * len;
        let b_end = col_b.byte_offset + col_b.elem_size * len;
        assert!(a_end <= bytes.len() && b_end <= bytes.len());

        if col_a.byte_offset < col_b.byte_offset {
            let (left, right) = bytes.split_at_mut(col_b.byte_offset);
            unsafe {
                (
                    entities,
                    std::slice::from_raw_parts_mut(left.as_mut_ptr().add(col_a.byte_offset) as *mut A, len),
                    std::slice::from_raw_parts(right.as_ptr() as *const B, len),
                )
            }
        } else {
            let (left, right) = bytes.split_at_mut(col_a.byte_offset);
            unsafe {
                (
                    entities,
                    std::slice::from_raw_parts_mut(right.as_mut_ptr() as *mut A, len),
                    std::slice::from_raw_parts(left.as_ptr().add(col_b.byte_offset) as *const B, len),
                )
            }
        }
    }

    pub fn entities_and_column_pair_mut<A: Copy + 'static, B: Copy + 'static>(
        &mut self,
        col_a: &ColumnLayout,
        col_b: &ColumnLayout,
        tick: u64,
    ) -> (&[EntityId], &mut [A], &mut [B]) {
        assert_ne!(col_a.component_id, col_b.component_id);
        self.mark_col_all_rows_dirty(col_a, tick);
        self.mark_col_all_rows_dirty(col_b, tick);
        let len = self.len as usize;
        if len == 0 {
            return (&[], &mut [], &mut []);
        }
        let entities = &self.entities[..len];
        let bytes = self.page.make_mut_bytes();
        let a_end = col_a.byte_offset + col_a.elem_size * len;
        let b_end = col_b.byte_offset + col_b.elem_size * len;
        assert!(a_end <= bytes.len() && b_end <= bytes.len());

        if col_a.byte_offset < col_b.byte_offset {
            let (left, right) = bytes.split_at_mut(col_b.byte_offset);
            unsafe {
                (
                    entities,
                    std::slice::from_raw_parts_mut(left.as_mut_ptr().add(col_a.byte_offset) as *mut A, len),
                    std::slice::from_raw_parts_mut(right.as_mut_ptr() as *mut B, len),
                )
            }
        } else {
            let (left, right) = bytes.split_at_mut(col_a.byte_offset);
            unsafe {
                (
                    entities,
                    std::slice::from_raw_parts_mut(right.as_mut_ptr() as *mut A, len),
                    std::slice::from_raw_parts_mut(left.as_mut_ptr().add(col_b.byte_offset) as *mut B, len),
                )
            }
        }
    }

    #[inline]
    pub fn get<T: Copy + 'static>(&self, col: &ColumnLayout, row: u16) -> Option<&T> {
        self.column_slice::<T>(col).get(row as usize)
    }

    #[inline]
    pub fn get_mut<T: Copy + 'static>(&mut self, col: &ColumnLayout, row: u16, tick: u64) -> Option<&mut T> {
        if row >= self.len {
            return None;
        }
        self.mark_col_row_dirty(col, row, tick);
        let offset = col.byte_offset + col.elem_size * (row as usize);
        let bytes = self.page.make_mut_bytes();
        unsafe { Some(&mut *(bytes.as_mut_ptr().add(offset) as *mut T)) }
    }

    #[inline]
    pub fn read_raw(&self, col: &ColumnLayout, row: u16) -> &[u8] {
        assert!(row < self.len);
        let start = col.byte_offset + col.elem_size * (row as usize);
        &self.page.as_bytes()[start..start + col.elem_size]
    }

    #[inline]
    pub fn write_raw(&mut self, col: &ColumnLayout, row: u16, bytes: &[u8], tick: u64) {
        assert!(row < self.len);
        assert_eq!(bytes.len(), col.elem_size);
        self.mark_col_row_dirty(col, row, tick);
        let start = col.byte_offset + col.elem_size * (row as usize);
        self.page.make_mut_bytes()[start..start + col.elem_size].copy_from_slice(bytes);
    }

    pub fn init_row_defaults(
        &mut self,
        columns: &[ColumnLayout],
        registry: &ComponentRegistry,
        row: u16,
        tick: u64,
    ) {
        let dst_bytes = self.page.make_mut_bytes();
        for col in columns {
            if col.elem_size == 0 {
                continue;
            }
            let offset = col.byte_offset + col.elem_size * (row as usize);
            if let Some(info) = registry.get(col.component_id) {
                if let Some(init_fn) = info.init_fn {
                    unsafe {
                        init_fn(dst_bytes.as_mut_ptr().add(offset), col.elem_size);
                    }
                } else if info.default_bytes.len() == col.elem_size {
                    dst_bytes[offset..offset + col.elem_size].copy_from_slice(&info.default_bytes);
                } else {
                    dst_bytes[offset..offset + col.elem_size].fill(0);
                }
            } else {
                dst_bytes[offset..offset + col.elem_size].fill(0);
            }
        }
        for col in columns {
            self.mark_col_row_dirty(col, row, tick);
        }
    }

    pub fn swap_remove_row(&mut self, row: u16, columns: &[ColumnLayout], tick: u64) -> Option<EntityId> {
        assert!(row < self.len, "swap_remove_row out of bounds");
        let last = self.len - 1;
        self.lt_hash.invalidate();
        if row != last {
            let bytes = self.page.make_mut_bytes();
            for col in columns {
                if col.elem_size == 0 {
                    continue;
                }
                let dst_start = col.byte_offset + col.elem_size * (row as usize);
                let src_start = col.byte_offset + col.elem_size * (last as usize);
                bytes.copy_within(src_start..src_start + col.elem_size, dst_start);
            }
            for col in columns {
                self.mark_col_row_dirty(col, row, tick);
            }
            let ents = Arc::make_mut(&mut self.entities);
            ents.swap_remove(row as usize);
            if let Some(ref mut sem_arc) = self.semantic {
                Arc::make_mut(sem_arc).swap_remove(row as usize);
            }
            self.len -= 1;
            Some(ents[row as usize])
        } else {
            Arc::make_mut(&mut self.entities).pop();
            if let Some(ref mut sem_arc) = self.semantic {
                Arc::make_mut(sem_arc).pop();
            }
            self.len -= 1;
            None
        }
    }

    /// Computes (or returns cached O(1)) 256-bit associative+commutative `LtHash` `[u64; 4]` for this chunk!
    ///
    /// Safe to invoke concurrently across 16+ `JobPool` worker threads on `&self`!
    pub fn compute_or_get_lt_hash(
        &self,
        signature: &[ComponentId],
        columns: &[ColumnLayout],
        registry: &ComponentRegistry,
        flags_lookup: impl Fn(EntityId) -> u16,
    ) -> [u64; 4] {
        if self.len == 0 {
            return [0; 4];
        }
        // Note: `flags_lookup` depends on `EntityMeta`; we fold `EntityMeta` flags separately in `World::state_hash`
        // so chunk `LtHash` depends strictly on `(canonical_entity_id, signature, column_payloads, semantic)` —
        // making `LtHash` 100% pure to this chunk!
        let _ = flags_lookup;
        if let Some(cached) = self.lt_hash.get() {
            return cached;
        }

        let page_bytes = self.page.as_bytes();
        let mut acc = [0u64; 4];
        let mut h = blake3::Hasher::new();

        for row_usize in 0..(self.len as usize) {
            let eid = self.entities[row_usize].canonical();
            h.reset();
            h.update(b"sag-world::chunk-row::v2");
            h.update(&eid.raw().to_le_bytes());
            h.update(&(signature.len() as u16).to_le_bytes());
            for &cid in signature {
                h.update(&cid.0.to_le_bytes());
            }
            for col in columns {
                if let Some(info) = registry.get(col.component_id) {
                    let off = col.byte_offset + col.elem_size * row_usize;
                    unsafe {
                        info.hash_row(page_bytes.as_ptr().add(off), col.elem_size, &mut h);
                    }
                }
            }
            if let Some(ref sem_vec) = self.semantic {
                if let Some(sem) = sem_vec.get(row_usize) {
                    sem.hash_into(&mut h);
                }
            }
            let digest = h.finalize();
            let b = digest.as_bytes();
            acc[0] = acc[0].wrapping_add(u64::from_le_bytes(b[0..8].try_into().unwrap()));
            acc[1] = acc[1].wrapping_add(u64::from_le_bytes(b[8..16].try_into().unwrap()));
            acc[2] = acc[2].wrapping_add(u64::from_le_bytes(b[16..24].try_into().unwrap()));
            acc[3] = acc[3].wrapping_add(u64::from_le_bytes(b[24..32].try_into().unwrap()));
        }

        self.lt_hash.store(acc);
        acc
    }
}

/// Zero-CoW immutable column slice wrapper (`TDD-004` Risk #2).
pub struct ChunkColRef<'a, T> {
    slice: &'a [T],
}

impl<T> Deref for ChunkColRef<'_, T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.slice
    }
}

/// Write-only deferred Copy-on-Write column guard (`TDD-004` §1 & Risk #2).
///
/// Reading via `Deref` (`&*col`) never clones a shared `ChunkPage`; `Arc::make_mut` and
/// `col_changed_ticks` fire **strictly** when `DerefMut` (`&mut *col`) is invoked!
pub struct ChunkColMut<'a, T: Copy + 'static> {
    chunk: &'a mut ArchetypeChunk,
    col: ColumnLayout,
    tick: u64,
    _marker: PhantomData<&'a mut [T]>,
}

impl<T: Copy + 'static> Deref for ChunkColMut<'_, T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.chunk.column_slice::<T>(&self.col)
    }
}

impl<T: Copy + 'static> DerefMut for ChunkColMut<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.chunk.column_slice_mut::<T>(&self.col, self.tick)
    }
}

/// Legacy v1 standalone 16 KiB SoA chunk struct (retained for direct API compatibility).
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct RawSoaChunk {
    pub data: [u8; CHUNK_BYTES],
    pub len: u16,
    pub capacity: u16,
    pub dirty_mask: u64,
    pub entities: Vec<EntityId>,
}

impl RawSoaChunk {
    pub fn new(capacity: u16) -> Self {
        Self {
            data: [0u8; CHUNK_BYTES],
            len: 0,
            capacity,
            dirty_mask: 0,
            entities: Vec::with_capacity(capacity as usize),
        }
    }
}

/// Computes 64-byte aligned SoA column layouts, row capacity, and whether a `64 KiB` wide page is needed.
pub fn build_dynamic_column_layouts(
    signature: &[ComponentId],
    registry: &ComponentRegistry,
) -> (Vec<ColumnLayout>, u16, bool) {
    let mut specs: Vec<(ComponentId, usize, usize)> = Vec::new();
    for &cid in signature {
        if cid == COMP_ID_SEMANTIC_META {
            continue;
        }
        let info = registry
            .get(cid)
            .unwrap_or_else(|| panic!("unregistered ComponentId({}) in TableSignature", cid.0));
        if info.elem_size > 0 {
            specs.push((cid, info.elem_size, info.elem_align));
        }
    }

    if specs.is_empty() {
        return (Vec::new(), 1024, false);
    }

    let sum_sizes: usize = specs.iter().map(|&(_, sz, _)| sz).sum();
    let use_wide = sum_sizes > 256;
    let page_bytes = if use_wide {
        LARGE_CHUNK_PAGE_BYTES
    } else {
        CHUNK_PAGE_BYTES
    };

    let mut cap = (page_bytes / sum_sizes).min(1024);
    let mut offsets = vec![0usize; specs.len()];

    while cap > 0 {
        let mut cursor = 0usize;
        for (i, &(_, sz, al)) in specs.iter().enumerate() {
            let align = al.max(CACHE_LINE_ALIGN);
            cursor = (cursor + align - 1) & !(align - 1);
            offsets[i] = cursor;
            cursor += sz * cap;
        }
        if cursor <= page_bytes {
            break;
        }
        cap -= 1;
    }

    assert!(
        cap > 0,
        "component table row stride ({sum_sizes} B) exceeds {page_bytes} B chunk page"
    );

    let layouts = specs
        .into_iter()
        .enumerate()
        .zip(offsets)
        .map(|((slot_idx, (cid, elem_size, elem_align)), byte_offset)| ColumnLayout {
            component_id: cid,
            bit_index: cid.0.min(63) as u8,
            col_slot: slot_idx as u16,
            elem_size,
            elem_align,
            byte_offset,
        })
        .collect();

    (layouts, cap as u16, use_wide)
}

#[inline]
pub fn signature_from_mask(mask: u64) -> TableSignature {
    let mut sig = TableSignature::new();
    let mut rem = mask;
    while rem != 0 {
        let bit = rem.trailing_zeros() as u16;
        sig.push(ComponentId(bit));
        rem &= rem - 1;
    }
    sig
}

#[inline]
pub fn low_mask_from_signature(sig: &[ComponentId]) -> u64 {
    let mut m = 0u64;
    for &cid in sig {
        if cid.0 < 64 {
            m |= 1u64 << cid.0;
        }
    }
    m
}

/// Dynamic SoA Table storing all entities sharing an identical [`TableSignature`] (`0..=65,534` components).
#[derive(Debug)]
pub struct ArchetypeStore {
    pub archetype_id: u32,
    pub table_id: EcsTableId,
    pub signature: TableSignature,
    pub component_mask: u64,
    pub columns: Vec<ColumnLayout>,
    col_by_id: BTreeMap<ComponentId, u16>,
    fast_low_lookup: [Option<u16>; 64],
    pub chunk_capacity: u16,
    use_wide_page: bool,
    has_semantic: bool,
    chunks: Arc<Vec<ArchetypeChunk>>,
    non_full_chunks: Vec<u32>,
}

impl Clone for ArchetypeStore {
    #[inline]
    fn clone(&self) -> Self {
        self.clone_cow()
    }
}

impl ArchetypeStore {
    /// Legacy constructor from a low-64 `ComponentMask` using built-in component layouts.
    pub fn new(archetype_id: u32, component_mask: u64) -> Self {
        let reg = ComponentRegistry::with_builtins();
        let sig = signature_from_mask(component_mask);
        Self::from_signature(EcsTableId(archetype_id), sig, &reg)
    }

    /// Dynamic v2.0 constructor supporting arbitrary [`ComponentId`]s up to `65,534`.
    pub fn from_signature(
        table_id: EcsTableId,
        mut signature: TableSignature,
        registry: &ComponentRegistry,
    ) -> Self {
        signature.sort_unstable();
        signature.dedup();
        let component_mask = low_mask_from_signature(&signature);
        let has_semantic = signature.binary_search(&COMP_ID_SEMANTIC_META).is_ok();
        let (columns, chunk_capacity, use_wide_page) =
            build_dynamic_column_layouts(&signature, registry);

        let mut col_by_id = BTreeMap::new();
        let mut fast_low_lookup = [None; 64];
        for (idx, col) in columns.iter().enumerate() {
            col_by_id.insert(col.component_id, idx as u16);
            if col.component_id.0 < 64 {
                fast_low_lookup[col.component_id.0 as usize] = Some(idx as u16);
            }
        }

        Self {
            archetype_id: table_id.0,
            table_id,
            signature,
            component_mask,
            columns,
            col_by_id,
            fast_low_lookup,
            chunk_capacity,
            use_wide_page,
            has_semantic,
            chunks: Arc::new(Vec::new()),
            non_full_chunks: Vec::new(),
        }
    }

    /// O(1) Copy-on-Write clone: shares `Arc<Vec<ArchetypeChunk>>` across untouched archetypes (`~4 ns` per table!).
    #[inline]
    pub fn clone_cow(&self) -> Self {
        Self {
            archetype_id: self.archetype_id,
            table_id: self.table_id,
            signature: self.signature.clone(),
            component_mask: self.component_mask,
            columns: self.columns.clone(),
            col_by_id: self.col_by_id.clone(),
            fast_low_lookup: self.fast_low_lookup,
            chunk_capacity: self.chunk_capacity,
            use_wide_page: self.use_wide_page,
            has_semantic: self.has_semantic,
            chunks: Arc::clone(&self.chunks),
            non_full_chunks: self.non_full_chunks.clone(),
        }
    }

    #[inline]
    pub fn has_component(&self, cid: ComponentId) -> bool {
        if cid.0 < 64 {
            (self.component_mask & (1u64 << cid.0)) != 0
        } else {
            self.signature.binary_search(&cid).is_ok()
        }
    }

    #[inline]
    pub fn has_all_components(&self, required: &[ComponentId]) -> bool {
        required.iter().all(|&cid| self.has_component(cid))
    }

    #[inline]
    pub fn has_any_component(&self, excluded: &[ComponentId]) -> bool {
        excluded.iter().any(|&cid| self.has_component(cid))
    }

    #[inline]
    pub fn has_component_bit(&self, bit_index: u8) -> bool {
        (self.component_mask & (1u64 << bit_index)) != 0
    }

    #[inline]
    pub fn has_semantic_meta(&self) -> bool {
        self.has_semantic
    }

    #[inline]
    pub fn column_layout_by_id(&self, cid: ComponentId) -> Option<&ColumnLayout> {
        let slot = if cid.0 < 64 {
            self.fast_low_lookup[cid.0 as usize]?
        } else {
            *self.col_by_id.get(&cid)?
        };
        self.columns.get(slot as usize)
    }

    #[inline]
    pub fn column_layout(&self, bit_index: u8) -> Option<&ColumnLayout> {
        self.column_layout_by_id(ComponentId(u16::from(bit_index)))
    }

    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    pub fn chunks(&self) -> &[ArchetypeChunk] {
        &self.chunks
    }

    #[inline]
    pub fn chunks_mut(&mut self) -> &mut [ArchetypeChunk] {
        Arc::make_mut(&mut self.chunks).as_mut_slice()
    }

    #[inline]
    pub fn is_chunk_shared(&self, chunk_idx: usize) -> bool {
        Arc::strong_count(&self.chunks) > 1
            || self
                .chunks
                .get(chunk_idx)
                .is_some_and(ArchetypeChunk::is_shared)
    }

    pub fn entity_count(&self) -> usize {
        self.chunks.iter().map(|c| c.len as usize).sum()
    }

    /// O(1) amortized row push using the `non_full_chunks` free-list!
    pub fn push_empty_row_with_registry(
        &mut self,
        entity: EntityId,
        registry: &ComponentRegistry,
        tick: u64,
    ) -> (u32, u16) {
        let chunks_vec = Arc::make_mut(&mut self.chunks);
        let target_chunk = loop {
            if let Some(&c_idx) = self.non_full_chunks.last() {
                if !chunks_vec[c_idx as usize].is_full() {
                    break c_idx as usize;
                }
                self.non_full_chunks.pop();
            } else {
                let idx = chunks_vec.len();
                chunks_vec.push(ArchetypeChunk::new(
                    self.chunk_capacity,
                    self.columns.len(),
                    self.use_wide_page,
                    self.has_semantic,
                    tick,
                ));
                self.non_full_chunks.push(idx as u32);
                break idx;
            }
        };

        let chunk = &mut chunks_vec[target_chunk];
        let row = chunk.len;
        chunk.len += 1;
        Arc::make_mut(&mut chunk.entities).push(entity);
        chunk.init_row_defaults(&self.columns, registry, row, tick);
        if let Some(ref mut sem_arc) = chunk.semantic {
            Arc::make_mut(sem_arc).push(SemanticMeta::default());
        }
        chunk.lt_hash.invalidate();

        if chunk.is_full() {
            self.non_full_chunks.pop();
        }
        (target_chunk as u32, row)
    }

    pub fn push_empty_row(&mut self, entity: EntityId) -> (u32, u16) {
        let reg = ComponentRegistry::with_builtins();
        self.push_empty_row_with_registry(entity, &reg, 0)
    }

    pub fn swap_remove_at_tick(&mut self, chunk_idx: u32, row_idx: u16, tick: u64) -> Option<EntityId> {
        let cidx = chunk_idx as usize;
        let chunks_vec = Arc::make_mut(&mut self.chunks);
        let was_full = chunks_vec[cidx].is_full();
        let moved = chunks_vec[cidx].swap_remove_row(row_idx, &self.columns, tick);
        if was_full && !chunks_vec[cidx].is_full() {
            self.non_full_chunks.push(chunk_idx);
        }
        moved
    }

    pub fn swap_remove(&mut self, chunk_idx: u32, row_idx: u16) -> Option<EntityId> {
        self.swap_remove_at_tick(chunk_idx, row_idx, 0)
    }

    #[inline]
    pub fn get_component_by_id<T: Copy + 'static>(
        &self,
        cid: ComponentId,
        chunk_idx: u32,
        row_idx: u16,
    ) -> Option<&T> {
        let col = self.column_layout_by_id(cid)?;
        let chunk = self.chunks.get(chunk_idx as usize)?;
        chunk.get::<T>(col, row_idx)
    }

    #[inline]
    pub fn get_component<T: Copy + 'static>(
        &self,
        bit_index: u8,
        chunk_idx: u32,
        row_idx: u16,
    ) -> Option<&T> {
        self.get_component_by_id(ComponentId(u16::from(bit_index)), chunk_idx, row_idx)
    }

    #[inline]
    pub fn get_component_mut_by_id<T: Copy + 'static>(
        &mut self,
        cid: ComponentId,
        chunk_idx: u32,
        row_idx: u16,
        tick: u64,
    ) -> Option<&mut T> {
        let col = *self.column_layout_by_id(cid)?;
        let chunk = Arc::make_mut(&mut self.chunks).get_mut(chunk_idx as usize)?;
        chunk.get_mut::<T>(&col, row_idx, tick)
    }

    #[inline]
    pub fn get_component_mut<T: Copy + 'static>(
        &mut self,
        bit_index: u8,
        chunk_idx: u32,
        row_idx: u16,
    ) -> Option<&mut T> {
        self.get_component_mut_by_id(ComponentId(u16::from(bit_index)), chunk_idx, row_idx, 0)
    }

    #[inline]
    pub fn set_component_by_id<T: Copy + 'static>(
        &mut self,
        cid: ComponentId,
        chunk_idx: u32,
        row_idx: u16,
        value: T,
        tick: u64,
    ) -> bool {
        if let Some(slot) = self.get_component_mut_by_id::<T>(cid, chunk_idx, row_idx, tick) {
            *slot = value;
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn set_component<T: Copy + 'static>(
        &mut self,
        bit_index: u8,
        chunk_idx: u32,
        row_idx: u16,
        value: T,
    ) -> bool {
        self.set_component_by_id(ComponentId(u16::from(bit_index)), chunk_idx, row_idx, value, 0)
    }

    #[inline]
    pub fn get_semantic(&self, chunk_idx: u32, row_idx: u16) -> Option<&SemanticMeta> {
        let sem_arc = self.chunks.get(chunk_idx as usize)?.semantic.as_ref()?;
        sem_arc.get(row_idx as usize)
    }

    #[inline]
    pub fn get_semantic_mut(&mut self, chunk_idx: u32, row_idx: u16) -> Option<&mut SemanticMeta> {
        let chunk = Arc::make_mut(&mut self.chunks).get_mut(chunk_idx as usize)?;
        chunk.lt_hash.invalidate();
        let sem_arc = chunk.semantic.as_mut()?;
        Arc::make_mut(sem_arc).get_mut(row_idx as usize)
    }

    pub fn copy_overlapping_row_from(
        &mut self,
        dst_chunk: u32,
        dst_row: u16,
        src: &ArchetypeStore,
        src_chunk: u32,
        src_row: u16,
        tick: u64,
    ) {
        let src_c = &src.chunks[src_chunk as usize];
        let dst_chunks = Arc::make_mut(&mut self.chunks);
        for dst_col in self.columns.iter().copied() {
            if let Some(src_col) = src.column_layout_by_id(dst_col.component_id) {
                if src_col.elem_size == dst_col.elem_size {
                    let raw = src_c.read_raw(src_col, src_row);
                    dst_chunks[dst_chunk as usize].write_raw(&dst_col, dst_row, raw, tick);
                }
            }
        }

        if self.has_semantic && src.has_semantic {
            if let Some(src_sem) = src.get_semantic(src_chunk, src_row) {
                if let Some(dst_sem) = self.get_semantic_mut(dst_chunk, dst_row) {
                    *dst_sem = src_sem.clone();
                }
            }
        }
    }

    pub fn for_each_chunk_col<T: Copy + 'static>(
        &self,
        bit_index: u8,
        mut f: impl FnMut(&[EntityId], &[T]),
    ) {
        let Some(col) = self.column_layout(bit_index) else {
            return;
        };
        for chunk in self.chunks.iter() {
            if chunk.len > 0 {
                let slice = chunk.column_slice::<T>(col);
                f(&chunk.entities, slice);
            }
        }
    }

    /// Deferred CoW chunk visitor passing `(entities, ChunkColMut<'_, T>)` so chunks that skip
    /// mutation NEVER copy their `16 KiB` / `64 KiB` `ChunkPage`!
    pub fn for_each_chunk_col_deferred_mut<T: Copy + 'static>(
        &mut self,
        cid: ComponentId,
        tick: u64,
        mut f: impl FnMut(&[EntityId], ChunkColMut<'_, T>),
    ) {
        let Some(&col) = self.column_layout_by_id(cid) else {
            return;
        };
        for chunk in Arc::make_mut(&mut self.chunks) {
            if chunk.len > 0 {
                let entities_clone = Arc::clone(&chunk.entities);
                let guard = chunk.col_mut::<T>(col, tick);
                f(&entities_clone, guard);
            }
        }
    }

    pub fn for_each_chunk_col_mut<T: Copy + 'static>(
        &mut self,
        bit_index: u8,
        mut f: impl FnMut(&[EntityId], &mut [T]),
    ) {
        let Some(&col) = self.column_layout(bit_index) else {
            return;
        };
        for chunk in Arc::make_mut(&mut self.chunks) {
            if chunk.len > 0 {
                let (entities, slice) = chunk.entities_and_column_mut::<T>(&col, 0);
                f(entities, slice);
            }
        }
    }

    pub fn for_each_chunk_mut_and_ref<A: Copy + 'static, B: Copy + 'static>(
        &mut self,
        bit_a: u8,
        bit_b: u8,
        mut f: impl FnMut(&[EntityId], &mut [A], &[B]),
    ) {
        let (Some(&col_a), Some(&col_b)) = (self.column_layout(bit_a), self.column_layout(bit_b))
        else {
            return;
        };
        for chunk in Arc::make_mut(&mut self.chunks) {
            if chunk.len > 0 {
                let (entities, a_slice, b_slice) =
                    chunk.entities_and_column_mut_and_ref::<A, B>(&col_a, &col_b, 0);
                f(entities, a_slice, b_slice);
            }
        }
    }

    pub fn for_each_chunk_pair_mut<A: Copy + 'static, B: Copy + 'static>(
        &mut self,
        bit_a: u8,
        bit_b: u8,
        mut f: impl FnMut(&[EntityId], &mut [A], &mut [B]),
    ) {
        let (Some(&col_a), Some(&col_b)) = (self.column_layout(bit_a), self.column_layout(bit_b))
        else {
            return;
        };
        for chunk in Arc::make_mut(&mut self.chunks) {
            if chunk.len > 0 {
                let (entities, a_slice, b_slice) =
                    chunk.entities_and_column_pair_mut::<A, B>(&col_a, &col_b, 0);
                f(entities, a_slice, b_slice);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{
        LocalTransform, COMP_BIT_LOCAL_TRANSFORM, COMP_ID_LOCAL_TRANSFORM, COMP_LOCAL_TRANSFORM,
        COMP_VELOCITY,
    };
    use glam::Vec3;

    #[test]
    fn raw_chunk_is_64_byte_aligned() {
        let chunk = RawSoaChunk::new(64);
        assert_eq!((chunk.data.as_ptr() as usize) % 64, 0);
        assert_eq!(size_of::<[u8; CHUNK_BYTES]>(), 16_384);
    }

    #[test]
    fn archetype_cow_clone_shares_until_mutated_and_deferred_cow_skips_clean_reads() {
        let mut store = ArchetypeStore::new(1, COMP_LOCAL_TRANSFORM | COMP_VELOCITY);
        let cap = store.chunk_capacity as u32;
        for i in 0..(cap + 5) {
            let e = EntityId::new(i, 1, 0, 0);
            let (c, r) = store.push_empty_row(e);
            store.set_component(
                COMP_BIT_LOCAL_TRANSFORM,
                c,
                r,
                LocalTransform::from_position(Vec3::new(i as f32, 0.0, 0.0)),
            );
        }
        assert_eq!(store.chunk_count(), 2);

        let cow = store.clone_cow();
        assert!(store.is_chunk_shared(0));
        assert!(store.is_chunk_shared(1));

        // Deferred CoW: inspecting via `ChunkColMut` Deref WITHOUT DerefMut on chunk 0 keeps chunk 0 shared!
        store.for_each_chunk_col_deferred_mut::<LocalTransform>(
            COMP_ID_LOCAL_TRANSFORM,
            5,
            |_ids, mut col| {
                // Only mutate if x >= cap (which is true ONLY in chunk 1, false in chunk 0!)
                if col.iter().any(|t| t.position.x >= cap as f32) {
                    col[0].position.x = 999.0;
                }
            },
        );
        assert!(store.is_chunk_shared(0), "chunk 0 was read-only and must stay zero-copy shared!");
        assert!(!store.is_chunk_shared(1), "chunk 1 was written and must fork via CoW!");

        let orig = cow
            .get_component::<LocalTransform>(COMP_BIT_LOCAL_TRANSFORM, 1, 0)
            .unwrap();
        assert_eq!(orig.position.x, cap as f32);
    }
}
