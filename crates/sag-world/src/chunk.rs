use crate::components::{
    DashState, GlobalTransform, Health, LocalTransform, PhysicsBody, PlayerControlled,
    SemanticMeta, Velocity, COMP_BIT_DASH_STATE, COMP_BIT_GLOBAL_TRANSFORM, COMP_BIT_HEALTH,
    COMP_BIT_LOCAL_TRANSFORM, COMP_BIT_PHYSICS_BODY, COMP_BIT_PLAYER_CONTROLLED,
    COMP_BIT_SEMANTIC_META, COMP_BIT_VELOCITY, COMP_SEMANTIC_META,
};
use crate::entity::EntityId;
use std::mem::{align_of, size_of};
use std::sync::Arc;

/// Fixed byte payload per SoA archetype chunk (16 KiB, 64-byte cache-line aligned).
pub const CHUNK_BYTES: usize = 16_384;

const CACHE_LINE_ALIGN: usize = 64;

/// Metadata describing one fixed-size `Copy` component column inside a `RawSoaChunk`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct ColumnLayout {
    pub bit_index: u8,
    pub elem_size: usize,
    pub elem_align: usize,
    pub byte_offset: usize,
}

/// 64-byte aligned, reference-counted 16 KiB Structure-of-Arrays chunk.
///
/// Wrapped in `Arc<RawSoaChunk>` inside [`ArchetypeStore`] so full-world snapshots perform
/// O(chunks) ref-count bumps and only copy mutated chunks lazily via `Arc::make_mut`.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct RawSoaChunk {
    /// 64-byte aligned byte storage holding SoA component columns.
    /// Placed first in `#[repr(C, align(64))]` to guarantee 64-byte alignment of `data.as_ptr()`.
    pub data: [u8; CHUNK_BYTES],
    /// Number of active entities currently stored in this chunk (`<= capacity`).
    pub len: u16,
    /// Maximum number of entities that fit in this chunk for the archetype's column layout.
    pub capacity: u16,
    /// Bitmask of columns written since last clear (for replication & change-ledger).
    pub dirty_mask: u64,
    /// Canonical `EntityId` for each active row `[0..len]`.
    pub entities: Vec<EntityId>,
}

impl RawSoaChunk {
    /// Allocate an empty chunk with the given entity row capacity.
    pub fn new(capacity: u16) -> Self {
        Self {
            data: [0u8; CHUNK_BYTES],
            len: 0,
            capacity,
            dirty_mask: 0,
            entities: Vec::with_capacity(capacity as usize),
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

    /// Borrow an immutable typed slice `&[T]` for all active rows `[0..len]` in `col`.
    ///
    /// # Panics
    /// Panics if `size_of::<T>() != col.elem_size`, alignment requirements are violated,
    /// or the column range exceeds `CHUNK_BYTES`.
    #[inline]
    pub fn column_slice<T: Copy + 'static>(&self, col: &ColumnLayout) -> &[T] {
        debug_assert_eq!(size_of::<T>(), col.elem_size);
        debug_assert!(align_of::<T>() <= CACHE_LINE_ALIGN);
        debug_assert_eq!(col.byte_offset % align_of::<T>(), 0);
        let len = self.len as usize;
        if len == 0 {
            return &[];
        }
        let end = col.byte_offset + col.elem_size * len;
        assert!(end <= CHUNK_BYTES, "column slice exceeds CHUNK_BYTES");
        // SAFETY: `self.data` is 64-byte aligned, `col.byte_offset` is aligned to `align_of::<T>()`,
        // every active row `[0..len]` is initialized with a valid `T` on push, and `end <= CHUNK_BYTES`.
        unsafe {
            let ptr = self.data.as_ptr().add(col.byte_offset) as *const T;
            debug_assert_eq!((ptr as usize) % align_of::<T>(), 0);
            std::slice::from_raw_parts(ptr, len)
        }
    }

    /// Borrow a mutable typed slice `&mut [T]` for all active rows `[0..len]` in `col`,
    /// automatically stamping `self.dirty_mask`.
    #[inline]
    pub fn column_slice_mut<T: Copy + 'static>(&mut self, col: &ColumnLayout) -> &mut [T] {
        debug_assert_eq!(size_of::<T>(), col.elem_size);
        debug_assert!(align_of::<T>() <= CACHE_LINE_ALIGN);
        debug_assert_eq!(col.byte_offset % align_of::<T>(), 0);
        self.dirty_mask |= 1u64 << col.bit_index;
        let len = self.len as usize;
        if len == 0 {
            return &mut [];
        }
        let end = col.byte_offset + col.elem_size * len;
        assert!(end <= CHUNK_BYTES, "column slice exceeds CHUNK_BYTES");
        // SAFETY: Same alignment and initialization invariants as `column_slice`; exclusive `&mut self`.
        unsafe {
            let ptr = self.data.as_mut_ptr().add(col.byte_offset) as *mut T;
            debug_assert_eq!((ptr as usize) % align_of::<T>(), 0);
            std::slice::from_raw_parts_mut(ptr, len)
        }
    }

    /// Borrow two disjoint columns simultaneously as `(&mut [A], &mut [B])` for SIMD-friendly SoA loops.
    ///
    /// # Panics
    /// Panics if `col_a.bit_index == col_b.bit_index` or column byte ranges overlap.
    pub fn column_pair_mut<A: Copy + 'static, B: Copy + 'static>(
        &mut self,
        col_a: &ColumnLayout,
        col_b: &ColumnLayout,
    ) -> (&mut [A], &mut [B]) {
        assert_ne!(
            col_a.bit_index, col_b.bit_index,
            "cannot mutably alias the same column"
        );
        debug_assert_eq!(size_of::<A>(), col_a.elem_size);
        debug_assert_eq!(size_of::<B>(), col_b.elem_size);
        self.dirty_mask |= (1u64 << col_a.bit_index) | (1u64 << col_b.bit_index);

        let len = self.len as usize;
        if len == 0 {
            return (&mut [], &mut []);
        }

        let a_end = col_a.byte_offset + col_a.elem_size * len;
        let b_end = col_b.byte_offset + col_b.elem_size * len;
        assert!(a_end <= CHUNK_BYTES && b_end <= CHUNK_BYTES);

        if col_a.byte_offset < col_b.byte_offset {
            assert!(a_end <= col_b.byte_offset, "columns overlap");
            let (left, right) = self.data.split_at_mut(col_b.byte_offset);
            // SAFETY: `left[col_a.byte_offset..a_end]` and `right[..col_b.elem_size * len]`
            // are strictly non-overlapping, properly aligned, and initialized.
            unsafe {
                let a_ptr = left.as_mut_ptr().add(col_a.byte_offset) as *mut A;
                let b_ptr = right.as_mut_ptr() as *mut B;
                (
                    std::slice::from_raw_parts_mut(a_ptr, len),
                    std::slice::from_raw_parts_mut(b_ptr, len),
                )
            }
        } else {
            assert!(b_end <= col_a.byte_offset, "columns overlap");
            let (left, right) = self.data.split_at_mut(col_a.byte_offset);
            // SAFETY: Strictly non-overlapping, properly aligned, and initialized.
            unsafe {
                let b_ptr = left.as_mut_ptr().add(col_b.byte_offset) as *mut B;
                let a_ptr = right.as_mut_ptr() as *mut A;
                (
                    std::slice::from_raw_parts_mut(a_ptr, len),
                    std::slice::from_raw_parts_mut(b_ptr, len),
                )
            }
        }
    }

    /// Borrow one mutable column `&mut [A]` and one immutable column `&[B]` simultaneously.
    pub fn column_mut_and_ref<A: Copy + 'static, B: Copy + 'static>(
        &mut self,
        col_a: &ColumnLayout,
        col_b: &ColumnLayout,
    ) -> (&mut [A], &[B]) {
        assert_ne!(
            col_a.bit_index, col_b.bit_index,
            "cannot alias the same column"
        );
        self.dirty_mask |= 1u64 << col_a.bit_index;
        let len = self.len as usize;
        if len == 0 {
            return (&mut [], &[]);
        }
        let a_end = col_a.byte_offset + col_a.elem_size * len;
        let b_end = col_b.byte_offset + col_b.elem_size * len;
        assert!(a_end <= CHUNK_BYTES && b_end <= CHUNK_BYTES);

        if col_a.byte_offset < col_b.byte_offset {
            assert!(a_end <= col_b.byte_offset, "columns overlap");
            let (left, right) = self.data.split_at_mut(col_b.byte_offset);
            // SAFETY: Strictly disjoint slices, properly aligned and initialized.
            unsafe {
                let a_ptr = left.as_mut_ptr().add(col_a.byte_offset) as *mut A;
                let b_ptr = right.as_ptr() as *const B;
                (
                    std::slice::from_raw_parts_mut(a_ptr, len),
                    std::slice::from_raw_parts(b_ptr, len),
                )
            }
        } else {
            assert!(b_end <= col_a.byte_offset, "columns overlap");
            let (left, right) = self.data.split_at_mut(col_a.byte_offset);
            // SAFETY: Strictly disjoint slices, properly aligned and initialized.
            unsafe {
                let b_ptr = left.as_ptr().add(col_b.byte_offset) as *const B;
                let a_ptr = right.as_mut_ptr() as *mut A;
                (
                    std::slice::from_raw_parts_mut(a_ptr, len),
                    std::slice::from_raw_parts(b_ptr, len),
                )
            }
        }
    }

    /// Borrow `&[EntityId]` and mutable column `&mut [T]` simultaneously using disjoint field borrows.
    pub fn entities_and_column_mut<T: Copy + 'static>(
        &mut self,
        col: &ColumnLayout,
    ) -> (&[EntityId], &mut [T]) {
        debug_assert_eq!(size_of::<T>(), col.elem_size);
        debug_assert!(align_of::<T>() <= CACHE_LINE_ALIGN);
        debug_assert_eq!(col.byte_offset % align_of::<T>(), 0);
        self.dirty_mask |= 1u64 << col.bit_index;
        let len = self.len as usize;
        if len == 0 {
            return (&[], &mut []);
        }
        let end = col.byte_offset + col.elem_size * len;
        assert!(end <= CHUNK_BYTES, "column slice exceeds CHUNK_BYTES");
        let entities = &self.entities[..len];
        // SAFETY: `self.entities` and `self.data` are disjoint struct fields; alignment and bounds verified.
        let slice = unsafe {
            let ptr = self.data.as_mut_ptr().add(col.byte_offset) as *mut T;
            debug_assert_eq!((ptr as usize) % align_of::<T>(), 0);
            std::slice::from_raw_parts_mut(ptr, len)
        };
        (entities, slice)
    }

    /// Borrow `&[EntityId]`, `&mut [A]`, and `&[B]` simultaneously using disjoint field borrows.
    pub fn entities_and_column_mut_and_ref<A: Copy + 'static, B: Copy + 'static>(
        &mut self,
        col_a: &ColumnLayout,
        col_b: &ColumnLayout,
    ) -> (&[EntityId], &mut [A], &[B]) {
        assert_ne!(
            col_a.bit_index, col_b.bit_index,
            "cannot alias the same column"
        );
        self.dirty_mask |= 1u64 << col_a.bit_index;
        let len = self.len as usize;
        if len == 0 {
            return (&[], &mut [], &[]);
        }
        let a_end = col_a.byte_offset + col_a.elem_size * len;
        let b_end = col_b.byte_offset + col_b.elem_size * len;
        assert!(a_end <= CHUNK_BYTES && b_end <= CHUNK_BYTES);
        let entities = &self.entities[..len];

        if col_a.byte_offset < col_b.byte_offset {
            assert!(a_end <= col_b.byte_offset, "columns overlap");
            let (left, right) = self.data.split_at_mut(col_b.byte_offset);
            // SAFETY: Disjoint slices inside `self.data`, disjoint from `self.entities`.
            unsafe {
                let a_ptr = left.as_mut_ptr().add(col_a.byte_offset) as *mut A;
                let b_ptr = right.as_ptr() as *const B;
                (
                    entities,
                    std::slice::from_raw_parts_mut(a_ptr, len),
                    std::slice::from_raw_parts(b_ptr, len),
                )
            }
        } else {
            assert!(b_end <= col_a.byte_offset, "columns overlap");
            let (left, right) = self.data.split_at_mut(col_a.byte_offset);
            // SAFETY: Disjoint slices inside `self.data`, disjoint from `self.entities`.
            unsafe {
                let b_ptr = left.as_ptr().add(col_b.byte_offset) as *const B;
                let a_ptr = right.as_mut_ptr() as *mut A;
                (
                    entities,
                    std::slice::from_raw_parts_mut(a_ptr, len),
                    std::slice::from_raw_parts(b_ptr, len),
                )
            }
        }
    }

    /// Borrow `&[EntityId]`, `&mut [A]`, and `&mut [B]` simultaneously using disjoint field borrows.
    pub fn entities_and_column_pair_mut<A: Copy + 'static, B: Copy + 'static>(
        &mut self,
        col_a: &ColumnLayout,
        col_b: &ColumnLayout,
    ) -> (&[EntityId], &mut [A], &mut [B]) {
        assert_ne!(
            col_a.bit_index, col_b.bit_index,
            "cannot mutably alias the same column"
        );
        self.dirty_mask |= (1u64 << col_a.bit_index) | (1u64 << col_b.bit_index);
        let len = self.len as usize;
        if len == 0 {
            return (&[], &mut [], &mut []);
        }
        let a_end = col_a.byte_offset + col_a.elem_size * len;
        let b_end = col_b.byte_offset + col_b.elem_size * len;
        assert!(a_end <= CHUNK_BYTES && b_end <= CHUNK_BYTES);
        let entities = &self.entities[..len];

        if col_a.byte_offset < col_b.byte_offset {
            assert!(a_end <= col_b.byte_offset, "columns overlap");
            let (left, right) = self.data.split_at_mut(col_b.byte_offset);
            // SAFETY: Disjoint slices inside `self.data`, disjoint from `self.entities`.
            unsafe {
                let a_ptr = left.as_mut_ptr().add(col_a.byte_offset) as *mut A;
                let b_ptr = right.as_mut_ptr() as *mut B;
                (
                    entities,
                    std::slice::from_raw_parts_mut(a_ptr, len),
                    std::slice::from_raw_parts_mut(b_ptr, len),
                )
            }
        } else {
            assert!(b_end <= col_a.byte_offset, "columns overlap");
            let (left, right) = self.data.split_at_mut(col_a.byte_offset);
            // SAFETY: Disjoint slices inside `self.data`, disjoint from `self.entities`.
            unsafe {
                let b_ptr = left.as_mut_ptr().add(col_b.byte_offset) as *mut B;
                let a_ptr = right.as_mut_ptr() as *mut A;
                (
                    entities,
                    std::slice::from_raw_parts_mut(a_ptr, len),
                    std::slice::from_raw_parts_mut(b_ptr, len),
                )
            }
        }
    }

    #[inline]
    pub fn get<T: Copy + 'static>(&self, col: &ColumnLayout, row: u16) -> Option<&T> {
        self.column_slice::<T>(col).get(row as usize)
    }

    #[inline]
    pub fn get_mut<T: Copy + 'static>(&mut self, col: &ColumnLayout, row: u16) -> Option<&mut T> {
        self.column_slice_mut::<T>(col).get_mut(row as usize)
    }

    /// Initialize a newly pushed row slot with a typed `Copy` value (before or as `len` grows).
    #[inline]
    fn write_slot<T: Copy + 'static>(&mut self, col: &ColumnLayout, row: u16, value: T) {
        debug_assert_eq!(size_of::<T>(), col.elem_size);
        let offset = col.byte_offset + col.elem_size * (row as usize);
        assert!(offset + col.elem_size <= CHUNK_BYTES);
        // SAFETY: Aligned within `data` (`#[repr(C, align(64))]`) and bounds-checked.
        unsafe {
            let ptr = self.data.as_mut_ptr().add(offset) as *mut T;
            ptr.write(value);
        }
        self.dirty_mask |= 1u64 << col.bit_index;
    }

    /// Read raw initialized bytes for a single row in `col`.
    #[inline]
    pub fn read_raw(&self, col: &ColumnLayout, row: u16) -> &[u8] {
        assert!(row < self.len);
        let start = col.byte_offset + col.elem_size * (row as usize);
        &self.data[start..start + col.elem_size]
    }

    /// Write raw bytes (of length `col.elem_size`) into `row` of `col`.
    #[inline]
    pub fn write_raw(&mut self, col: &ColumnLayout, row: u16, bytes: &[u8]) {
        assert!(row < self.len);
        assert_eq!(bytes.len(), col.elem_size);
        let start = col.byte_offset + col.elem_size * (row as usize);
        self.data[start..start + col.elem_size].copy_from_slice(bytes);
        self.dirty_mask |= 1u64 << col.bit_index;
    }

    /// Swap-remove `row` across all columns and `entities`.
    /// Returns `Some(moved_entity)` if the last row was moved into `row`.
    pub fn swap_remove_row(&mut self, row: u16, columns: &[ColumnLayout]) -> Option<EntityId> {
        assert!(row < self.len, "swap_remove_row out of bounds");
        let last = self.len - 1;
        if row != last {
            for col in columns {
                let dst_start = col.byte_offset + col.elem_size * (row as usize);
                let src_start = col.byte_offset + col.elem_size * (last as usize);
                self.data
                    .copy_within(src_start..src_start + col.elem_size, dst_start);
                self.dirty_mask |= 1u64 << col.bit_index;
            }
            self.entities.swap_remove(row as usize);
            self.len -= 1;
            Some(self.entities[row as usize])
        } else {
            self.entities.pop();
            self.len -= 1;
            None
        }
    }
}

/// Computes 64-byte aligned SoA column layouts and per-chunk row capacity for a component bitmask.
fn build_column_layouts(component_mask: u64) -> (Vec<ColumnLayout>, u16) {
    let mut specs: Vec<(u8, usize, usize)> = Vec::new();
    let candidates: [(u8, usize, usize); 7] = [
        (
            COMP_BIT_LOCAL_TRANSFORM,
            size_of::<LocalTransform>(),
            align_of::<LocalTransform>(),
        ),
        (
            COMP_BIT_GLOBAL_TRANSFORM,
            size_of::<GlobalTransform>(),
            align_of::<GlobalTransform>(),
        ),
        (
            COMP_BIT_VELOCITY,
            size_of::<Velocity>(),
            align_of::<Velocity>(),
        ),
        (COMP_BIT_HEALTH, size_of::<Health>(), align_of::<Health>()),
        (
            COMP_BIT_DASH_STATE,
            size_of::<DashState>(),
            align_of::<DashState>(),
        ),
        (
            COMP_BIT_PLAYER_CONTROLLED,
            size_of::<PlayerControlled>(),
            align_of::<PlayerControlled>(),
        ),
        (
            COMP_BIT_PHYSICS_BODY,
            size_of::<PhysicsBody>(),
            align_of::<PhysicsBody>(),
        ),
    ];

    for (bit, sz, al) in candidates {
        if (component_mask & (1u64 << bit)) != 0 {
            specs.push((bit, sz, al));
        }
    }

    if specs.is_empty() {
        return (Vec::new(), 1024);
    }

    let sum_sizes: usize = specs.iter().map(|&(_, sz, _)| sz).sum();
    let mut cap = (CHUNK_BYTES / sum_sizes).min(u16::MAX as usize);
    let mut offsets = vec![0usize; specs.len()];

    while cap > 0 {
        let mut cursor = 0usize;
        for (i, &(_, sz, al)) in specs.iter().enumerate() {
            let align = al.max(CACHE_LINE_ALIGN);
            cursor = (cursor + align - 1) & !(align - 1);
            offsets[i] = cursor;
            cursor += sz * cap;
        }
        if cursor <= CHUNK_BYTES {
            break;
        }
        cap -= 1;
    }

    assert!(cap > 0, "component combination exceeds 16 KiB chunk");

    let layouts = specs
        .into_iter()
        .zip(offsets)
        .map(|((bit_index, elem_size, elem_align), byte_offset)| ColumnLayout {
            bit_index,
            elem_size,
            elem_align,
            byte_offset,
        })
        .collect();

    (layouts, cap as u16)
}

/// Initializes default valid values for all fixed-size columns on a newly pushed row.
fn init_default_row(chunk: &mut RawSoaChunk, columns: &[ColumnLayout], row: u16) {
    for col in columns {
        match col.bit_index {
            COMP_BIT_LOCAL_TRANSFORM => chunk.write_slot(col, row, LocalTransform::default()),
            COMP_BIT_GLOBAL_TRANSFORM => chunk.write_slot(col, row, GlobalTransform::default()),
            COMP_BIT_VELOCITY => chunk.write_slot(col, row, Velocity::default()),
            COMP_BIT_HEALTH => chunk.write_slot(col, row, Health::default()),
            COMP_BIT_DASH_STATE => chunk.write_slot(col, row, DashState::default()),
            COMP_BIT_PLAYER_CONTROLLED => chunk.write_slot(col, row, PlayerControlled::default()),
            COMP_BIT_PHYSICS_BODY => chunk.write_slot(col, row, PhysicsBody::default()),
            _ => {}
        }
    }
}

/// Stores all entities sharing an identical `ComponentMask` in 16 KiB reference-counted SoA chunks.
///
/// Cloning via [`ArchetypeStore::clone_cow`] only increments `Arc` ref-counts in O(chunks),
/// deferring any 16 KiB page memcpy until a specific chunk is actually mutated via `Arc::make_mut`.
#[derive(Debug)]
pub struct ArchetypeStore {
    pub archetype_id: u32,
    pub component_mask: u64,
    pub columns: Vec<ColumnLayout>,
    column_lookup: [Option<u8>; 64],
    pub chunk_capacity: u16,
    chunks: Vec<Arc<RawSoaChunk>>,
    semantic_chunks: Vec<Arc<Vec<SemanticMeta>>>,
}

impl Clone for ArchetypeStore {
    #[inline]
    fn clone(&self) -> Self {
        self.clone_cow()
    }
}

impl ArchetypeStore {
    /// Create an empty archetype store for `component_mask`.
    pub fn new(archetype_id: u32, component_mask: u64) -> Self {
        let (columns, chunk_capacity) = build_column_layouts(component_mask);
        let mut column_lookup = [None; 64];
        for (idx, col) in columns.iter().enumerate() {
            column_lookup[col.bit_index as usize] = Some(idx as u8);
        }
        Self {
            archetype_id,
            component_mask,
            columns,
            column_lookup,
            chunk_capacity,
            chunks: Vec::new(),
            semantic_chunks: Vec::new(),
        }
    }

    /// O(chunks) Copy-on-Write clone: bumps `Arc` ref-counts without copying any 16 KiB chunk data.
    #[inline]
    pub fn clone_cow(&self) -> Self {
        Self {
            archetype_id: self.archetype_id,
            component_mask: self.component_mask,
            columns: self.columns.clone(),
            column_lookup: self.column_lookup,
            chunk_capacity: self.chunk_capacity,
            chunks: self.chunks.iter().map(Arc::clone).collect(),
            semantic_chunks: self.semantic_chunks.iter().map(Arc::clone).collect(),
        }
    }

    #[inline]
    pub fn has_component_bit(&self, bit_index: u8) -> bool {
        (self.component_mask & (1u64 << bit_index)) != 0
    }

    #[inline]
    pub fn has_semantic_meta(&self) -> bool {
        (self.component_mask & COMP_SEMANTIC_META) != 0
    }

    #[inline]
    pub fn column_layout(&self, bit_index: u8) -> Option<&ColumnLayout> {
        let idx = self.column_lookup.get(bit_index as usize).copied().flatten()?;
        self.columns.get(idx as usize)
    }

    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    pub fn chunks(&self) -> &[Arc<RawSoaChunk>] {
        &self.chunks
    }

    /// Obtain mutable access to chunk `chunk_idx`, triggering Copy-on-Write via `Arc::make_mut`
    /// only if the chunk is shared with a snapshot or forked world.
    #[inline]
    pub fn chunk_mut(&mut self, chunk_idx: usize) -> Option<&mut RawSoaChunk> {
        self.chunks.get_mut(chunk_idx).map(Arc::make_mut)
    }

    /// Returns true if chunk `chunk_idx` is currently shared (`Arc::strong_count > 1`) with a snapshot.
    #[inline]
    pub fn is_chunk_shared(&self, chunk_idx: usize) -> bool {
        self.chunks
            .get(chunk_idx)
            .map(|c| Arc::strong_count(c) > 1)
            .unwrap_or(false)
    }

    /// Total number of active entities across all chunks in this archetype.
    pub fn entity_count(&self) -> usize {
        self.chunks.iter().map(|c| c.len as usize).sum()
    }

    /// Append a new entity row initialized with default component values.
    /// Returns `(chunk_idx, row_idx)`.
    pub fn push_empty_row(&mut self, entity: EntityId) -> (u32, u16) {
        let target_chunk = self
            .chunks
            .iter()
            .position(|c| !c.is_full())
            .unwrap_or_else(|| {
                let idx = self.chunks.len();
                self.chunks
                    .push(Arc::new(RawSoaChunk::new(self.chunk_capacity)));
                if self.has_semantic_meta() {
                    self.semantic_chunks
                        .push(Arc::new(Vec::with_capacity(self.chunk_capacity as usize)));
                }
                idx
            });

        let chunk = Arc::make_mut(&mut self.chunks[target_chunk]);
        let row = chunk.len;
        init_default_row(chunk, &self.columns, row);
        chunk.entities.push(entity);
        chunk.len += 1;

        if self.has_semantic_meta() {
            let sem = Arc::make_mut(&mut self.semantic_chunks[target_chunk]);
            sem.push(SemanticMeta::default());
        }

        (target_chunk as u32, row)
    }

    /// Swap-remove the entity at `(chunk_idx, row_idx)`.
    /// Returns `Some(moved_entity)` if the last row in that chunk was moved into `row_idx`.
    pub fn swap_remove(&mut self, chunk_idx: u32, row_idx: u16) -> Option<EntityId> {
        let cidx = chunk_idx as usize;
        let chunk = Arc::make_mut(&mut self.chunks[cidx]);
        let moved = chunk.swap_remove_row(row_idx, &self.columns);

        if self.has_semantic_meta() {
            let sem = Arc::make_mut(&mut self.semantic_chunks[cidx]);
            sem.swap_remove(row_idx as usize);
        }

        moved
    }

    /// Read a fixed-size `Copy` component at `(chunk_idx, row_idx)`.
    #[inline]
    pub fn get_component<T: Copy + 'static>(
        &self,
        bit_index: u8,
        chunk_idx: u32,
        row_idx: u16,
    ) -> Option<&T> {
        let col = self.column_layout(bit_index)?;
        let chunk = self.chunks.get(chunk_idx as usize)?;
        chunk.get::<T>(col, row_idx)
    }

    /// Mutably access a fixed-size `Copy` component at `(chunk_idx, row_idx)`.
    /// Performs CoW copy of ONLY `chunk_idx` if it is shared with a snapshot.
    #[inline]
    pub fn get_component_mut<T: Copy + 'static>(
        &mut self,
        bit_index: u8,
        chunk_idx: u32,
        row_idx: u16,
    ) -> Option<&mut T> {
        let col = *self.column_layout(bit_index)?;
        let chunk = Arc::make_mut(self.chunks.get_mut(chunk_idx as usize)?);
        chunk.get_mut::<T>(&col, row_idx)
    }

    /// Overwrite a fixed-size `Copy` component at `(chunk_idx, row_idx)`.
    #[inline]
    pub fn set_component<T: Copy + 'static>(
        &mut self,
        bit_index: u8,
        chunk_idx: u32,
        row_idx: u16,
        value: T,
    ) -> bool {
        if let Some(slot) = self.get_component_mut::<T>(bit_index, chunk_idx, row_idx) {
            *slot = value;
            true
        } else {
            false
        }
    }

    /// Read `SemanticMeta` for `(chunk_idx, row_idx)`.
    #[inline]
    pub fn get_semantic(&self, chunk_idx: u32, row_idx: u16) -> Option<&SemanticMeta> {
        if !self.has_semantic_meta() {
            return None;
        }
        self.semantic_chunks
            .get(chunk_idx as usize)?
            .get(row_idx as usize)
    }

    /// Mutably access `SemanticMeta` for `(chunk_idx, row_idx)` (CoW via `Arc::make_mut`).
    #[inline]
    pub fn get_semantic_mut(&mut self, chunk_idx: u32, row_idx: u16) -> Option<&mut SemanticMeta> {
        if !self.has_semantic_meta() {
            return None;
        }
        let chunk = Arc::make_mut(self.semantic_chunks.get_mut(chunk_idx as usize)?);
        chunk.get_mut(row_idx as usize)
    }

    /// Copy every component column present in both `src` and `self` from `(src_chunk, src_row)`
    /// into `(dst_chunk, dst_row)` during archetype migration.
    pub fn copy_overlapping_row_from(
        &mut self,
        dst_chunk: u32,
        dst_row: u16,
        src: &ArchetypeStore,
        src_chunk: u32,
        src_row: u16,
    ) {
        let shared_mask = self.component_mask & src.component_mask;
        let dst_c = Arc::make_mut(&mut self.chunks[dst_chunk as usize]);
        let src_c = &src.chunks[src_chunk as usize];

        for dst_col in &self.columns {
            if (shared_mask & (1u64 << dst_col.bit_index)) != 0 {
                if let Some(src_col) = src.column_layout(dst_col.bit_index) {
                    let raw = src_c.read_raw(src_col, src_row);
                    dst_c.write_raw(dst_col, dst_row, raw);
                }
            }
        }

        if (shared_mask & (1u64 << COMP_BIT_SEMANTIC_META)) != 0 {
            if let Some(src_sem) = src.get_semantic(src_chunk, src_row) {
                if let Some(dst_sem) = self.get_semantic_mut(dst_chunk, dst_row) {
                    *dst_sem = src_sem.clone();
                }
            }
        }
    }

    /// Iterate contiguous SoA column slices across all chunks in deterministic order.
    pub fn for_each_chunk_col<T: Copy + 'static>(
        &self,
        bit_index: u8,
        mut f: impl FnMut(&[EntityId], &[T]),
    ) {
        let Some(col) = self.column_layout(bit_index) else {
            return;
        };
        for chunk in &self.chunks {
            if chunk.len > 0 {
                let slice = chunk.column_slice::<T>(col);
                f(&chunk.entities, slice);
            }
        }
    }

    /// Iterate mutable contiguous SoA column slices across all chunks (CoW on each non-empty chunk).
    pub fn for_each_chunk_col_mut<T: Copy + 'static>(
        &mut self,
        bit_index: u8,
        mut f: impl FnMut(&[EntityId], &mut [T]),
    ) {
        let Some(&col) = self.column_layout(bit_index) else {
            return;
        };
        for chunk_arc in &mut self.chunks {
            if chunk_arc.len > 0 {
                let chunk = Arc::make_mut(chunk_arc);
                let (entities, slice) = chunk.entities_and_column_mut::<T>(&col);
                f(entities, slice);
            }
        }
    }

    /// Iterate two disjoint columns `(&mut [A], &[B])` across all chunks in deterministic order.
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
        for chunk_arc in &mut self.chunks {
            if chunk_arc.len > 0 {
                let chunk = Arc::make_mut(chunk_arc);
                let (entities, a_slice, b_slice) =
                    chunk.entities_and_column_mut_and_ref::<A, B>(&col_a, &col_b);
                f(entities, a_slice, b_slice);
            }
        }
    }

    /// Iterate two disjoint mutable columns `(&mut [A], &mut [B])` across all chunks.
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
        for chunk_arc in &mut self.chunks {
            if chunk_arc.len > 0 {
                let chunk = Arc::make_mut(chunk_arc);
                let (entities, a_slice, b_slice) =
                    chunk.entities_and_column_pair_mut::<A, B>(&col_a, &col_b);
                f(entities, a_slice, b_slice);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{COMP_LOCAL_TRANSFORM, COMP_VELOCITY};
    use glam::Vec3;

    #[test]
    fn raw_chunk_is_64_byte_aligned() {
        let chunk = RawSoaChunk::new(64);
        assert_eq!((chunk.data.as_ptr() as usize) % 64, 0);
        assert_eq!(size_of::<[u8; CHUNK_BYTES]>(), 16_384);
    }

    #[test]
    fn archetype_cow_clone_shares_until_mutated() {
        let mut store = ArchetypeStore::new(1, COMP_LOCAL_TRANSFORM | COMP_VELOCITY);
        let cap = store.chunk_capacity as u32;
        // Fill chunk 0 and allocate chunk 1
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

        // Mutate only chunk 1 -> chunk 0 MUST stay shared!
        store.set_component(
            COMP_BIT_LOCAL_TRANSFORM,
            1,
            0,
            LocalTransform::from_position(Vec3::new(999.0, 0.0, 0.0)),
        );
        assert!(store.is_chunk_shared(0));
        assert!(!store.is_chunk_shared(1));

        // Snapshot copy retains original value
        let orig = cow
            .get_component::<LocalTransform>(COMP_BIT_LOCAL_TRANSFORM, 1, 0)
            .unwrap();
        assert_eq!(orig.position.x, cap as f32);
    }
}
