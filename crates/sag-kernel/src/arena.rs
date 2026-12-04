//! 64-byte aligned per-frame bump allocators: fixed-capacity [`FrameArena`] and
//! non-panicking chained-page [`PagedFrameArena`].

use std::ptr::NonNull;

/// Default per-worker scratch arena primary capacity (`4 MiB` per `TDD-004`).
pub const DEFAULT_WORKER_ARENA_BYTES: usize = 4 * 1024 * 1024;

/// Default overflow block size for [`PagedFrameArena`] (`64 KiB`).
pub const ARENA_OVERFLOW_PAGE_BYTES: usize = 64 * 1024;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedBlock(pub [u8; 64]);

/// Fast per-frame byte bump allocator backed by a 64-byte aligned buffer.
///
/// Allocations are valid until [`FrameArena::reset`] is called (enforced at
/// compile time via `&mut self` borrowing) and never invoke `Drop`, making
/// reset an O(1) offset rewind.
pub struct FrameArena {
    storage: Vec<AlignedBlock>,
    capacity: usize,
    offset: usize,
    high_water: usize,
}

impl std::fmt::Debug for FrameArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameArena")
            .field("capacity", &self.capacity)
            .field("bytes_used", &self.offset)
            .field("high_water_mark", &self.high_water)
            .finish()
    }
}

impl FrameArena {
    /// Creates a new `FrameArena` with at least `bytes` bytes of capacity,
    /// backed by 64-byte cache-line aligned storage.
    pub fn with_capacity(bytes: usize) -> Self {
        let num_blocks = bytes.div_ceil(64);
        Self {
            storage: vec![AlignedBlock([0u8; 64]); num_blocks],
            capacity: bytes,
            offset: 0,
            high_water: 0,
        }
    }

    /// Attempts to allocate `len` zeroed/reusable bytes aligned to `align`.
    ///
    /// Returns `None` if `align` is not a power of two or if the arena lacks
    /// sufficient remaining capacity.
    pub fn try_alloc_bytes(&mut self, len: usize, align: usize) -> Option<&mut [u8]> {
        if !align.is_power_of_two() || align == 0 {
            return None;
        }
        if self.capacity == 0 {
            return if len == 0 && align == 1 {
                Some(&mut [])
            } else {
                None
            };
        }

        let base_addr = self.storage.first().map_or(0, |b| b.0.as_ptr() as usize);
        let cur_addr = base_addr.checked_add(self.offset)?;
        let align_mask = align - 1;
        let aligned_addr = cur_addr.checked_add(align_mask)? & !align_mask;
        let padding = aligned_addr - cur_addr;

        let start = self.offset.checked_add(padding)?;
        let end = start.checked_add(len)?;
        if end > self.capacity {
            return None;
        }

        self.offset = end;
        if end > self.high_water {
            self.high_water = end;
        }

        // SAFETY: `start..end` lies strictly within `0..self.capacity <= storage.len() * 64`,
        // all bytes in `self.storage` are initialized, and `&mut self` guarantees exclusive access.
        let ptr = unsafe { (self.storage.as_mut_ptr() as *mut u8).add(start) };
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    /// Allocates `len` bytes aligned to `align`.
    ///
    /// # Panics
    /// Panics if `align` is not a non-zero power of two or if the arena capacity
    /// is exceeded.
    pub fn alloc_bytes(&mut self, len: usize, align: usize) -> &mut [u8] {
        assert!(
            align.is_power_of_two() && align > 0,
            "FrameArena alignment must be a non-zero power of two, got {align}"
        );
        let used = self.offset;
        let cap = self.capacity;
        self.try_alloc_bytes(len, align).unwrap_or_else(|| {
            panic!(
                "FrameArena capacity exceeded: requested {len} bytes (align {align}), used {used}/{cap}"
            )
        })
    }

    /// Attempts to allocate and copy `src` into the arena with `T`'s alignment.
    ///
    /// Returns `None` if the arena lacks sufficient remaining capacity.
    pub fn try_alloc_slice<T: Copy>(&mut self, src: &[T]) -> Option<&mut [T]> {
        if src.is_empty() {
            return Some(&mut []);
        }
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        if size == 0 {
            let ptr = NonNull::<T>::dangling().as_ptr();
            // SAFETY: `T` is zero-sized, `ptr` is non-null and aligned for `T`, and `T: Copy`.
            return Some(unsafe { std::slice::from_raw_parts_mut(ptr, src.len()) });
        }
        let byte_len = size.checked_mul(src.len())?;
        let bytes = self.try_alloc_bytes(byte_len, align)?;
        let dst_ptr = bytes.as_mut_ptr() as *mut T;
        debug_assert_eq!(dst_ptr as usize % align, 0);
        // SAFETY: `dst_ptr` is properly aligned for `T`, non-overlapping with `src`,
        // valid for `src.len()` elements of `Copy` type `T`, and exclusively borrowed via `&mut self`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len());
            Some(std::slice::from_raw_parts_mut(dst_ptr, src.len()))
        }
    }

    /// Allocates and copies `src` into the arena, returning a mutable slice.
    ///
    /// # Panics
    /// Panics if the arena capacity is exceeded.
    pub fn alloc_slice<T: Copy>(&mut self, src: &[T]) -> &mut [T] {
        let used = self.offset;
        let cap = self.capacity;
        let byte_len = std::mem::size_of_val(src);
        let align = std::mem::align_of::<T>();
        self.try_alloc_slice(src).unwrap_or_else(|| {
            panic!(
                "FrameArena capacity exceeded allocating slice of {byte_len} bytes (align {align}), used {used}/{cap}"
            )
        })
    }

    /// Resets the bump pointer to zero for the next frame while preserving
    /// `high_water_mark()`.
    #[inline]
    pub fn reset(&mut self) {
        self.offset = 0;
    }

    /// Returns the number of bytes currently allocated (including alignment padding).
    #[inline]
    pub fn bytes_used(&self) -> usize {
        self.offset
    }

    /// Returns the maximum `bytes_used()` observed across the lifetime of this arena.
    #[inline]
    pub fn high_water_mark(&self) -> usize {
        self.high_water
    }

    /// Returns the total byte capacity of this arena.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

struct ArenaPage {
    blocks: Box<[AlignedBlock]>,
    byte_cap: usize,
    offset: usize,
}

impl ArenaPage {
    fn new(min_bytes: usize) -> Self {
        let num_blocks = min_bytes.max(64).div_ceil(64);
        let byte_cap = num_blocks * 64;
        Self {
            blocks: vec![AlignedBlock([0u8; 64]); num_blocks].into_boxed_slice(),
            byte_cap,
            offset: 0,
        }
    }

    fn try_alloc(&mut self, len: usize, align: usize) -> Option<(*mut u8, usize)> {
        let base_addr = self.blocks.as_ptr() as usize;
        let cur_addr = base_addr.checked_add(self.offset)?;
        let align_mask = align - 1;
        let aligned_addr = cur_addr.checked_add(align_mask)? & !align_mask;
        let padding = aligned_addr - cur_addr;
        let start = self.offset.checked_add(padding)?;
        let end = start.checked_add(len)?;
        if end > self.byte_cap {
            return None;
        }
        let consumed = end - self.offset;
        self.offset = end;
        // SAFETY: `start..end` is within `0..self.byte_cap` inside `self.blocks`.
        let ptr = unsafe { (self.blocks.as_mut_ptr() as *mut u8).add(start) };
        Some((ptr, consumed))
    }
}

/// Non-panicking chained-page per-worker scratch bump allocator (`TDD-001` / `TDD-004`).
///
/// Allocates from a primary 64-byte-aligned buffer (`4 MiB` default per worker) and chains
/// pooled `64 KiB` (or oversized) overflow pages on burst spikes so gameplay scratch spikes
/// never crash the simulation. [`PagedFrameArena::reset`] rewinds in O(pages) without freeing
/// pooled pages up to `max_retained_pages`.
pub struct PagedFrameArena {
    pages: Vec<ArenaPage>,
    active_page: usize,
    overflow_page_bytes: usize,
    max_retained_pages: usize,
    bytes_used: usize,
    high_water: usize,
}

impl std::fmt::Debug for PagedFrameArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagedFrameArena")
            .field("page_count", &self.pages.len())
            .field("bytes_used", &self.bytes_used)
            .field("high_water_mark", &self.high_water)
            .finish()
    }
}

impl Default for PagedFrameArena {
    fn default() -> Self {
        Self::new(DEFAULT_WORKER_ARENA_BYTES)
    }
}

impl PagedFrameArena {
    /// Creates a `PagedFrameArena` with `primary_bytes` initial capacity and `64 KiB` overflow blocks.
    pub fn new(primary_bytes: usize) -> Self {
        Self::with_page_config(primary_bytes, ARENA_OVERFLOW_PAGE_BYTES, 16)
    }

    /// Creates a `PagedFrameArena` with explicit primary capacity, overflow block size, and retained page cap.
    pub fn with_page_config(
        primary_bytes: usize,
        overflow_page_bytes: usize,
        max_retained_pages: usize,
    ) -> Self {
        Self {
            pages: vec![ArenaPage::new(primary_bytes.max(64))],
            active_page: 0,
            overflow_page_bytes: overflow_page_bytes.max(64),
            max_retained_pages: max_retained_pages.max(1),
            bytes_used: 0,
            high_water: 0,
        }
    }

    /// Allocates `len` bytes aligned to `align` (`align` must be a non-zero power of two),
    /// automatically chaining an overflow page if the current page is full.
    pub fn alloc_bytes(&mut self, len: usize, align: usize) -> &mut [u8] {
        assert!(
            align.is_power_of_two() && align > 0,
            "PagedFrameArena alignment must be a non-zero power of two, got {align}"
        );
        if len == 0 {
            let ptr = (align as *mut u8).wrapping_add(0);
            // SAFETY: Zero-length slice with non-null properly aligned pointer.
            return unsafe { std::slice::from_raw_parts_mut(ptr, 0) };
        }

        if let Some((ptr, consumed)) = self.pages[self.active_page].try_alloc(len, align) {
            self.record_used(consumed);
            return unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        }

        // Try any already-pooled subsequent page before allocating a new one.
        while self.active_page + 1 < self.pages.len() {
            self.active_page += 1;
            if let Some((ptr, consumed)) = self.pages[self.active_page].try_alloc(len, align) {
                self.record_used(consumed);
                return unsafe { std::slice::from_raw_parts_mut(ptr, len) };
            }
        }

        let needed = len.saturating_add(align).max(self.overflow_page_bytes);
        self.pages.push(ArenaPage::new(needed));
        self.active_page = self.pages.len() - 1;
        let (ptr, consumed) = self.pages[self.active_page]
            .try_alloc(len, align)
            .expect("freshly allocated ArenaPage must satisfy requested size + alignment");
        self.record_used(consumed);
        // SAFETY: `ptr` points to `len` initialized, aligned bytes inside `self.pages[active_page]`.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }

    /// Allocates and copies `src` into the paged arena without panicking on spike overflow.
    pub fn alloc_slice<T: Copy>(&mut self, src: &[T]) -> &mut [T] {
        if src.is_empty() {
            return &mut [];
        }
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        if size == 0 {
            let ptr = NonNull::<T>::dangling().as_ptr();
            return unsafe { std::slice::from_raw_parts_mut(ptr, src.len()) };
        }
        let byte_len = size.checked_mul(src.len()).expect("slice byte size overflow");
        let bytes = self.alloc_bytes(byte_len, align);
        let dst_ptr = bytes.as_mut_ptr() as *mut T;
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len());
            std::slice::from_raw_parts_mut(dst_ptr, src.len())
        }
    }

    /// Rewinds all pooled pages to offset 0 in O(pages), trimming excess burst pages above `max_retained_pages`.
    pub fn reset(&mut self) {
        self.pages.truncate(self.max_retained_pages);
        for page in &mut self.pages {
            page.offset = 0;
        }
        self.active_page = 0;
        self.bytes_used = 0;
    }

    #[inline]
    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    #[inline]
    pub fn high_water_mark(&self) -> usize {
        self.high_water
    }

    #[inline]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    #[inline]
    pub fn total_reserved_bytes(&self) -> usize {
        self.pages.iter().map(|p| p.byte_cap).sum()
    }

    #[inline]
    fn record_used(&mut self, consumed: usize) {
        self.bytes_used = self.bytes_used.saturating_add(consumed);
        if self.bytes_used > self.high_water {
            self.high_water = self.bytes_used;
        }
    }
}
