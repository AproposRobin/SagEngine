//! 64-byte cache-line / AVX-512 aligned `ChunkSlabAllocator` for `16 KiB` and `64 KiB`
//! ECS SoA [`ChunkPage`]s (`TDD-001` §3, `TDD-004` §3).

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

/// Standard SoA chunk page byte size (`16 KiB`).
pub const CHUNK_PAGE_BYTES: usize = 16_384;

/// Wide-row SoA chunk page byte size (`64 KiB`, used when row stride > 256 B so chunks hold >= 64 rows).
pub const LARGE_CHUNK_PAGE_BYTES: usize = 65_536;

/// Strictly 64-byte aligned `16 KiB` SoA data page (`offset 0` guaranteed `ptr % 64 == 0`).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct ChunkPage(pub [u8; CHUNK_PAGE_BYTES]);

// SAFETY: `ChunkPage` is `#[repr(C, align(64))]` containing only `[u8; 16384]` with zero padding.
unsafe impl bytemuck::Zeroable for ChunkPage {}
unsafe impl bytemuck::Pod for ChunkPage {}

impl Default for ChunkPage {
    fn default() -> Self {
        Self([0u8; CHUNK_PAGE_BYTES])
    }
}

impl fmt::Debug for ChunkPage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunkPage")
            .field("bytes", &CHUNK_PAGE_BYTES)
            .field("addr", &(self.0.as_ptr() as usize))
            .finish()
    }
}

impl ChunkPage {
    /// Allocates a zeroed 64-byte-aligned `Arc<ChunkPage>` directly on the heap via `Arc::new_zeroed`
    /// without placing 16 KiB on the stack.
    pub fn new_zeroed_arc() -> Arc<Self> {
        // SAFETY: `ChunkPage` implements `bytemuck::Zeroable`, so all-zero bytes are valid.
        let uninit = Arc::<Self>::new_zeroed();
        let arc = unsafe { uninit.assume_init() };
        debug_assert_eq!((arc.0.as_ptr() as usize) % 64, 0);
        arc
    }
}

/// Strictly 64-byte aligned `64 KiB` SoA data page for wide component archetypes (`stride > 256 B`).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct LargeChunkPage(pub [u8; LARGE_CHUNK_PAGE_BYTES]);

// SAFETY: `LargeChunkPage` is `#[repr(C, align(64))]` containing only `[u8; 65536]` with zero padding.
unsafe impl bytemuck::Zeroable for LargeChunkPage {}
unsafe impl bytemuck::Pod for LargeChunkPage {}

impl Default for LargeChunkPage {
    fn default() -> Self {
        Self([0u8; LARGE_CHUNK_PAGE_BYTES])
    }
}

impl fmt::Debug for LargeChunkPage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LargeChunkPage")
            .field("bytes", &LARGE_CHUNK_PAGE_BYTES)
            .field("addr", &(self.0.as_ptr() as usize))
            .finish()
    }
}

impl LargeChunkPage {
    /// Allocates a zeroed 64-byte-aligned `Arc<LargeChunkPage>` directly on the heap via `Arc::new_zeroed`
    /// without placing 64 KiB on the stack.
    pub fn new_zeroed_arc() -> Arc<Self> {
        // SAFETY: `LargeChunkPage` implements `bytemuck::Zeroable`, so all-zero bytes are valid.
        let uninit = Arc::<Self>::new_zeroed();
        let arc = unsafe { uninit.assume_init() };
        debug_assert_eq!((arc.0.as_ptr() as usize) % 64, 0);
        arc
    }
}

/// Resident memory & pool statistics for [`ChunkSlabAllocator`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SlabStats {
    pub active_16k_pages: usize,
    pub pooled_16k_pages: usize,
    pub active_64k_pages: usize,
    pub pooled_64k_pages: usize,
    pub resident_bytes: usize,
}

/// Pooled 64-byte-aligned slab allocator for `16 KiB` and `64 KiB` ECS SoA pages.
///
/// Pools unique `Arc<ChunkPage>` allocations directly in-place (`Arc::get_mut` + `Arc::new_zeroed`)
/// so recycled pages keep their exact heap allocation with **zero `malloc`/`free` churn and zero stack copies**.
pub struct ChunkSlabAllocator {
    free_16k: Mutex<Vec<Arc<ChunkPage>>>,
    free_64k: Mutex<Vec<Arc<LargeChunkPage>>>,
    max_pooled_16k: usize,
    max_pooled_64k: usize,
    active_16k: AtomicUsize,
    active_64k: AtomicUsize,
}

impl fmt::Debug for ChunkSlabAllocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunkSlabAllocator")
            .field("stats", &self.stats())
            .finish()
    }
}

impl Default for ChunkSlabAllocator {
    fn default() -> Self {
        Self::with_pool_caps(4096, 512)
    }
}

impl ChunkSlabAllocator {
    /// Returns the process-wide shared [`ChunkSlabAllocator`].
    pub fn global() -> &'static Self {
        static GLOBAL_SLAB: OnceLock<ChunkSlabAllocator> = OnceLock::new();
        GLOBAL_SLAB.get_or_init(Self::default)
    }

    /// Creates a new slab allocator with explicit free-list retention caps.
    pub fn with_pool_caps(max_pooled_16k: usize, max_pooled_64k: usize) -> Self {
        Self {
            free_16k: Mutex::new(Vec::new()),
            free_64k: Mutex::new(Vec::new()),
            max_pooled_16k,
            max_pooled_64k,
            active_16k: AtomicUsize::new(0),
            active_64k: AtomicUsize::new(0),
        }
    }

    /// Acquires a zeroed 64-byte-aligned `16 KiB` [`ChunkPage`] wrapped in [`Arc`].
    pub fn alloc_16k(&self) -> Arc<ChunkPage> {
        let page = if let Some(mut pooled) = self.free_16k.lock().pop() {
            if let Some(inner) = Arc::get_mut(&mut pooled) {
                inner.0.fill(0);
                pooled
            } else {
                ChunkPage::new_zeroed_arc()
            }
        } else {
            ChunkPage::new_zeroed_arc()
        };
        self.active_16k.fetch_add(1, Ordering::Relaxed);
        page
    }

    /// Acquires a zeroed 64-byte-aligned `64 KiB` [`LargeChunkPage`] wrapped in [`Arc`].
    pub fn alloc_64k(&self) -> Arc<LargeChunkPage> {
        let page = if let Some(mut pooled) = self.free_64k.lock().pop() {
            if let Some(inner) = Arc::get_mut(&mut pooled) {
                inner.0.fill(0);
                pooled
            } else {
                LargeChunkPage::new_zeroed_arc()
            }
        } else {
            LargeChunkPage::new_zeroed_arc()
        };
        self.active_64k.fetch_add(1, Ordering::Relaxed);
        page
    }

    /// Returns a `16 KiB` [`ChunkPage`] to the warm free-list if this `Arc` is the sole owner (`strong_count == 1`).
    pub fn release_16k(&self, mut arc: Arc<ChunkPage>) {
        if Arc::get_mut(&mut arc).is_some() {
            self.active_16k.fetch_sub(1, Ordering::Relaxed);
            let mut pool = self.free_16k.lock();
            if pool.len() < self.max_pooled_16k {
                pool.push(arc);
            }
        }
    }

    /// Returns a `64 KiB` [`LargeChunkPage`] to the warm free-list if this `Arc` is the sole owner (`strong_count == 1`).
    pub fn release_64k(&self, mut arc: Arc<LargeChunkPage>) {
        if Arc::get_mut(&mut arc).is_some() {
            self.active_64k.fetch_sub(1, Ordering::Relaxed);
            let mut pool = self.free_64k.lock();
            if pool.len() < self.max_pooled_64k {
                pool.push(arc);
            }
        }
    }

    /// Snapshot current slab occupancy and resident byte footprint.
    pub fn stats(&self) -> SlabStats {
        let pooled_16k = self.free_16k.lock().len();
        let pooled_64k = self.free_64k.lock().len();
        let active_16k = self.active_16k.load(Ordering::Relaxed);
        let active_64k = self.active_64k.load(Ordering::Relaxed);
        let resident_bytes = (active_16k + pooled_16k) * CHUNK_PAGE_BYTES
            + (active_64k + pooled_64k) * LARGE_CHUNK_PAGE_BYTES;
        SlabStats {
            active_16k_pages: active_16k,
            pooled_16k_pages: pooled_16k,
            active_64k_pages: active_64k,
            pooled_64k_pages: pooled_64k,
            resident_bytes,
        }
    }
}
