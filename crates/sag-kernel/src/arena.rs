use std::ptr::NonNull;

#[repr(align(64))]
#[derive(Clone, Copy)]
struct AlignedBlock([u8; 64]);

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

        let base_addr = self.storage.as_ptr() as usize;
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
