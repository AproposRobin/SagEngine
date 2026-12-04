use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};

/// Deterministic pseudo-random number generator backed by `ChaCha8Rng`.
///
/// Seeds are derived from `(world_seed, tick, system_id)` via BLAKE3 so each
/// simulation tick and system receives an independent, reproducible stream.
#[derive(Clone, Debug)]
pub struct DeterministicRng {
    inner: ChaCha8Rng,
}

impl DeterministicRng {
    /// Constructs a deterministic RNG stream from a world seed, simulation tick,
    /// and stable system identifier.
    pub fn from_seed(world_seed: u64, tick: u64, system_id: u64) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"sag-kernel::DeterministicRng::v1");
        hasher.update(&world_seed.to_le_bytes());
        hasher.update(&tick.to_le_bytes());
        hasher.update(&system_id.to_le_bytes());
        let seed: [u8; 32] = *hasher.finalize().as_bytes();
        Self {
            inner: ChaCha8Rng::from_seed(seed),
        }
    }

    /// Constructs a deterministic RNG directly from a 256-bit seed.
    #[inline]
    pub fn from_raw_seed(seed: [u8; 32]) -> Self {
        Self {
            inner: ChaCha8Rng::from_seed(seed),
        }
    }

    /// Returns the next uniformly distributed `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// Returns the next uniformly distributed `u32`.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    /// Returns a uniformly distributed `f32` in the half-open interval `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        const SCALE: f32 = 1.0 / ((1u32 << 24) as f32);
        (self.inner.next_u32() >> 8) as f32 * SCALE
    }

    /// Returns a deterministically sampled `f32` in `[min, max]` (or `[min, max)`
    /// up to `f32` rounding). If `min > max`, the bounds are swapped.
    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        if min == max {
            return min;
        }
        let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
        let t = self.next_f32() as f64;
        let sample = lo as f64 + (hi as f64 - lo as f64) * t;
        (sample as f32).clamp(lo, hi)
    }

    /// Returns a deterministically sampled `u32` in `[0, upper)` using Lemire's
    /// unbiased divisionless method, or `0` if `upper == 0`.
    #[inline]
    pub fn range_u32(&mut self, upper: u32) -> u32 {
        if upper <= 1 {
            return 0;
        }
        let threshold = upper.wrapping_neg() % upper;
        loop {
            let r = self.next_u32();
            let prod = (r as u64) * (upper as u64);
            let low = prod as u32;
            if low >= threshold {
                return (prod >> 32) as u32;
            }
        }
    }
}

impl RngCore for DeterministicRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    #[inline]
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.inner.fill_bytes(dest);
    }

    #[inline]
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand_core::Error> {
        self.inner.try_fill_bytes(dest)
    }
}
