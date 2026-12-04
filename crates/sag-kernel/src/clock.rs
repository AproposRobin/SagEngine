//! Nanosecond-precision deterministic [`FixedClock`] with smooth `±2%` `ppm_adjust`
//! rate nudging (`TDD-001` §2, `TDD-006` D7).

use serde::{Deserialize, Serialize};

/// Nanoseconds per second (`1_000_000_000`).
pub const NANOS_PER_SEC: u64 = 1_000_000_000;

/// Default fixed simulation frequency in Hertz (60 Hz).
pub const DEFAULT_FIXED_HZ: f32 = 60.0;

/// Default fixed timestep duration in seconds (`1.0 / 60.0`).
pub const DEFAULT_FIXED_DT: f32 = 1.0 / DEFAULT_FIXED_HZ;

/// Default integer nanosecond step at 60 Hz (`16_666_667 ns`).
pub const DEFAULT_FIXED_STEP_NS: u64 = 16_666_667;

/// Maximum magnitude of smooth clock rate adjustment in parts-per-million (`±20_000 ppm` = `±2%`).
pub const MAX_PPM_ADJUST: i32 = 20_000;

fn default_step_ns() -> u64 {
    DEFAULT_FIXED_STEP_NS
}

/// Fixed-timestep accumulator clock for deterministic simulation stepping.
///
/// Uses integer `u64` nanoseconds internally (`step_ns`, `accum_ns`) to eliminate
/// `f32` subtraction drift across `120/144/240 Hz` displays while maintaining
/// `fixed_dt` and `accumulator` in sync for rendering & legacy callers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FixedClock {
    /// Fixed simulation step duration in seconds.
    pub fixed_dt: f32,
    /// Current monotonic simulation tick counter.
    pub tick: u64,
    /// Unconsumed real time accumulated toward the next fixed step (seconds).
    pub accumulator: f32,
    /// Nominal integer nanosecond step (`16_666_667 ns` @ 60 Hz).
    #[serde(default = "default_step_ns")]
    pub step_ns: u64,
    /// Unconsumed integer nanoseconds accumulated toward the next step.
    #[serde(default)]
    pub accum_ns: u64,
    /// Smooth network input-buffer pacing adjustment in parts-per-million (`[-20_000, +20_000]`).
    #[serde(default)]
    pub ppm_adjust: i32,
}

impl Default for FixedClock {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FixedClock {
    /// Creates a new `FixedClock` configured at 60 Hz (`16_666_667 ns`, `fixed_dt = 1.0 / 60.0`).
    #[inline]
    pub fn new() -> Self {
        Self {
            fixed_dt: DEFAULT_FIXED_DT,
            tick: 0,
            accumulator: 0.0,
            step_ns: DEFAULT_FIXED_STEP_NS,
            accum_ns: 0,
            ppm_adjust: 0,
        }
    }

    /// Creates a new `FixedClock` from an exact integer nanosecond step (`step_ns > 0`).
    #[inline]
    pub fn from_step_ns(step_ns: u64) -> Self {
        assert!(step_ns > 0, "step_ns must be > 0");
        Self {
            fixed_dt: (step_ns as f64 / NANOS_PER_SEC as f64) as f32,
            tick: 0,
            accumulator: 0.0,
            step_ns,
            accum_ns: 0,
            ppm_adjust: 0,
        }
    }

    /// Creates a new `FixedClock` with an explicit fixed timestep in seconds.
    ///
    /// # Panics
    /// Panics if `fixed_dt` is not finite or not strictly positive.
    #[inline]
    pub fn with_fixed_dt(fixed_dt: f32) -> Self {
        assert!(
            fixed_dt.is_finite() && fixed_dt > 0.0,
            "fixed_dt must be finite and > 0.0, got {fixed_dt}"
        );
        let step_ns = ((fixed_dt as f64) * (NANOS_PER_SEC as f64)).round().max(1.0) as u64;
        Self {
            fixed_dt,
            tick: 0,
            accumulator: 0.0,
            step_ns,
            accum_ns: 0,
            ppm_adjust: 0,
        }
    }

    /// Creates a new `FixedClock` from a simulation frequency in Hertz.
    ///
    /// # Panics
    /// Panics if `hz` is not finite or not strictly positive.
    #[inline]
    pub fn with_hz(hz: f32) -> Self {
        assert!(
            hz.is_finite() && hz > 0.0,
            "hz must be finite and > 0.0, got {hz}"
        );
        let step_ns = ((NANOS_PER_SEC as f64) / (hz as f64)).round().max(1.0) as u64;
        Self {
            fixed_dt: 1.0 / hz,
            tick: 0,
            accumulator: 0.0,
            step_ns,
            accum_ns: 0,
            ppm_adjust: 0,
        }
    }

    /// Sets the smooth clock rate adjustment in parts-per-million, clamped to `[-20_000, +20_000]` (`±2%`).
    ///
    /// Positive `ppm` nudges simulation cadence faster (consuming slightly fewer real ns per tick);
    /// negative `ppm` slows cadence slightly to let a depleted client input buffer recover.
    #[inline]
    pub fn set_ppm_adjust(&mut self, ppm: i32) {
        self.ppm_adjust = ppm.clamp(-MAX_PPM_ADJUST, MAX_PPM_ADJUST);
    }

    /// Returns the effective nanosecond threshold required to trigger one fixed tick after `ppm_adjust`.
    #[inline]
    pub fn effective_step_ns(&self) -> u64 {
        let base = if self.step_ns > 0 {
            self.step_ns
        } else if self.fixed_dt.is_finite() && self.fixed_dt > 0.0 {
            ((self.fixed_dt as f64) * (NANOS_PER_SEC as f64)).round().max(1.0) as u64
        } else {
            DEFAULT_FIXED_STEP_NS
        };
        if self.ppm_adjust == 0 {
            return base;
        }
        // Positive ppm = faster tick rate = smaller step threshold: `base * (1_000_000 - ppm) / 1_000_000`.
        let scale = (1_000_000_i64 - i64::from(self.ppm_adjust)).max(1) as u128;
        (((base as u128) * scale + 500_000) / 1_000_000).max(1) as u64
    }

    /// Advances the clock by exact integer `delta_ns` nanoseconds and returns the number of fixed ticks.
    pub fn advance_ns(&mut self, delta_ns: u64) -> u32 {
        if delta_ns == 0 {
            return 0;
        }
        let step = self.effective_step_ns();
        self.accum_ns = self.accum_ns.saturating_add(delta_ns);
        let steps_u64 = self.accum_ns / step;
        self.accum_ns %= step;
        let steps = steps_u64.min(u32::MAX as u64) as u32;
        self.tick = self.tick.saturating_add(u64::from(steps));
        self.sync_f32_mirror();
        steps
    }

    /// Advances the clock by `delta_ns` nanoseconds, capping executed steps to `max_steps`
    /// while **preserving sub-tick interpolation phase (`accum_ns % effective_step_ns`)** on clamp.
    pub fn advance_ns_clamped(&mut self, delta_ns: u64, max_steps: u32) -> u32 {
        if delta_ns == 0 || max_steps == 0 {
            return 0;
        }
        let step = self.effective_step_ns();
        self.accum_ns = self.accum_ns.saturating_add(delta_ns);
        let raw_steps = self.accum_ns / step;
        let steps = if raw_steps > u64::from(max_steps) {
            self.accum_ns %= step;
            max_steps
        } else {
            let s = raw_steps as u32;
            self.accum_ns -= u64::from(s) * step;
            s
        };
        self.tick = self.tick.saturating_add(u64::from(steps));
        self.sync_f32_mirror();
        steps
    }

    /// Advances the accumulator by `real_dt` seconds (converted to integer nanoseconds)
    /// and returns the number of fixed ticks to execute this frame.
    ///
    /// Non-finite or non-positive `real_dt` values are ignored and return `0`.
    pub fn advance(&mut self, real_dt: f32) -> u32 {
        if !real_dt.is_finite()
            || real_dt <= 0.0
            || !self.fixed_dt.is_finite()
            || self.fixed_dt <= 0.0
        {
            return 0;
        }
        self.sync_ns_if_desynced();
        let delta_ns = ((real_dt as f64) * (NANOS_PER_SEC as f64)).round() as u64;
        self.advance_ns(delta_ns)
    }

    /// Advances the accumulator by `real_dt` seconds, capping the executed steps
    /// per call to `max_steps` to prevent spiral-of-death stalls while preserving
    /// sub-tick interpolation phase (`accum_ns % effective_step_ns`).
    pub fn advance_clamped(&mut self, real_dt: f32, max_steps: u32) -> u32 {
        if !real_dt.is_finite()
            || real_dt <= 0.0
            || !self.fixed_dt.is_finite()
            || self.fixed_dt <= 0.0
            || max_steps == 0
        {
            return 0;
        }
        self.sync_ns_if_desynced();
        let delta_ns = ((real_dt as f64) * (NANOS_PER_SEC as f64)).round() as u64;
        self.advance_ns_clamped(delta_ns, max_steps)
    }

    /// Resets `tick`, `accum_ns`, `accumulator`, and `ppm_adjust` back to zero while preserving step duration.
    #[inline]
    pub fn reset(&mut self) {
        self.tick = 0;
        self.accum_ns = 0;
        self.accumulator = 0.0;
        self.ppm_adjust = 0;
    }

    /// Returns the normalized interpolation factor `[0.0, 1.0)` between the
    /// previous and next fixed simulation ticks for rendering extraction.
    #[inline]
    pub fn alpha(&self) -> f32 {
        let step = self.effective_step_ns();
        if !self.fixed_dt.is_finite() || self.fixed_dt <= 0.0 || step == 0 {
            return 0.0;
        }
        if self.accum_ns > 0 {
            ((self.accum_ns as f64) / (step as f64)).clamp(0.0, 1.0) as f32
        } else {
            (self.accumulator / self.fixed_dt).clamp(0.0, 1.0)
        }
    }

    /// Returns total nominal simulated nanoseconds elapsed (`tick * step_ns`).
    #[inline]
    pub fn elapsed_ns(&self) -> u128 {
        (self.tick as u128) * (self.step_ns as u128)
    }

    /// Returns total simulated time elapsed in seconds (`tick * fixed_dt`).
    #[inline]
    pub fn elapsed_seconds(&self) -> f64 {
        self.tick as f64 * self.fixed_dt as f64
    }

    #[inline]
    fn sync_f32_mirror(&mut self) {
        self.accumulator = ((self.accum_ns as f64) / (NANOS_PER_SEC as f64)) as f32;
    }

    #[inline]
    fn sync_ns_if_desynced(&mut self) {
        let current_f32_mirror = ((self.step_ns as f64) / (NANOS_PER_SEC as f64)) as f32;
        let matches_default_60hz = self.step_ns == DEFAULT_FIXED_STEP_NS
            && self.fixed_dt.to_bits() == DEFAULT_FIXED_DT.to_bits();
        if self.step_ns == 0
            || (self.fixed_dt.to_bits() != current_f32_mirror.to_bits() && !matches_default_60hz)
        {
            self.step_ns = ((self.fixed_dt as f64) * (NANOS_PER_SEC as f64))
                .round()
                .max(1.0) as u64;
        }
    }
}
