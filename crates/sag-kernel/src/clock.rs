use serde::{Deserialize, Serialize};

/// Default fixed simulation frequency in Hertz (60 Hz).
pub const DEFAULT_FIXED_HZ: f32 = 60.0;

/// Default fixed timestep duration in seconds (`1.0 / 60.0`).
pub const DEFAULT_FIXED_DT: f32 = 1.0 / DEFAULT_FIXED_HZ;

/// Fixed-timestep accumulator clock for deterministic simulation stepping.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FixedClock {
    /// Fixed simulation step duration in seconds.
    pub fixed_dt: f32,
    /// Current monotonic simulation tick counter.
    pub tick: u64,
    /// Unconsumed real time accumulated toward the next fixed step.
    pub accumulator: f32,
}

impl Default for FixedClock {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FixedClock {
    /// Creates a new `FixedClock` configured at 60 Hz (`fixed_dt = 1.0 / 60.0`).
    #[inline]
    pub fn new() -> Self {
        Self {
            fixed_dt: DEFAULT_FIXED_DT,
            tick: 0,
            accumulator: 0.0,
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
        Self {
            fixed_dt,
            tick: 0,
            accumulator: 0.0,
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
        Self::with_fixed_dt(1.0 / hz)
    }

    /// Advances the accumulator by `real_dt` seconds and returns the number of
    /// fixed ticks to execute this frame.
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

        self.accumulator += real_dt;
        let mut steps = 0u32;
        while self.accumulator >= self.fixed_dt {
            self.accumulator -= self.fixed_dt;
            self.tick = self.tick.saturating_add(1);
            steps = steps.saturating_add(1);
        }
        steps
    }

    /// Advances the accumulator by `real_dt` seconds, capping the executed steps
    /// per call to `max_steps` to prevent spiral-of-death stalls.
    ///
    /// If the cap is reached, excess accumulated time is clamped to just below
    /// one `fixed_dt` so the simulation catches up cleanly without backlog spikes.
    pub fn advance_clamped(&mut self, real_dt: f32, max_steps: u32) -> u32 {
        if !real_dt.is_finite()
            || real_dt <= 0.0
            || !self.fixed_dt.is_finite()
            || self.fixed_dt <= 0.0
            || max_steps == 0
        {
            return 0;
        }

        self.accumulator += real_dt;
        let mut steps = 0u32;
        while self.accumulator >= self.fixed_dt && steps < max_steps {
            self.accumulator -= self.fixed_dt;
            self.tick = self.tick.saturating_add(1);
            steps += 1;
        }
        if steps == max_steps && self.accumulator >= self.fixed_dt {
            self.accumulator = 0.0;
        }
        steps
    }

    /// Resets `tick` and `accumulator` back to zero while preserving `fixed_dt`.
    #[inline]
    pub fn reset(&mut self) {
        self.tick = 0;
        self.accumulator = 0.0;
    }

    /// Returns the normalized interpolation factor `[0.0, 1.0)` between the
    /// previous and next fixed simulation ticks for rendering extraction.
    #[inline]
    pub fn alpha(&self) -> f32 {
        if !self.fixed_dt.is_finite() || self.fixed_dt <= 0.0 {
            return 0.0;
        }
        (self.accumulator / self.fixed_dt).clamp(0.0, 1.0)
    }

    /// Returns total simulated time elapsed in seconds (`tick * fixed_dt`).
    #[inline]
    pub fn elapsed_seconds(&self) -> f64 {
        self.tick as f64 * self.fixed_dt as f64
    }
}
