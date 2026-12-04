//! Lock-free / zero-allocation 256-tick rolling telemetry (`p50 / p95 / p99 / max`),
//! Chrome Trace JSON exporter, and `.sag_cache/crash_last.json` flight recorder (`TDD-001` §5).

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::scheduler::{FramePerfDigest, SystemTiming, TickGroup};

/// Rolling window capacity in ticks (`256` frames ≈ `4.27 s` @ 60 Hz).
pub const PROF_RING_LEN: usize = 256;

/// Computed rolling percentiles for a single CPU system or GPU pass.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollingStats {
    pub last_us: u64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
    pub mean_us: u64,
    pub sample_count: usize,
}

/// Pre-allocated 256-tick ring buffer computing true rolling percentiles with zero heap allocations.
#[derive(Clone, Debug)]
pub struct SystemRingBuffer {
    pub group: TickGroup,
    pub budget_us: u64,
    samples: [u64; PROF_RING_LEN],
    cursor: usize,
    filled: usize,
    last_us: u64,
}

impl SystemRingBuffer {
    pub fn new(group: TickGroup, budget_us: u64) -> Self {
        Self {
            group,
            budget_us,
            samples: [0u64; PROF_RING_LEN],
            cursor: 0,
            filled: 0,
            last_us: 0,
        }
    }

    #[inline]
    pub fn record(&mut self, duration_us: u64) {
        self.samples[self.cursor] = duration_us;
        self.cursor = (self.cursor + 1) & (PROF_RING_LEN - 1);
        if self.filled < PROF_RING_LEN {
            self.filled += 1;
        }
        self.last_us = duration_us;
    }

    /// Computes exact rolling `p50 / p95 / p99 / max / mean` over `[0..filled]` on the stack (`< 5 us`).
    pub fn stats(&self) -> RollingStats {
        if self.filled == 0 {
            return RollingStats::default();
        }
        let mut scratch = [0u64; PROF_RING_LEN];
        let slice = &mut scratch[..self.filled];
        slice.copy_from_slice(&self.samples[..self.filled]);
        slice.sort_unstable();

        let sum: u128 = slice.iter().map(|&v| v as u128).sum();
        let mean_us = (sum / (self.filled as u128)) as u64;
        let idx_at = |pct: usize| -> usize {
            ((self.filled - 1) * pct) / 100
        };

        RollingStats {
            last_us: self.last_us,
            p50_us: slice[idx_at(50)],
            p95_us: slice[idx_at(95)],
            p99_us: slice[idx_at(99)],
            max_us: slice[self.filled - 1],
            mean_us,
            sample_count: self.filled,
        }
    }
}

/// Chrome Trace (`chrome://tracing` / Perfetto) span event.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChromeTraceEvent {
    pub name: String,
    pub cat: String,
    pub ph: &'static str,
    pub ts: u64,
    pub dur: u64,
    pub pid: u32,
    pub tid: u32,
}

/// Crash / trap flight-recorder dump written atomically to `.sag_cache/crash_last.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrashFlightReport {
    pub tick: u64,
    pub subsystem: String,
    pub reason: String,
    pub state_hash_hex: Option<String>,
    pub recent_perf: Option<FramePerfDigest>,
}

impl CrashFlightReport {
    /// Writes this crash report atomically (`temp` + `rename`) into `path`.
    pub fn write_atomic(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        if std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path)?;
        }
        Ok(())
    }
}

/// Engine-wide 256-tick rolling telemetry tracker (`sag-kernel::prof`).
#[derive(Clone, Debug, Default)]
pub struct RollingProfiler {
    rings: BTreeMap<String, SystemRingBuffer>,
    trace_events: Vec<ChromeTraceEvent>,
    max_trace_events: usize,
    timeline_cursor_us: u64,
}

impl RollingProfiler {
    pub fn new() -> Self {
        Self::with_trace_capacity(4096)
    }

    pub fn with_trace_capacity(max_trace_events: usize) -> Self {
        Self {
            rings: BTreeMap::new(),
            trace_events: Vec::new(),
            max_trace_events,
            timeline_cursor_us: 0,
        }
    }

    /// Records one execution sample for `system_id` and returns its updated [`SystemTiming`] (with true rolling `p99_us`).
    pub fn record_system(
        &mut self,
        system_id: &str,
        group: TickGroup,
        duration_us: u64,
        budget_us: u64,
    ) -> SystemTiming {
        let st = if let Some(ring) = self.rings.get_mut(system_id) {
            ring.group = group;
            ring.budget_us = budget_us;
            ring.record(duration_us);
            ring.stats()
        } else {
            let mut ring = SystemRingBuffer::new(group, budget_us);
            ring.record(duration_us);
            let st = ring.stats();
            self.rings.insert(system_id.to_string(), ring);
            st
        };

        if self.max_trace_events > 0 {
            if self.trace_events.len() >= self.max_trace_events {
                let drop_n = self.max_trace_events / 4;
                self.trace_events.drain(0..drop_n.max(1));
            }
            self.trace_events.push(ChromeTraceEvent {
                name: system_id.to_string(),
                cat: format!("{group:?}"),
                ph: "X",
                ts: self.timeline_cursor_us,
                dur: duration_us,
                pid: 1,
                tid: 1,
            });
            self.timeline_cursor_us = self.timeline_cursor_us.saturating_add(duration_us);
        }

        SystemTiming::new(system_id, group, duration_us, st.p99_us, budget_us)
    }

    /// Queries full [`RollingStats`] (`p50/p95/p99/max/mean`) for `system_id`.
    pub fn stats_for(&self, system_id: &str) -> Option<RollingStats> {
        self.rings.get(system_id).map(SystemRingBuffer::stats)
    }

    /// Builds a complete [`FramePerfDigest`] across all tracked systems in deterministic order.
    pub fn build_digest(
        &self,
        tick: u64,
        total_us: u64,
        arena_high_water_bytes: usize,
    ) -> FramePerfDigest {
        let mut systems = Vec::with_capacity(self.rings.len());
        for (name, ring) in &self.rings {
            let st = ring.stats();
            systems.push(SystemTiming::new(
                name.clone(),
                ring.group,
                st.last_us,
                st.p99_us,
                ring.budget_us,
            ));
        }
        FramePerfDigest {
            tick,
            total_us,
            arena_high_water_bytes,
            systems,
        }
    }

    /// Exports recorded spans in Chrome Trace Event Format (`chrome://tracing` / Perfetto).
    pub fn export_chrome_trace_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(&serde_json::json!({
            "traceEvents": self.trace_events,
        }))
    }
}
