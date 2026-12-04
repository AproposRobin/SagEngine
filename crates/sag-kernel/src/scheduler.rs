use std::any::TypeId;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Canonical 8-stage execution groups for each Sagittarius Engine frame/tick.
///
/// Variant declaration order defines the strict inter-group execution order.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum TickGroup {
    /// Applies atomic `sag-bus` transactions, `HumanLocked` checks, config reloads, and raw input.
    BusIngest,
    /// Consumes `InputFrame` and advances deterministic tick and RNG state.
    FixedSimPre,
    /// Executes Tier-1 declarative logic blueprints across parallel archetype batches.
    FixedSimBlueprints,
    /// Executes Tier-2 WASM / native gameplay plugin systems via the read/write DAG.
    FixedSimPlugins,
    /// Runs deterministic physics and updates the spatial index.
    FixedSimPhysics,
    /// Performs depth-bucketed `LocalTransform` to `GlobalTransform` propagation.
    HierarchySync,
    /// Encodes/decodes replication deltas, commits CoW snapshots, and builds perf digests.
    ReplicationAndObs,
    /// Copies double-buffered render proxies for rendering and Director overlay.
    RenderExtract,
}

impl TickGroup {
    /// All tick groups in canonical execution order.
    pub const ALL: [TickGroup; 8] = [
        Self::BusIngest,
        Self::FixedSimPre,
        Self::FixedSimBlueprints,
        Self::FixedSimPlugins,
        Self::FixedSimPhysics,
        Self::HierarchySync,
        Self::ReplicationAndObs,
        Self::RenderExtract,
    ];
}

/// Component/resource access declaration for a scheduled system.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SystemAccess {
    /// Component or resource `TypeId`s read immutably by this system.
    pub reads: Vec<TypeId>,
    /// Component or resource `TypeId`s mutated exclusively by this system.
    pub writes: Vec<TypeId>,
}

impl SystemAccess {
    /// Creates an empty `SystemAccess` with no reads or writes.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a read access for component/resource `T`.
    #[inline]
    pub fn read<T: 'static>(mut self) -> Self {
        let id = TypeId::of::<T>();
        if !self.reads.contains(&id) {
            self.reads.push(id);
        }
        self
    }

    /// Adds a write access for component/resource `T`.
    #[inline]
    pub fn write<T: 'static>(mut self) -> Self {
        let id = TypeId::of::<T>();
        if !self.writes.contains(&id) {
            self.writes.push(id);
        }
        self
    }

    /// Returns `true` if `self` and `other` have any read-write or write-write
    /// access conflict that prevents parallel execution.
    pub fn conflicts_with(&self, other: &Self) -> bool {
        let self_writes_conflict = self
            .writes
            .iter()
            .any(|w| other.reads.contains(w) || other.writes.contains(w));
        if self_writes_conflict {
            return true;
        }
        other.writes.iter().any(|w| self.reads.contains(w))
    }
}

/// Metadata describing a system for DAG compilation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SystemDescriptor {
    /// Stable unique identifier for the system.
    pub id: String,
    /// Tick group in which the system executes.
    pub group: TickGroup,
    /// Read/write data dependencies used for parallel batching.
    pub access: SystemAccess,
}

/// A single parallelizable batch of non-conflicting systems within a [`TickGroup`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExecutionStage {
    /// Tick group this batch belongs to.
    pub group: TickGroup,
    /// System IDs that may execute concurrently in this stage, in deterministic order.
    pub system_ids: Vec<String>,
}

/// Deterministic read/write dependency DAG compiler.
#[derive(Clone, Copy, Debug, Default)]
pub struct TickDag;

impl TickDag {
    /// Compiles `systems` into an ordered sequence of parallel [`ExecutionStage`] batches.
    ///
    /// - Groups are emitted in canonical [`TickGroup`] order (`BusIngest` .. `RenderExtract`).
    /// - Within each group, non-conflicting systems are packed greedily into the
    ///   earliest batch that preserves all read-write / write-write ordering from
    ///   the input descriptor slice.
    /// - Uses `BTreeMap` exclusively to guarantee deterministic iteration order.
    pub fn compile(systems: &[SystemDescriptor]) -> Vec<ExecutionStage> {
        let mut by_group: BTreeMap<TickGroup, Vec<&SystemDescriptor>> = BTreeMap::new();
        for sys in systems {
            by_group.entry(sys.group).or_default().push(sys);
        }

        let mut stages = Vec::new();
        for (group, group_systems) in by_group {
            let mut batches: Vec<Vec<&SystemDescriptor>> = Vec::new();

            for sys in group_systems {
                let mut earliest_batch = 0usize;
                for (batch_idx, batch) in batches.iter().enumerate() {
                    if batch
                        .iter()
                        .any(|existing| sys.access.conflicts_with(&existing.access))
                    {
                        earliest_batch = batch_idx + 1;
                    }
                }

                if earliest_batch == batches.len() {
                    batches.push(vec![sys]);
                } else {
                    batches[earliest_batch].push(sys);
                }
            }

            for batch in batches {
                stages.push(ExecutionStage {
                    group,
                    system_ids: batch.into_iter().map(|s| s.id.clone()).collect(),
                });
            }
        }

        tracing::trace!(
            system_count = systems.len(),
            stage_count = stages.len(),
            "Compiled TickDag execution stages"
        );

        stages
    }
}

/// Per-system timing and budget telemetry for a single simulation tick/frame.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SystemTiming {
    /// System identifier.
    pub system_id: String,
    /// Execution group of the system.
    pub group: TickGroup,
    /// Last measured duration in microseconds.
    pub last_us: u64,
    /// Rolling 99th-percentile duration in microseconds.
    pub p99_us: u64,
    /// Configured performance budget in microseconds (`0` if unbudgeted).
    pub budget_us: u64,
    /// Whether this system exceeded its budget.
    pub over_budget: bool,
}

impl SystemTiming {
    /// Constructs a [`SystemTiming`] record, computing `over_budget` when `budget_us > 0`.
    pub fn new(
        system_id: impl Into<String>,
        group: TickGroup,
        last_us: u64,
        p99_us: u64,
        budget_us: u64,
    ) -> Self {
        let over_budget = budget_us > 0 && last_us > budget_us;
        Self {
            system_id: system_id.into(),
            group,
            last_us,
            p99_us,
            budget_us,
            over_budget,
        }
    }
}

/// Compact AI-readable per-tick performance digest (`sag-prof`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FramePerfDigest {
    /// Simulation tick number associated with this digest.
    pub tick: u64,
    /// Total frame/tick execution time in microseconds.
    pub total_us: u64,
    /// Peak scratch arena usage observed in bytes.
    pub arena_high_water_bytes: usize,
    /// Per-system timing breakdown.
    pub systems: Vec<SystemTiming>,
}

impl FramePerfDigest {
    /// Serializes this digest to compact JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Serializes this digest to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}
