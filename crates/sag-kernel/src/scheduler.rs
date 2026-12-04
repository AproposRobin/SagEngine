//! Deterministic 8-stage parallel DAG scheduler, `ComponentId(u16)` bitsets,
//! topological `before`/`after` ordering, and deterministic [`DeterministicCommandQueue`].

use std::any::TypeId;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use thiserror::Error;

/// Canonical 8-stage execution groups for each Sagittarius Engine frame/tick.
///
/// Variant declaration order defines the strict inter-group execution order.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum TickGroup {
    /// Stage 1 (`BusAndNetIngest`): Applies atomic `sag-bus` commits, ready streaming tickets, and net ingress.
    BusIngest,
    /// Stage 2 (`FixedSimPre`): Advances ns clock, `Possess` seq, and routes `InputFrame -> PawnInputState`.
    FixedSimPre,
    /// Stage 3 (`FixedSimBlueprints`): Executes Tier-1 flat bytecode blueprints across parallel chunks.
    FixedSimBlueprints,
    /// Stage 4 (`FixedSimPlugins`): Executes Tier-2/3 WASM (`SagColumnView`) / Dylib / StaticNative systems.
    FixedSimPlugins,
    /// Stage 5 (`FixedSimPhysics`): Steps `PhysicsBackend` (`SharedStaticPhysics` + dynamic islands + KCC + `SpatialGrid`).
    FixedSimPhysics,
    /// Stage 6 (`HierarchyAndAnimSync`): Dirty-driven parallel depth-bucketed `LocalTransform -> GlobalTransform` + sockets.
    HierarchySync,
    /// Stage 7 (`ReplicationAndObs`): Commits CoW snapshot, parallel AOI delta encode, WAL flush, and `prof` digest.
    ReplicationAndObs,
    /// Stage 8 (`RenderAndAudioExtract`): Camera-relative (`RTE`) `lerp/slerp(prev, curr, alpha)` delta scatter.
    RenderExtract,
}

#[allow(non_upper_case_globals)]
impl TickGroup {
    /// v2.0 Stage 1 alias (`TDD-001` §2 / `XDRIFT-07`).
    pub const BusAndNetIngest: TickGroup = TickGroup::BusIngest;
    /// v2.0 Stage 6 alias (`TDD-001` §2).
    pub const HierarchyAndAnimSync: TickGroup = TickGroup::HierarchySync;
    /// v2.0 Stage 8 alias (`TDD-001` §2).
    pub const RenderAndAudioExtract: TickGroup = TickGroup::RenderExtract;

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

/// Compact bitset covering up to `65,536` dynamic `ComponentId(u16)`s (`0..=65535`).
///
/// Stores the first `512` component IDs inline on the stack (`SmallVec<[u64; 8]>`) and grows
/// seamlessly up to `1,024` `u64` words (`65,536` bits) with O(words) bitwise conflict checks.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ComponentBitset {
    words: SmallVec<[u64; 8]>,
}

impl ComponentBitset {
    #[inline]
    pub fn new() -> Self {
        Self {
            words: SmallVec::new(),
        }
    }

    #[inline]
    pub fn insert(&mut self, component_id: u16) {
        let word_idx = (component_id as usize) >> 6;
        let bit_idx = (component_id as usize) & 63;
        if self.words.len() <= word_idx {
            self.words.resize(word_idx + 1, 0);
        }
        self.words[word_idx] |= 1u64 << bit_idx;
    }

    #[inline]
    pub fn with(mut self, component_id: u16) -> Self {
        self.insert(component_id);
        self
    }

    #[inline]
    pub fn contains(&self, component_id: u16) -> bool {
        let word_idx = (component_id as usize) >> 6;
        let bit_idx = (component_id as usize) & 63;
        self.words
            .get(word_idx)
            .is_some_and(|&w| (w & (1u64 << bit_idx)) != 0)
    }

    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        let len = self.words.len().min(other.words.len());
        for i in 0..len {
            if (self.words[i] & other.words[i]) != 0 {
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn is_subset_of(&self, superset: &Self) -> bool {
        for (i, &w) in self.words.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let sw = superset.words.get(i).copied().unwrap_or(0);
            if (w & !sw) != 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }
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

/// v2.0 `ComponentId(u16)` bitset system specification with `Without<T>` archetype disjointness
/// and explicit `.before()` / `.after()` topological ordering edges (`TDD-001` §2 / `TDD-004` §2).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DagSystemSpec {
    pub id: String,
    pub group: TickGroup,
    pub reads: ComponentBitset,
    pub writes: ComponentBitset,
    pub without: ComponentBitset,
    pub before: Vec<String>,
    pub after: Vec<String>,
    pub exclusive_world: bool,
}

impl DagSystemSpec {
    pub fn new(id: impl Into<String>, group: TickGroup) -> Self {
        Self {
            id: id.into(),
            group,
            reads: ComponentBitset::new(),
            writes: ComponentBitset::new(),
            without: ComponentBitset::new(),
            before: Vec::new(),
            after: Vec::new(),
            exclusive_world: false,
        }
    }

    pub fn read_id(mut self, cid: u16) -> Self {
        self.reads.insert(cid);
        self
    }

    pub fn write_id(mut self, cid: u16) -> Self {
        self.writes.insert(cid);
        self
    }

    pub fn without_id(mut self, cid: u16) -> Self {
        self.without.insert(cid);
        self
    }

    pub fn before(mut self, other_id: impl Into<String>) -> Self {
        self.before.push(other_id.into());
        self
    }

    pub fn after(mut self, other_id: impl Into<String>) -> Self {
        self.after.push(other_id.into());
        self
    }

    /// Returns `true` if `self` and `other` conflict on any component column unless proven
    /// disjoint by mutually exclusive `without` archetype filters!
    pub fn conflicts_with(&self, other: &Self) -> bool {
        if self.exclusive_world || other.exclusive_world {
            return true;
        }
        // Disjointness proof: if `self` requires a component (in reads or writes) that `other`
        // explicitly excludes in `other.without` (or vice versa), they never touch the same chunk!
        let self_disqualifies_other =
            self.reads.intersects(&other.without) || self.writes.intersects(&other.without);
        let other_disqualifies_self =
            other.reads.intersects(&self.without) || other.writes.intersects(&self.without);
        if self_disqualifies_other || other_disqualifies_self {
            return false;
        }

        self.writes.intersects(&other.writes)
            || self.writes.intersects(&other.reads)
            || other.writes.intersects(&self.reads)
    }
}

/// Error returned when explicit `before`/`after` system constraints form a cycle.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[error("TickDag dependency cycle detected in group {group:?} among systems: {cycle_ids:?}")]
pub struct DagCycleError {
    pub group: TickGroup,
    pub cycle_ids: Vec<String>,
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

    /// Compiles v2.0 `ComponentId(u16)` [`DagSystemSpec`]s using Kahn topological sorting +
    /// conflict-free level batching, detecting cycles in explicit `before`/`after` edges.
    pub fn compile_specs(specs: &[DagSystemSpec]) -> Result<Vec<ExecutionStage>, DagCycleError> {
        let mut by_group: BTreeMap<TickGroup, Vec<&DagSystemSpec>> = BTreeMap::new();
        for spec in specs {
            by_group.entry(spec.group).or_default().push(spec);
        }

        let mut stages = Vec::new();
        for (group, group_specs) in by_group {
            let n = group_specs.len();
            let mut id_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
            for (idx, s) in group_specs.iter().enumerate() {
                id_to_idx.insert(s.id.as_str(), idx);
            }

            let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
            let mut indegree: Vec<usize> = vec![0; n];

            // 1. Explicit `before` and `after` edges
            for (u, s) in group_specs.iter().enumerate() {
                for b_id in &s.before {
                    if let Some(&v) = id_to_idx.get(b_id.as_str()) {
                        if u != v && adj[u].insert(v) {
                            indegree[v] += 1;
                        }
                    } else if b_id == &s.id {
                        return Err(DagCycleError {
                            group,
                            cycle_ids: vec![s.id.clone()],
                        });
                    }
                }
                for a_id in &s.after {
                    if let Some(&prev) = id_to_idx.get(a_id.as_str()) {
                        if prev != u && adj[prev].insert(u) {
                            indegree[u] += 1;
                        }
                    } else if a_id == &s.id {
                        return Err(DagCycleError {
                            group,
                            cycle_ids: vec![s.id.clone()],
                        });
                    }
                }
            }

            // First verify explicit constraints are acyclic via Kahn check before adding implicit order edges.
            {
                let mut temp_in = indegree.clone();
                let mut ready: Vec<usize> = (0..n).filter(|&i| temp_in[i] == 0).collect();
                let mut visited = 0usize;
                while let Some(u) = ready.pop() {
                    visited += 1;
                    for &v in &adj[u] {
                        temp_in[v] -= 1;
                        if temp_in[v] == 0 {
                            ready.push(v);
                        }
                    }
                }
                if visited < n {
                    let cycle_ids = (0..n)
                        .filter(|&i| temp_in[i] > 0)
                        .map(|i| group_specs[i].id.clone())
                        .collect();
                    return Err(DagCycleError { group, cycle_ids });
                }
            }

            // Derive topological order respecting explicit edges (ties broken by input slice order),
            // then pack conflicting systems into strictly subsequent parallel batches!
            let mut ordered_indices = Vec::with_capacity(n);
            let mut ready_set: BTreeSet<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
            while let Some(u) = ready_set.pop_first() {
                ordered_indices.push(u);
                for &v in &adj[u] {
                    indegree[v] -= 1;
                    if indegree[v] == 0 {
                        ready_set.insert(v);
                    }
                }
            }

            let mut batches: Vec<Vec<usize>> = Vec::new();
            let mut sys_batch = vec![0usize; n];
            for &u in &ordered_indices {
                let spec_u = group_specs[u];
                let mut earliest = 0usize;

                // Must run strictly after any explicit predecessor AND any earlier conflicting system.
                for (b_idx, batch) in batches.iter().enumerate() {
                    let has_conflict_or_dep = batch.iter().any(|&prev| {
                        adj[prev].contains(&u) || spec_u.conflicts_with(group_specs[prev])
                    });
                    if has_conflict_or_dep {
                        earliest = b_idx + 1;
                    }
                }
                // Also check transitive explicit dependencies just in case
                for (prev, neighbors) in adj.iter().enumerate() {
                    if neighbors.contains(&u) && ordered_indices.iter().take_while(|&&x| x != u).any(|&x| x == prev) {
                        earliest = earliest.max(sys_batch[prev] + 1);
                    }
                }

                if earliest >= batches.len() {
                    batches.resize_with(earliest + 1, Vec::new);
                }
                batches[earliest].push(u);
                sys_batch[u] = earliest;
            }

            for batch in batches {
                if !batch.is_empty() {
                    stages.push(ExecutionStage {
                        group,
                        system_ids: batch.into_iter().map(|i| group_specs[i].id.clone()).collect(),
                    });
                }
            }
        }

        Ok(stages)
    }
}

/// Deterministic sort key for parallel structural ECS command merging (`TDD-001` §2 / `TDD-004` §2).
///
/// Guarantees that structural world mutations (`spawn`, `despawn`, `insert`, `Possess`) recorded
/// across `1` to `32` worker threads apply in **100% bit-identical order**.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct CommandSortKey {
    pub system_idx: u16,
    pub chunk_key: u32,
    pub row_idx: u16,
    pub local_seq: u32,
}

impl CommandSortKey {
    #[inline]
    pub const fn new(system_idx: u16, chunk_key: u32, row_idx: u16, local_seq: u32) -> Self {
        Self {
            system_idx,
            chunk_key,
            row_idx,
            local_seq,
        }
    }
}

/// Thread-local / per-worker command collector merged deterministically at stage barriers.
#[derive(Debug)]
pub struct DeterministicCommandQueue<Cmd> {
    shards: Vec<parking_lot::Mutex<Vec<(CommandSortKey, Cmd)>>>,
}

impl<Cmd: Send> DeterministicCommandQueue<Cmd> {
    /// Creates a sharded command queue for up to `max_workers` concurrent threads.
    pub fn with_workers(max_workers: usize) -> Self {
        let count = max_workers.max(1);
        let mut shards = Vec::with_capacity(count);
        for _ in 0..count {
            shards.push(parking_lot::Mutex::new(Vec::new()));
        }
        Self { shards }
    }

    /// Appends a command from `worker_slot` tagged with its canonical `CommandSortKey`.
    #[inline]
    pub fn push(&self, worker_slot: usize, key: CommandSortKey, cmd: Cmd) {
        let idx = worker_slot % self.shards.len();
        self.shards[idx].lock().push((key, cmd));
    }

    /// Drains all worker shards and sorts commands strictly by [`CommandSortKey`].
    pub fn drain_deterministic(&self) -> Vec<(CommandSortKey, Cmd)> {
        let mut merged = Vec::new();
        for shard in &self.shards {
            let mut guard = shard.lock();
            merged.append(&mut *guard);
        }
        merged.sort_by_key(|(ka, _)| *ka);
        merged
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

/// Compact AI-readable per-tick performance digest (`sag-kernel::prof`).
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
