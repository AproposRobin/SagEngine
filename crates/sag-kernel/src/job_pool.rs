//! Global & custom `crossbeam-deque` Work-Stealing [`JobPool`] shared across all
//! PIE `WorldInstance`s (`TDD-001` §2, `TDD-004` §2).

use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_deque::{Injector, Steal, Stealer, Worker};
use parking_lot::{Condvar, Mutex};

use crate::arena::{PagedFrameArena, DEFAULT_WORKER_ARENA_BYTES};

#[derive(Copy, Clone)]
struct StolenJobItem {
    task_idx: usize,
    exec_fn: unsafe fn(*const (), usize, usize),
    ctx_addr: usize,
    panic_slot_addr: usize,
    remaining_addr: usize,
}

struct PoolShared {
    injector: Injector<StolenJobItem>,
    stealers: Vec<Stealer<StolenJobItem>>,
    wake_lock: Mutex<u64>,
    wake_cvar: Condvar,
    done_lock: Mutex<()>,
    done_cvar: Condvar,
    shutdown: AtomicBool,
}

impl PoolShared {
    fn pop_next_item(&self, local: Option<&Worker<StolenJobItem>>) -> Option<StolenJobItem> {
        if let Some(w) = local {
            if let Some(item) = w.pop() {
                return Some(item);
            }
        }
        loop {
            match self.injector.steal() {
                Steal::Success(item) => return Some(item),
                Steal::Empty => break,
                Steal::Retry => std::hint::spin_loop(),
            }
        }
        for stealer in &self.stealers {
            loop {
                match stealer.steal() {
                    Steal::Success(item) => return Some(item),
                    Steal::Empty => break,
                    Steal::Retry => std::hint::spin_loop(),
                }
            }
        }
        None
    }

    fn execute_item(&self, worker_slot: usize, item: StolenJobItem) {
        let res = catch_unwind(AssertUnwindSafe(|| unsafe {
            (item.exec_fn)(item.ctx_addr as *const (), worker_slot, item.task_idx);
        }));

        if let Err(payload) = res {
            // SAFETY: `panic_slot_addr` points to a valid `Mutex<Option<Box<dyn Any + Send>>>`
            // kept alive on the caller's stack until `remaining` reaches 0.
            let panic_mutex =
                unsafe { &*(item.panic_slot_addr as *const Mutex<Option<Box<dyn Any + Send>>>) };
            let mut guard = panic_mutex.lock();
            if guard.is_none() {
                *guard = Some(payload);
            }
        }

        // Final access to the caller's stack frame (`Release` synchronizes-with caller's `Acquire`).
        let prev = unsafe {
            let rem = &*(item.remaining_addr as *const AtomicUsize);
            rem.fetch_sub(1, Ordering::AcqRel)
        };
        if prev == 1 {
            let _g = self.done_lock.lock();
            self.done_cvar.notify_all();
        }
    }
}

/// Work-stealing thread pool (`crossbeam-deque` + `parking_lot`) with per-worker paged scratch arenas.
///
/// Shared across all active PIE `WorldInstance`s so Multi-Window PIE never oversubscribes OS threads.
pub struct JobPool {
    total_threads: usize,
    shared: Arc<PoolShared>,
    dispatch_lock: Mutex<()>,
    worker_arenas: Vec<Mutex<PagedFrameArena>>,
    overflow_arenas: Mutex<Vec<PagedFrameArena>>,
    overflow_high_water: AtomicUsize,
    handles: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for JobPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JobPool")
            .field("total_threads", &self.total_threads)
            .field("background_workers", &self.handles.len())
            .finish()
    }
}

impl Default for JobPool {
    fn default() -> Self {
        Self::new()
    }
}

impl JobPool {
    /// Returns the process-wide shared [`JobPool`] (`N = available_parallelism` total participating threads).
    pub fn global() -> &'static Self {
        static GLOBAL_POOL: OnceLock<JobPool> = OnceLock::new();
        GLOBAL_POOL.get_or_init(Self::new)
    }

    /// Creates a `JobPool` sized to hardware parallelism (`available_parallelism`, minimum 1).
    pub fn new() -> Self {
        let hw = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self::with_threads(hw.max(1))
    }

    /// Creates a `JobPool` with an exact `total_threads` count (`1` = single-threaded inline execution,
    /// `N > 1` = caller thread + `N - 1` background work-stealing threads).
    pub fn with_threads(total_threads: usize) -> Self {
        let total = total_threads.max(1);
        let bg_workers = total - 1;

        let mut local_workers = Vec::with_capacity(bg_workers);
        let mut stealers = Vec::with_capacity(bg_workers);
        for _ in 0..bg_workers {
            let w = Worker::new_fifo();
            stealers.push(w.stealer());
            local_workers.push(w);
        }

        let shared = Arc::new(PoolShared {
            injector: Injector::new(),
            stealers,
            wake_lock: Mutex::new(0),
            wake_cvar: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });

        let mut worker_arenas = Vec::with_capacity(total);
        for _ in 0..total {
            worker_arenas.push(Mutex::new(PagedFrameArena::new(DEFAULT_WORKER_ARENA_BYTES)));
        }

        let hw_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let allow_warm_spin = total <= hw_threads;

        let mut handles = Vec::with_capacity(bg_workers);
        for (idx, worker_deque) in local_workers.into_iter().enumerate() {
            let worker_slot = idx + 1;
            let shared_ref = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("sag-worker-{worker_slot}"))
                .spawn(move || {
                    let mut seen_epoch = 0u64;
                    'worker_loop: loop {
                        if let Some(item) = shared_ref.pop_next_item(Some(&worker_deque)) {
                            shared_ref.execute_item(worker_slot, item);
                            continue;
                        }
                        if shared_ref.shutdown.load(Ordering::Acquire) {
                            break 'worker_loop;
                        }
                        // Keep non-oversubscribed workers warm in user space for up to 800 us
                        // between DAG stages using 8x `PAUSE` bursts so SMT sibling hyperthreads
                        // yield execution resources to active threads while avoiding kernel syscalls.
                        if allow_warm_spin {
                            let spin_deadline = Instant::now() + Duration::from_micros(800);
                            'spin: loop {
                                for _ in 0..32 {
                                    if shared_ref.shutdown.load(Ordering::Acquire) {
                                        break 'worker_loop;
                                    }
                                    if !shared_ref.injector.is_empty() {
                                        continue 'worker_loop;
                                    }
                                    for _ in 0..8 {
                                        std::hint::spin_loop();
                                    }
                                }
                                if Instant::now() >= spin_deadline {
                                    break 'spin;
                                }
                            }
                        }
                        let mut guard = shared_ref.wake_lock.lock();
                        if shared_ref.shutdown.load(Ordering::Acquire) {
                            break 'worker_loop;
                        }
                        // Re-check injector under lock before sleeping to prevent lost wakeups.
                        if !shared_ref.injector.is_empty() {
                            continue 'worker_loop;
                        }
                        if *guard == seen_epoch {
                            shared_ref.wake_cvar.wait(&mut guard);
                        }
                        seen_epoch = *guard;
                        if shared_ref.shutdown.load(Ordering::Acquire) {
                            break 'worker_loop;
                        }
                    }
                })
                .expect("failed to spawn sag-kernel worker thread");
            handles.push(handle);
        }

        Self {
            total_threads: total,
            shared,
            dispatch_lock: Mutex::new(()),
            worker_arenas,
            overflow_arenas: Mutex::new(Vec::new()),
            overflow_high_water: AtomicUsize::new(0),
            handles,
        }
    }

    /// Total participating threads (`1` caller + `total_threads - 1` background workers).
    #[inline]
    pub fn thread_count(&self) -> usize {
        self.total_threads
    }

    /// Resets all per-worker `PagedFrameArena`s at frame/tick boundaries.
    pub fn reset_worker_arenas(&self) {
        for arena in &self.worker_arenas {
            arena.lock().reset();
        }
        for arena in self.overflow_arenas.lock().iter_mut() {
            arena.reset();
        }
    }

    /// Aggregate peak bytes used across all per-worker `PagedFrameArena`s.
    pub fn worker_arena_high_water_bytes(&self) -> usize {
        let base: usize = self
            .worker_arenas
            .iter()
            .map(|a| a.lock().high_water_mark())
            .sum();
        base.saturating_add(self.overflow_high_water.load(Ordering::Relaxed))
    }

    /// Borrows the per-worker [`PagedFrameArena`] assigned to `worker_slot` (falling back to a
    /// pooled re-entrant scratch arena if `worker_slot` is already borrowed on this thread).
    pub fn with_worker_arena<R>(
        &self,
        worker_slot: usize,
        f: impl FnOnce(&mut PagedFrameArena) -> R,
    ) -> R {
        let idx = worker_slot % self.worker_arenas.len();
        if let Some(mut guard) = self.worker_arenas[idx].try_lock() {
            return f(&mut guard);
        }
        let mut fallback = self
            .overflow_arenas
            .lock()
            .pop()
            .unwrap_or_else(|| PagedFrameArena::new(DEFAULT_WORKER_ARENA_BYTES));
        let out = f(&mut fallback);
        self.overflow_high_water
            .fetch_max(fallback.high_water_mark(), Ordering::Relaxed);
        fallback.reset();
        self.overflow_arenas.lock().push(fallback);
        out
    }

    /// Executes `task_count` independent work items `(worker_slot, task_idx)` across the work-stealing pool.
    ///
    /// Propagates panics cleanly back to the calling thread without poisoning or hanging workers.
    pub fn execute_tasks<F>(&self, task_count: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if task_count == 0 {
            return;
        }
        if self.total_threads <= 1 || task_count == 1 {
            for task_idx in 0..task_count {
                f(0, task_idx);
            }
            return;
        }

        // Serialize top-level batch dispatch if multiple callers share the global pool simultaneously;
        // if re-entered recursively on a worker thread (`try_lock` fails), execute inline deadlock-free.
        let Some(_dispatch_guard) = self.dispatch_lock.try_lock() else {
            for task_idx in 0..task_count {
                f(0, task_idx);
            }
            return;
        };

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            worker_slot: usize,
            task_idx: usize,
        ) {
            let closure = unsafe { &*(ctx as *const F) };
            closure(worker_slot, task_idx);
        }

        let remaining = AtomicUsize::new(task_count);
        let panic_slot: Mutex<Option<Box<dyn Any + Send>>> = Mutex::new(None);
        let ctx_addr = (&f as *const F) as usize;
        let panic_slot_addr = (&panic_slot as *const Mutex<Option<Box<dyn Any + Send>>>) as usize;
        let remaining_addr = (&remaining as *const AtomicUsize) as usize;

        for task_idx in 0..task_count {
            self.shared.injector.push(StolenJobItem {
                task_idx,
                exec_fn: trampoline::<F>,
                ctx_addr,
                panic_slot_addr,
                remaining_addr,
            });
        }

        {
            let mut epoch = self.shared.wake_lock.lock();
            *epoch = epoch.wrapping_add(1);
            if task_count > self.handles.len() {
                self.shared.wake_cvar.notify_all();
            } else {
                for _ in 0..(task_count - 1) {
                    self.shared.wake_cvar.notify_one();
                }
            }
        }

        // Caller thread (`worker_slot = 0`) participates in stealing until all tasks finish.
        while let Some(item) = self.shared.pop_next_item(None) {
            self.shared.execute_item(0, item);
        }

        if remaining.load(Ordering::Acquire) != 0 && self.total_threads <= std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) {
            let spin_deadline = Instant::now() + Duration::from_micros(500);
            'wait_spin: loop {
                for _ in 0..256 {
                    if remaining.load(Ordering::Acquire) == 0 {
                        break 'wait_spin;
                    }
                    std::hint::spin_loop();
                }
                if Instant::now() >= spin_deadline {
                    break;
                }
            }
        }

        if remaining.load(Ordering::Acquire) != 0 {
            let mut done_guard = self.shared.done_lock.lock();
            while remaining.load(Ordering::Acquire) != 0 {
                self.shared.done_cvar.wait(&mut done_guard);
            }
        }

        if let Some(panic_payload) = panic_slot.into_inner() {
            resume_unwind(panic_payload);
        }
    }

    /// Splits `slice` into contiguous batches of at least `min_grain` elements and processes them
    /// in parallel via `f(worker_slot, start_index, sub_slice)`.
    pub fn par_chunks_mut<T, F>(&self, slice: &mut [T], min_grain: usize, f: F)
    where
        T: Send,
        F: Fn(usize, usize, &mut [T]) + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return;
        }
        let grain = min_grain.max(1);
        if self.total_threads <= 1 || len <= grain {
            f(0, 0, slice);
            return;
        }

        let num_tasks = len.div_ceil(grain);
        let base_addr = slice.as_mut_ptr() as usize;

        self.execute_tasks(num_tasks, |worker_slot, task_idx| {
            let start = task_idx * grain;
            let end = (start + grain).min(len);
            let sub_len = end - start;
            if sub_len > 0 {
                // SAFETY: Every `task_idx` maps to a strictly disjoint `[start..end]` sub-range
                // of `slice`, and `execute_tasks` blocks until all tasks finish before returning.
                let sub_slice = unsafe {
                    let ptr = (base_addr as *mut T).add(start);
                    std::slice::from_raw_parts_mut(ptr, sub_len)
                };
                f(worker_slot, start, sub_slice);
            }
        });
    }

    /// Parallel map-reduce over `0..len` in grain-sized chunks, combining per-chunk results
    /// in **strictly deterministic ascending chunk order (`0..num_tasks`)** so non-commutative
    /// reductions are still 100% bit-identical across `1..32` threads!
    pub fn par_map_chunks_deterministic<R, MapFn>(&self, len: usize, min_grain: usize, map_fn: MapFn) -> Vec<R>
    where
        R: Send,
        MapFn: Fn(usize, std::ops::Range<usize>) -> R + Sync,
    {
        if len == 0 {
            return Vec::new();
        }
        let grain = min_grain.max(1);
        let num_tasks = len.div_ceil(grain);
        if self.total_threads <= 1 || num_tasks == 1 {
            let mut out = Vec::with_capacity(num_tasks);
            for task_idx in 0..num_tasks {
                let start = task_idx * grain;
                let end = (start + grain).min(len);
                out.push(map_fn(0, start..end));
            }
            return out;
        }

        let mut slots: Vec<Option<R>> = (0..num_tasks).map(|_| None).collect();
        let slots_addr = slots.as_mut_ptr() as usize;

        self.execute_tasks(num_tasks, |worker_slot, task_idx| {
            let start = task_idx * grain;
            let end = (start + grain).min(len);
            let val = map_fn(worker_slot, start..end);
            // SAFETY: Each `task_idx` writes exclusively to its own disjoint `slots[task_idx]`.
            unsafe {
                let slot_ptr = (slots_addr as *mut Option<R>).add(task_idx);
                *slot_ptr = Some(val);
            }
        });

        slots
            .into_iter()
            .map(|opt| opt.expect("every task slot must be populated"))
            .collect()
    }
}

impl Drop for JobPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut epoch = self.shared.wake_lock.lock();
            *epoch = epoch.wrapping_add(1);
            self.shared.wake_cvar.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}
