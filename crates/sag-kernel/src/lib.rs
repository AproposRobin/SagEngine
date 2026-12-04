//! `sag-kernel` — Deterministic foundation for Sagittarius Engine.
//!
//! Provides core primitives shared across all simulation and runtime crates:
//! - [`FixedClock`]: fixed-step accumulator clock (60 Hz default).
//! - [`DeterministicRng`]: BLAKE3-seeded `ChaCha8Rng` per `(world_seed, tick, system_id)`.
//! - [`FrameArena`]: 64-byte aligned per-frame bump allocator with high-water tracking.
//! - [`hash_bytes`], [`hash_str_u64`], [`hash_str_u32`]: deterministic BLAKE3 hashing.
//! - [`TickDag`], [`TickGroup`], [`SystemAccess`], [`SystemDescriptor`], [`ExecutionStage`],
//!   [`SystemTiming`], [`FramePerfDigest`]: deterministic 8-stage parallel DAG scheduler and telemetry.

pub mod arena;
pub mod clock;
pub mod hash;
pub mod job_pool;
pub mod math;
pub mod prof;
pub mod rng;
pub mod scheduler;
pub mod slab;

pub use arena::{
    FrameArena, PagedFrameArena, ARENA_OVERFLOW_PAGE_BYTES, DEFAULT_WORKER_ARENA_BYTES,
};
pub use clock::{
    FixedClock, DEFAULT_FIXED_DT, DEFAULT_FIXED_HZ, DEFAULT_FIXED_STEP_NS, MAX_PPM_ADJUST,
    NANOS_PER_SEC,
};
pub use hash::{hash_bytes, hash_bytes_u64, hash_str_u32, hash_str_u64};
pub use job_pool::JobPool;
pub use prof::{
    ChromeTraceEvent, CrashFlightReport, RollingProfiler, RollingStats, SystemRingBuffer,
    PROF_RING_LEN,
};
pub use rng::DeterministicRng;
pub use scheduler::{
    CommandSortKey, ComponentBitset, DagCycleError, DagSystemSpec, DeterministicCommandQueue,
    ExecutionStage, FramePerfDigest, SystemAccess, SystemDescriptor, SystemTiming, TickDag,
    TickGroup,
};
pub use slab::{
    ChunkPage, ChunkSlabAllocator, LargeChunkPage, SlabStats, CHUNK_PAGE_BYTES,
    LARGE_CHUNK_PAGE_BYTES,
};

use thiserror::Error;

/// Errors returned by kernel primitives.
#[derive(Debug, Error)]
pub enum KernelError {
    /// Requested allocation exceeded a fixed-capacity arena.
    #[error("frame arena capacity exceeded: requested {requested} bytes (align {align}), {used}/{capacity} used")]
    ArenaCapacityExceeded {
        requested: usize,
        align: usize,
        used: usize,
        capacity: usize,
    },

    /// Invalid alignment passed to an allocator.
    #[error("invalid alignment {0}: must be a non-zero power of two")]
    InvalidAlignment(usize),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::any::TypeId;

    struct CompA;
    struct CompB;
    struct CompC;

    #[derive(Clone, Copy, Debug, PartialEq)]
    #[repr(align(16))]
    struct Aligned16 {
        v: [f32; 4],
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct ZstMarker;

    // -------------------------------------------------------------------------
    // FixedClock tests
    // -------------------------------------------------------------------------

    #[test]
    fn clock_defaults_to_60_hz() {
        let clock = FixedClock::new();
        assert!((clock.fixed_dt - (1.0 / 60.0)).abs() < 1e-7);
        assert_eq!(clock.tick, 0);
        assert_eq!(clock.accumulator, 0.0);
        assert_eq!(clock.alpha(), 0.0);
    }

    #[test]
    fn clock_advance_accumulates_and_steps_deterministically() {
        let mut clock = FixedClock::with_fixed_dt(0.0625); // 16 Hz, exact in binary float
        assert_eq!(clock.advance(0.03125), 0);
        assert_eq!(clock.tick, 0);
        assert_eq!(clock.accumulator, 0.03125);

        assert_eq!(clock.advance(0.046875), 1);
        assert_eq!(clock.tick, 1);
        assert_eq!(clock.accumulator, 0.015625);

        assert_eq!(clock.advance(0.171875), 3);
        assert_eq!(clock.tick, 4);
        assert_eq!(clock.accumulator, 0.0);
        assert_eq!(clock.elapsed_seconds(), 0.25);
    }

    #[test]
    fn clock_ignores_non_positive_or_non_finite_dt() {
        let mut clock = FixedClock::new();
        assert_eq!(clock.advance(0.0), 0);
        assert_eq!(clock.advance(-0.5), 0);
        assert_eq!(clock.advance(f32::NAN), 0);
        assert_eq!(clock.advance(f32::INFINITY), 0);
        assert_eq!(clock.advance(f32::NEG_INFINITY), 0);
        assert_eq!(clock.tick, 0);
        assert_eq!(clock.accumulator, 0.0);
    }

    #[test]
    fn clock_clamped_and_reset() {
        let mut clock = FixedClock::with_hz(60.0);
        assert_eq!(clock.step_ns, DEFAULT_FIXED_STEP_NS);
        let steps = clock.advance_clamped(1.0, 4);
        assert_eq!(steps, 4);
        assert_eq!(clock.tick, 4);
        assert_eq!(clock.step_ns, DEFAULT_FIXED_STEP_NS);
        assert!(clock.accum_ns < clock.effective_step_ns());
        assert!((0.0..=1.0).contains(&clock.alpha()));

        clock.reset();
        assert_eq!(clock.tick, 0);
        assert_eq!(clock.accum_ns, 0);
        assert_eq!(clock.accumulator, 0.0);
        assert_eq!(clock.step_ns, DEFAULT_FIXED_STEP_NS);
        assert!((clock.fixed_dt - (1.0 / 60.0)).abs() < 1e-7);
    }

    // -------------------------------------------------------------------------
    // DeterministicRng tests
    // -------------------------------------------------------------------------

    #[test]
    fn rng_is_identical_for_same_seed_tuple() {
        let mut a = DeterministicRng::from_seed(0xDEAD_BEEF, 42, 7);
        let mut b = DeterministicRng::from_seed(0xDEAD_BEEF, 42, 7);

        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
            assert_eq!(a.next_u32(), b.next_u32());
            assert_eq!(a.next_f32().to_bits(), b.next_f32().to_bits());
            assert_eq!(
                a.range_f32(-10.0, 25.0).to_bits(),
                b.range_f32(-10.0, 25.0).to_bits()
            );
        }
    }

    #[test]
    fn rng_diverges_on_different_seed_components() {
        let base = DeterministicRng::from_seed(1, 10, 100).next_u64();
        let diff_world = DeterministicRng::from_seed(2, 10, 100).next_u64();
        let diff_tick = DeterministicRng::from_seed(1, 11, 100).next_u64();
        let diff_sys = DeterministicRng::from_seed(1, 10, 101).next_u64();

        assert_ne!(base, diff_world);
        assert_ne!(base, diff_tick);
        assert_ne!(base, diff_sys);
    }

    #[test]
    fn rng_f32_and_range_bounds() {
        let mut rng = DeterministicRng::from_seed(99, 0, 1);
        for _ in 0..1000 {
            let f = rng.next_f32();
            assert!((0.0..1.0).contains(&f), "next_f32 out of [0,1): {f}");

            let r = rng.range_f32(-5.5, 12.25);
            assert!((-5.5..=12.25).contains(&r), "range_f32 out of bounds: {r}");

            let swapped = rng.range_f32(10.0, 2.0);
            assert!((2.0..=10.0).contains(&swapped));
        }

        assert_eq!(rng.range_f32(3.5, 3.5), 3.5);
        assert_eq!(rng.range_u32(0), 0);
        assert_eq!(rng.range_u32(1), 0);
    }

    // -------------------------------------------------------------------------
    // FrameArena tests
    // -------------------------------------------------------------------------

    #[test]
    fn arena_alignment_and_bump_offsets() {
        let mut arena = FrameArena::with_capacity(1024);
        assert_eq!(arena.bytes_used(), 0);
        assert_eq!(arena.high_water_mark(), 0);

        let b1 = arena.alloc_bytes(3, 1);
        assert_eq!(b1.len(), 3);
        b1.copy_from_slice(&[1, 2, 3]);
        assert_eq!(arena.bytes_used(), 3);

        for align in [2usize, 4, 8, 16, 32, 64] {
            let slice = arena.alloc_bytes(7, align);
            assert_eq!(slice.len(), 7);
            let addr = slice.as_ptr() as usize;
            assert_eq!(addr % align, 0, "pointer {addr:#x} not aligned to {align}");
        }

        assert!(arena.bytes_used() > 0);
        assert_eq!(arena.high_water_mark(), arena.bytes_used());
    }

    #[test]
    fn arena_alloc_slice_and_reset_preserves_high_water_mark() {
        let mut arena = FrameArena::with_capacity(512);

        let ints = arena.alloc_slice(&[10u32, 20, 30, 40]);
        assert_eq!(ints, &[10, 20, 30, 40]);
        ints[2] = 99;
        assert_eq!(ints[2], 99);

        let aligned = arena.alloc_slice(&[
            Aligned16 { v: [1.0, 2.0, 3.0, 4.0] },
            Aligned16 { v: [5.0, 6.0, 7.0, 8.0] },
        ]);
        assert_eq!(aligned.as_ptr() as usize % 16, 0);
        assert_eq!(aligned[1].v, [5.0, 6.0, 7.0, 8.0]);

        let peak = arena.bytes_used();
        assert!(peak >= 48);
        assert_eq!(arena.high_water_mark(), peak);

        // Empty and ZST slices work cleanly
        let empty: &mut [u64] = arena.alloc_slice(&[]);
        assert!(empty.is_empty());
        let zst = arena.alloc_slice(&[ZstMarker, ZstMarker, ZstMarker]);
        assert_eq!(zst.len(), 3);

        // Reset clears current usage but keeps high_water_mark
        arena.reset();
        assert_eq!(arena.bytes_used(), 0);
        assert_eq!(arena.high_water_mark(), peak);

        // Smaller allocation in frame 2 does not lower high_water_mark
        let small = arena.alloc_slice(&[1u8, 2, 3]);
        assert_eq!(small, &[1, 2, 3]);
        assert_eq!(arena.bytes_used(), 3);
        assert_eq!(arena.high_water_mark(), peak);
    }

    #[test]
    fn arena_try_alloc_fails_gracefully_on_overflow_and_bad_align() {
        let mut arena = FrameArena::with_capacity(32);
        assert!(arena.try_alloc_bytes(16, 3).is_none()); // non-power-of-two
        assert!(arena.try_alloc_bytes(16, 0).is_none());
        assert!(arena.try_alloc_bytes(64, 1).is_none()); // exceeds capacity
        assert_eq!(arena.bytes_used(), 0);

        assert!(arena.try_alloc_bytes(24, 8).is_some());
        assert!(arena.try_alloc_bytes(16, 8).is_none());
        assert_eq!(arena.bytes_used(), 24);
    }

    #[test]
    #[should_panic(expected = "FrameArena capacity exceeded")]
    fn arena_alloc_panics_on_overflow() {
        let mut arena = FrameArena::with_capacity(16);
        let _ = arena.alloc_bytes(32, 8);
    }

    // -------------------------------------------------------------------------
    // Blake3 hash tests
    // -------------------------------------------------------------------------

    #[test]
    fn blake3_hash_helpers_are_deterministic_and_match_reference() {
        let empty_digest = hash_bytes(b"");
        assert_eq!(empty_digest, *blake3::hash(b"").as_bytes());

        let h1 = hash_bytes(b"sagittarius-engine");
        let h2 = hash_bytes(b"sagittarius-engine");
        let h3 = hash_bytes(b"sagittarius-engine!");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);

        let u64_a = hash_str_u64("tick_dash");
        let u64_b = hash_str_u64("tick_dash");
        let u64_c = hash_str_u64("tick_jump");
        assert_eq!(u64_a, u64_b);
        assert_ne!(u64_a, u64_c);

        let u32_a = hash_str_u32("tick_dash");
        let u32_b = hash_str_u32("tick_dash");
        let u32_c = hash_str_u32("tick_jump");
        assert_eq!(u32_a, u32_b);
        assert_ne!(u32_a, u32_c);
        assert_eq!(u32_a, u64_a as u32);
    }

    // -------------------------------------------------------------------------
    // Scheduler / TickDag tests
    // -------------------------------------------------------------------------

    #[test]
    fn system_access_conflict_matrix() {
        let read_a = SystemAccess::new().read::<CompA>();
        let read_a_2 = SystemAccess::new().read::<CompA>();
        let write_a = SystemAccess::new().write::<CompA>();
        let read_b = SystemAccess::new().read::<CompB>();
        let rw_ab = SystemAccess {
            reads: vec![TypeId::of::<CompA>()],
            writes: vec![TypeId::of::<CompB>()],
        };

        assert!(!read_a.conflicts_with(&read_a_2));
        assert!(!read_a.conflicts_with(&read_b));
        assert!(read_a.conflicts_with(&write_a));
        assert!(write_a.conflicts_with(&read_a));
        assert!(write_a.conflicts_with(&write_a));
        assert!(!write_a.conflicts_with(&read_b));
        assert!(read_b.conflicts_with(&rw_ab));
        assert!(!read_a.conflicts_with(&rw_ab));
    }

    #[test]
    fn tick_dag_orders_groups_and_separates_conflicts_deterministically() {
        let descriptors = vec![
            // Deliberately out of group order
            SystemDescriptor {
                id: "render_copy".into(),
                group: TickGroup::RenderExtract,
                access: SystemAccess::new().read::<CompA>(),
            },
            SystemDescriptor {
                id: "ingest_tx".into(),
                group: TickGroup::BusIngest,
                access: SystemAccess::new().write::<CompA>(),
            },
            // FixedSimPlugins conflict test:
            // S0: writes A -> batch 0
            // S1: writes A -> batch 1 (conflicts with S0)
            // S2: reads A, writes B -> batch 2 (MUST NOT jump ahead of S1 into batch 0!)
            // S3: writes C -> batch 0 (disjoint, runs parallel with S0)
            // S4: reads C -> batch 1 (conflicts with S3 in batch 0, parallel with S1)
            SystemDescriptor {
                id: "s0_write_a".into(),
                group: TickGroup::FixedSimPlugins,
                access: SystemAccess::new().write::<CompA>(),
            },
            SystemDescriptor {
                id: "s1_write_a".into(),
                group: TickGroup::FixedSimPlugins,
                access: SystemAccess::new().write::<CompA>(),
            },
            SystemDescriptor {
                id: "s2_read_a_write_b".into(),
                group: TickGroup::FixedSimPlugins,
                access: SystemAccess::new().read::<CompA>().write::<CompB>(),
            },
            SystemDescriptor {
                id: "s3_write_c".into(),
                group: TickGroup::FixedSimPlugins,
                access: SystemAccess::new().write::<CompC>(),
            },
            SystemDescriptor {
                id: "s4_read_c".into(),
                group: TickGroup::FixedSimPlugins,
                access: SystemAccess::new().read::<CompC>(),
            },
        ];

        let stages = TickDag::compile(&descriptors);
        assert_eq!(stages.len(), 5);

        assert_eq!(
            stages[0],
            ExecutionStage {
                group: TickGroup::BusIngest,
                system_ids: vec!["ingest_tx".into()],
            }
        );
        assert_eq!(
            stages[1],
            ExecutionStage {
                group: TickGroup::FixedSimPlugins,
                system_ids: vec!["s0_write_a".into(), "s3_write_c".into()],
            }
        );
        assert_eq!(
            stages[2],
            ExecutionStage {
                group: TickGroup::FixedSimPlugins,
                system_ids: vec!["s1_write_a".into(), "s4_read_c".into()],
            }
        );
        assert_eq!(
            stages[3],
            ExecutionStage {
                group: TickGroup::FixedSimPlugins,
                system_ids: vec!["s2_read_a_write_b".into()],
            }
        );
        assert_eq!(
            stages[4],
            ExecutionStage {
                group: TickGroup::RenderExtract,
                system_ids: vec!["render_copy".into()],
            }
        );

        // Compiling again yields the exact same plan
        assert_eq!(TickDag::compile(&descriptors), stages);
    }

    #[test]
    fn tick_dag_allows_parallel_readers_after_writer() {
        let descriptors = vec![
            SystemDescriptor {
                id: "writer".into(),
                group: TickGroup::FixedSimPhysics,
                access: SystemAccess::new().write::<CompA>(),
            },
            SystemDescriptor {
                id: "reader_1".into(),
                group: TickGroup::FixedSimPhysics,
                access: SystemAccess::new().read::<CompA>(),
            },
            SystemDescriptor {
                id: "reader_2".into(),
                group: TickGroup::FixedSimPhysics,
                access: SystemAccess::new().read::<CompA>(),
            },
        ];

        let stages = TickDag::compile(&descriptors);
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].system_ids, vec!["writer"]);
        assert_eq!(stages[1].system_ids, vec!["reader_1", "reader_2"]);
    }

    #[test]
    fn perf_digest_serde_roundtrip() {
        let digest = FramePerfDigest {
            tick: 120,
            total_us: 1850,
            arena_high_water_bytes: 4096,
            systems: vec![
                SystemTiming::new("tick_dash", TickGroup::FixedSimPlugins, 120, 180, 500),
                SystemTiming::new("physics_step", TickGroup::FixedSimPhysics, 950, 1100, 800),
            ],
        };

        assert!(!digest.systems[0].over_budget);
        assert!(digest.systems[1].over_budget);

        let json = digest.to_json().expect("serialize FramePerfDigest");
        let parsed: FramePerfDigest =
            serde_json::from_str(&json).expect("deserialize FramePerfDigest");
        assert_eq!(digest, parsed);
    }

    // -------------------------------------------------------------------------
    // Phase 2B v2.0 Kernel Tests (JobPool, Slab, PagedFrameArena, ns Clock, libm, Bitset DAG, Prof)
    // -------------------------------------------------------------------------

    #[test]
    fn job_pool_deterministic_across_1_4_8_16_threads_and_propagates_panics() {
        let mut baseline = Vec::new();
        for threads in [1usize, 4, 8, 16] {
            let pool = JobPool::with_threads(threads);
            assert_eq!(pool.thread_count(), threads);

            let mut values: Vec<u64> = (0..10_000).collect();
            pool.par_chunks_mut(&mut values, 256, |worker_slot, start_idx, sub| {
                pool.with_worker_arena(worker_slot, |arena| {
                    let scratch = arena.alloc_bytes(64, 64);
                    scratch[0] = (start_idx & 0xFF) as u8;
                });
                for (local_i, v) in sub.iter_mut().enumerate() {
                    let idx = (start_idx + local_i) as u64;
                    *v = v.wrapping_mul(6364136223846793005).wrapping_add(idx ^ 0xA5A5);
                }
            });

            let chunk_hashes = pool.par_map_chunks_deterministic(values.len(), 512, |_slot, range| {
                let mut h = blake3::Hasher::new();
                for &v in &values[range] {
                    h.update(&v.to_le_bytes());
                }
                *h.finalize().as_bytes()
            });

            let mut root = blake3::Hasher::new();
            for ch in &chunk_hashes {
                root.update(ch);
            }
            let digest = *root.finalize().as_bytes();
            if baseline.is_empty() {
                baseline = digest.to_vec();
            } else {
                assert_eq!(
                    baseline.as_slice(),
                    digest.as_slice(),
                    "mismatch on {threads} threads"
                );
            }
            assert!(pool.worker_arena_high_water_bytes() >= 64);
            pool.reset_worker_arenas();
        }

        // Verify worker panic propagates cleanly without deadlocking the pool
        let pool = JobPool::with_threads(4);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.execute_tasks(8, |_slot, idx| {
                if idx == 5 {
                    panic!("deliberate worker test panic");
                }
            });
        }));
        assert!(caught.is_err());

        // Pool remains healthy after catching a task panic!
        let mut after = vec![1u32; 128];
        pool.par_chunks_mut(&mut after, 16, |_, _, s| {
            for x in s {
                *x += 2;
            }
        });
        assert!(after.iter().all(|&x| x == 3));
    }

    #[test]
    fn paged_frame_arena_chains_overflow_pages_without_panicking() {
        let mut arena = PagedFrameArena::with_page_config(256, 512, 2);
        assert_eq!(arena.page_count(), 1);

        let a = arena.alloc_bytes(200, 64);
        assert_eq!((a.as_ptr() as usize) % 64, 0);
        a.fill(0x11);

        // Exceeds primary 256B page -> chains 512B overflow page without panic
        let b = arena.alloc_bytes(400, 64);
        assert_eq!((b.as_ptr() as usize) % 64, 0);
        b.fill(0x22);
        assert_eq!(arena.page_count(), 2);

        // Oversized spike > 512B -> allocates dedicated spike page, trimmed on reset
        let spike = arena.alloc_bytes(2048, 64);
        assert_eq!((spike.as_ptr() as usize) % 64, 0);
        spike.fill(0x33);
        assert_eq!(arena.page_count(), 3);
        let peak = arena.high_water_mark();
        assert!(peak >= 2648);

        arena.reset();
        assert_eq!(arena.bytes_used(), 0);
        assert_eq!(arena.page_count(), 2); // capped at max_retained_pages = 2
        assert_eq!(arena.high_water_mark(), peak);
    }

    #[test]
    fn chunk_slab_allocator_guarantees_64b_alignment_and_reuses_pages() {
        let slab = ChunkSlabAllocator::with_pool_caps(4, 2);
        let mut p1 = slab.alloc_16k();
        assert_eq!((p1.0.as_ptr() as usize) % 64, 0);
        std::sync::Arc::make_mut(&mut p1).0[0] = 0xFE;
        let p1_addr = p1.0.as_ptr() as usize;

        slab.release_16k(p1);
        assert_eq!(slab.stats().pooled_16k_pages, 1);

        // Re-allocating reuses the exact pooled page and zeroes its bytes
        let p2 = slab.alloc_16k();
        assert_eq!(p2.0.as_ptr() as usize, p1_addr);
        assert_eq!(p2.0[0], 0);

        let big = slab.alloc_64k();
        assert_eq!((big.0.as_ptr() as usize) % 64, 0);
        slab.release_64k(big);
        assert_eq!(slab.stats().pooled_64k_pages, 1);
    }

    #[test]
    fn nanosecond_clock_ppm_nudge_and_phase_preserving_clamp() {
        let mut clock = FixedClock::new();
        assert_eq!(clock.step_ns, DEFAULT_FIXED_STEP_NS);

        // Spiral-of-death clamp on advance_ns_clamped preserves fractional sub-tick phase!
        let step = clock.effective_step_ns();
        let half_step = step / 2;
        let steps = clock.advance_ns_clamped(step * 10 + half_step, 4);
        assert_eq!(steps, 4);
        assert_eq!(clock.tick, 4);
        assert_eq!(clock.accum_ns, half_step);
        assert!((clock.alpha() - 0.5).abs() < 0.01);

        // Test +/-2% ppm clamping and faster/slower effective step
        clock.set_ppm_adjust(50_000); // clamps to +20_000 (+2%)
        assert_eq!(clock.ppm_adjust, MAX_PPM_ADJUST);
        assert!(clock.effective_step_ns() < step);

        clock.set_ppm_adjust(-50_000); // clamps to -20_000 (-2%)
        assert_eq!(clock.ppm_adjust, -MAX_PPM_ADJUST);
        assert!(clock.effective_step_ns() > step);
    }

    #[test]
    fn libm_deterministic_math_and_yxz_euler_roundtrip() {
        assert_eq!(math::canonicalize_f32_bits(-0.0), 0);
        assert_eq!(math::canonicalize_f32_bits(0.0), 0);
        assert_eq!(
            math::canonicalize_f32_bits(f32::from_bits(0x7FC0_1234)),
            math::CANONICAL_NAN_BITS_F32
        );

        let ypr = [45.0_f32, -20.0_f32, 15.0_f32];
        let q = math::quat_from_euler_yxz_deg(ypr);
        let back = math::quat_to_euler_yxz_deg(q);
        for i in 0..3 {
            assert!(
                (ypr[i] - back[i]).abs() < 1e-3,
                "Euler YXZ mismatch at {i}: {ypr:?} vs {back:?}"
            );
        }

        let q_id = [0.0, 0.0, 0.0, 1.0];
        let mid = math::quat_slerp_det(q_id, q, 0.5);
        let full_ang = math::quat_angle_between_det(q_id, q);
        let half_ang = math::quat_angle_between_det(q_id, mid);
        assert!((half_ang - full_ang * 0.5).abs() < 1e-3);
    }

    #[test]
    fn bitset_dag_supports_high_component_ids_without_disjointness_and_cycle_detection() {
        // Two writers to ComponentId(50_000) that have mutually exclusive `without` filters
        // (`Player` = 1 vs `Enemy` = 2) can execute in the SAME parallel batch!
        let specs = vec![
            DagSystemSpec::new("move_players", TickGroup::FixedSimPlugins)
                .read_id(1)
                .write_id(50_000)
                .without_id(2),
            DagSystemSpec::new("move_enemies", TickGroup::FixedSimPlugins)
                .read_id(2)
                .write_id(50_000)
                .without_id(1),
            DagSystemSpec::new("post_check", TickGroup::FixedSimPlugins)
                .read_id(50_000)
                .after("move_players"),
        ];

        let stages = TickDag::compile_specs(&specs).expect("valid DAG should compile");
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].system_ids, vec!["move_players", "move_enemies"]);
        assert_eq!(stages[1].system_ids, vec!["post_check"]);

        // Explicit cycle A -> B -> A must return DagCycleError
        let cyclic = vec![
            DagSystemSpec::new("sys_a", TickGroup::FixedSimPlugins).before("sys_b"),
            DagSystemSpec::new("sys_b", TickGroup::FixedSimPlugins).before("sys_a"),
        ];
        assert!(TickDag::compile_specs(&cyclic).is_err());

        // DeterministicCommandQueue merges multi-threaded pushes in exact CommandSortKey order
        let pool = JobPool::with_threads(8);
        let cmd_q: DeterministicCommandQueue<u32> = DeterministicCommandQueue::with_workers(8);
        pool.execute_tasks(64, |slot, task_idx| {
            let chunk_key = (63 - task_idx) as u32;
            cmd_q.push(slot, CommandSortKey::new(1, chunk_key, 0, 0), chunk_key * 10);
        });
        let drained = cmd_q.drain_deterministic();
        assert_eq!(drained.len(), 64);
        for (expected_chunk, (key, val)) in drained.into_iter().enumerate() {
            assert_eq!(key.chunk_key, expected_chunk as u32);
            assert_eq!(val, (expected_chunk as u32) * 10);
        }
    }

    #[test]
    fn rolling_profiler_computes_true_256_tick_percentiles_and_chrome_trace() {
        let mut prof = RollingProfiler::new();
        // Record 1 spike of 5000 us followed by 256 samples of 100..=355 us:
        // Once 256 newer samples arrive, the old 5000 us spike rolls out of the 256-tick ring!
        prof.record_system("physics", TickGroup::FixedSimPhysics, 5_000, 2_500);
        assert_eq!(prof.stats_for("physics").unwrap().max_us, 5_000);

        for i in 0..256u64 {
            prof.record_system("physics", TickGroup::FixedSimPhysics, 100 + i, 2_500);
        }
        let st = prof.stats_for("physics").unwrap();
        assert_eq!(st.sample_count, 256);
        assert_eq!(st.max_us, 355); // 5000 us rolled off!
        assert!(st.p50_us >= 225 && st.p50_us <= 230);
        assert!(st.p99_us >= 350 && st.p99_us <= 355);

        let trace_json = prof.export_chrome_trace_json().unwrap();
        assert!(trace_json.contains("\"traceEvents\""));
    }

    #[test]
    fn clock_advance_preserves_exact_16_666_667_step_ns_and_reentrant_arena_is_deadlock_free() {
        let mut c = FixedClock::new();
        assert_eq!(c.step_ns, DEFAULT_FIXED_STEP_NS);
        let _ = c.advance(0.016);
        assert_eq!(
            c.step_ns, DEFAULT_FIXED_STEP_NS,
            "FixedClock::advance must not drift 16_666_667 ns to 16_666_668 ns"
        );

        // Spiral-of-death clamp via f32 `advance_clamped` preserves sub-tick phase too!
        let mut c2 = FixedClock::new();
        let steps = c2.advance_clamped(0.175, 4); // 175_000_000 ns -> 10.499999 ticks -> clamps to 4, keeps ~0.5 phase
        assert_eq!(steps, 4);
        assert_eq!(c2.step_ns, DEFAULT_FIXED_STEP_NS);
        assert!(c2.accum_ns > 7_000_000 && c2.accum_ns < 9_500_000);
        assert!((c2.alpha() - 0.5).abs() < 0.05);

        // Direct mutation of `pub fixed_dt` still updates `step_ns`
        c2.fixed_dt = 0.0625;
        let _ = c2.advance(0.0625);
        assert_eq!(c2.step_ns, 62_500_000);

        // Nested / re-entrant `with_worker_arena` on the same worker slot must not deadlock
        let pool = JobPool::with_threads(2);
        let sum = pool.with_worker_arena(0, |outer| {
            let a = outer.alloc_bytes(64, 64);
            a[0] = 19;
            let inner_v = pool.with_worker_arena(0, |inner| {
                let b = inner.alloc_bytes(64, 64);
                b[0] = 23;
                b[0]
            });
            a[0] + inner_v
        });
        assert_eq!(sum, 42);
        assert!(pool.worker_arena_high_water_bytes() >= 128);
    }
}
