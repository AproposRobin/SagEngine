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
pub mod rng;
pub mod scheduler;

pub use arena::FrameArena;
pub use clock::{FixedClock, DEFAULT_FIXED_DT, DEFAULT_FIXED_HZ};
pub use hash::{hash_bytes, hash_bytes_u64, hash_str_u32, hash_str_u64};
pub use rng::DeterministicRng;
pub use scheduler::{
    ExecutionStage, FramePerfDigest, SystemAccess, SystemDescriptor, SystemTiming, TickDag,
    TickGroup,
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
        let steps = clock.advance_clamped(1.0, 4);
        assert_eq!(steps, 4);
        assert_eq!(clock.tick, 4);
        assert_eq!(clock.accumulator, 0.0);

        clock.reset();
        assert_eq!(clock.tick, 0);
        assert_eq!(clock.accumulator, 0.0);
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
}
