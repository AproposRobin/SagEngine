use serde::{Deserialize, Serialize};
use std::fmt;

/// Entity is replicated across the network (`sag-net`).
pub const FLAG_REPLICATED: u8 = 1 << 0;
/// Entity is persisted into deterministic RON level manifests.
pub const FLAG_PERSISTENT: u8 = 1 << 1;
/// Entity is pinned/locked by a human director (`sag-director`); AI mutations rejected unless overridden.
pub const FLAG_HUMAN_LOCKED: u8 = 1 << 2;
/// Entity has unreviewed AI changes highlighted in the Viewport Information Bridge.
pub const FLAG_UNREVIEWED: u8 = 1 << 3;

const INDEX_MASK: u64 = 0xFFFF_FFFF;
const GEN_SHIFT: u32 = 32;
const GEN_MASK: u64 = 0x00FF_FFFF;
const PARTITION_SHIFT: u32 = 56;
const PARTITION_MASK: u64 = 0x0F;
const FLAGS_SHIFT: u32 = 60;
const FLAGS_MASK: u64 = 0x0F;

/// Generational 64-bit Entity handle.
///
/// Bit layout:
/// - `[0..32]`  index (32-bit slot index into `EntityMeta`)
/// - `[32..56]` generation (24-bit wrap-safe reuse counter)
/// - `[56..60]` partition (4-bit spatial / ownership partition id)
/// - `[60..64]` flags (`FLAG_REPLICATED`, `FLAG_PERSISTENT`, `FLAG_HUMAN_LOCKED`, `FLAG_UNREVIEWED`)
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct EntityId(pub u64);

impl EntityId {
    /// Sentinel value representing no entity (uses `u64::MAX`, never allocated by `World::spawn`).
    pub const INVALID: EntityId = EntityId(u64::MAX);

    pub const FLAG_REPLICATED: u8 = FLAG_REPLICATED;
    pub const FLAG_PERSISTENT: u8 = FLAG_PERSISTENT;
    pub const FLAG_HUMAN_LOCKED: u8 = FLAG_HUMAN_LOCKED;
    pub const FLAG_UNREVIEWED: u8 = FLAG_UNREVIEWED;

    /// Pack `(index, generation, partition, flags)` into a 64-bit `EntityId`.
    #[inline]
    pub const fn new(index: u32, generation: u32, partition: u8, flags: u8) -> Self {
        let idx = index as u64;
        let gen_bits = ((generation as u64) & GEN_MASK) << GEN_SHIFT;
        let part_bits = ((partition as u64) & PARTITION_MASK) << PARTITION_SHIFT;
        let flag_bits = ((flags as u64) & FLAGS_MASK) << FLAGS_SHIFT;
        Self(idx | gen_bits | part_bits | flag_bits)
    }

    /// Return the raw 64-bit packed integer.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Extract the 32-bit slot index (`[0..32]`).
    #[inline]
    pub const fn index(self) -> u32 {
        (self.0 & INDEX_MASK) as u32
    }

    /// Extract the 24-bit generation (`[32..56]`).
    #[inline]
    pub const fn generation(self) -> u32 {
        ((self.0 >> GEN_SHIFT) & GEN_MASK) as u32
    }

    /// Extract the 4-bit partition (`[56..60]`).
    #[inline]
    pub const fn partition(self) -> u8 {
        ((self.0 >> PARTITION_SHIFT) & PARTITION_MASK) as u8
    }

    /// Extract the 4-bit flags (`[60..64]`).
    #[inline]
    pub const fn flags(self) -> u8 {
        ((self.0 >> FLAGS_SHIFT) & FLAGS_MASK) as u8
    }

    /// Return a copy of this `EntityId` with the given flag bit(s) set.
    #[inline]
    pub const fn with_flag(self, flag: u8) -> Self {
        let bits = ((flag as u64) & FLAGS_MASK) << FLAGS_SHIFT;
        Self(self.0 | bits)
    }

    /// Return a copy of this `EntityId` with the given flag bit(s) cleared.
    #[inline]
    pub const fn without_flag(self, flag: u8) -> Self {
        let bits = ((flag as u64) & FLAGS_MASK) << FLAGS_SHIFT;
        Self(self.0 & !bits)
    }

    /// Return a copy of this `EntityId` with flags replaced by `flags`.
    #[inline]
    pub const fn with_flags_replaced(self, flags: u8) -> Self {
        let cleared = self.0 & !(FLAGS_MASK << FLAGS_SHIFT);
        let bits = ((flags as u64) & FLAGS_MASK) << FLAGS_SHIFT;
        Self(cleared | bits)
    }

    /// Return true if all bits in `flag` are set on this `EntityId`.
    #[inline]
    pub const fn has_flag(self, flag: u8) -> bool {
        let masked = flag & (FLAGS_MASK as u8);
        masked != 0 && (self.flags() & masked) == masked
    }

    /// Return true if `FLAG_HUMAN_LOCKED` is set.
    #[inline]
    pub const fn is_human_locked(self) -> bool {
        self.has_flag(FLAG_HUMAN_LOCKED)
    }

    /// Return true if `FLAG_UNREVIEWED` is set.
    #[inline]
    pub const fn is_unreviewed(self) -> bool {
        self.has_flag(FLAG_UNREVIEWED)
    }

    /// Return the flag-stripped canonical identity `(index, generation, partition, 0)` used as
    /// stable map keys so toggling flags on a live entity never orphans sparse/hierarchy entries.
    #[inline]
    pub const fn canonical(self) -> Self {
        Self(self.0 & !(FLAGS_MASK << FLAGS_SHIFT))
    }

    /// Check whether this id equals the `INVALID` sentinel.
    #[inline]
    pub const fn is_invalid(self) -> bool {
        self.0 == Self::INVALID.0
    }
}

impl fmt::Display for EntityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            write!(f, "Entity(INVALID)")
        } else {
            write!(
                f,
                "Entity(idx={}, gen={}, part={}, flags=0x{:x})",
                self.index(),
                self.generation(),
                self.partition(),
                self.flags()
            )
        }
    }
}

/// Dense per-slot metadata table entry for O(1) zero-hash entity lookup.
#[derive(Copy, Clone, Eq, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct EntityMeta {
    pub generation: u32,
    pub archetype_id: u32,
    pub chunk_idx: u32,
    pub row_idx: u16,
    pub flags: u8,
    pub alive: bool,
}

impl EntityMeta {
    /// Wrap-safe increment of the 24-bit generation counter.
    #[inline]
    pub fn bump_generation(&mut self) {
        self.generation = (self.generation.wrapping_add(1)) & (GEN_MASK as u32);
    }
}

/// Maximum representable 24-bit generation value (`0x00FF_FFFF`).
pub const MAX_GENERATION: u32 = GEN_MASK as u32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_id_bit_packing_and_flags() {
        let id = EntityId::new(
            0xDEAD_BEEF,
            0x00AB_CDEF,
            0x0B,
            FLAG_REPLICATED | FLAG_HUMAN_LOCKED,
        );
        assert_eq!(id.index(), 0xDEAD_BEEF);
        assert_eq!(id.generation(), 0x00AB_CDEF);
        assert_eq!(id.partition(), 0x0B);
        assert_eq!(id.flags(), FLAG_REPLICATED | FLAG_HUMAN_LOCKED);
        assert!(id.has_flag(FLAG_REPLICATED));
        assert!(id.is_human_locked());
        assert!(!id.is_unreviewed());

        let marked = id.with_flag(FLAG_UNREVIEWED);
        assert!(marked.is_unreviewed());
        assert!(marked.is_human_locked());
        assert_eq!(marked.index(), id.index());
        assert_eq!(marked.generation(), id.generation());
        assert_eq!(marked.partition(), id.partition());

        let unlocked = marked.without_flag(FLAG_HUMAN_LOCKED);
        assert!(!unlocked.is_human_locked());
        assert!(unlocked.is_unreviewed());
        assert_eq!(unlocked.canonical(), id.canonical());
    }

    #[test]
    fn entity_id_truncates_overflow_fields() {
        let id = EntityId::new(7, 0xFFFF_FFFF, 0xFF, 0xFF);
        assert_eq!(id.index(), 7);
        assert_eq!(id.generation(), MAX_GENERATION);
        assert_eq!(id.partition(), 0x0F);
        assert_eq!(id.flags(), 0x0F);
    }
}
