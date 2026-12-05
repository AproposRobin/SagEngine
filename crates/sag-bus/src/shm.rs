//! OS Shared-Memory (`memmap2`) Bulk Payload Arena (`.sag_cache/shm/bus_<pid>.shm`)
//! for zero-JSON-parse `SpawnBulkSoA` (`50,000` instances) and offscreen vision captures (`TDD-002` §3).

use bytemuck::{Pod, Zeroable};
use memmap2::{MmapMut, MmapOptions};
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};

/// Default shared-memory bulk slab size (`16 MiB` lazy-allocated file; expandable up to `64 MiB`).
pub const DEFAULT_SHM_SLAB_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum single bulk payload size (`64 MiB`, matching `TDD-002` §3 memory budget).
pub const MAX_SHM_SLAB_BYTES: u64 = 64 * 1024 * 1024;

/// Binary bulk payload reference used by `BusOp::SpawnBulkSoA`, `BusOp::SculptTerrainOrFoliage`,
/// and `sag capture --shm` (`TDD-002` §3).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BulkPayloadRef {
    InlineBytes(Vec<u8>),
    SharedMem {
        shm_name: String,
        offset: u64,
        byte_len: u64,
        blake3: [u8; 32],
    },
}

/// Packed 48-byte `#[repr(C)] Pod` instance transform record for `BusOp::SpawnBulkSoA`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct BulkInstanceTransform {
    /// `256m` `WorldCell` coordinates `[cx, cy, cz]`.
    pub cell: [i32; 3],
    /// Cell-local position `[x, y, z]` in meters.
    pub local_pos: [f32; 3],
    /// Intrinsic `EulerRot::YXZ` `[yaw_deg, pitch_deg, roll_deg]`.
    pub rotation_ypr_deg: [f32; 3],
    /// Non-uniform or uniform scale `[sx, sy, sz]`.
    pub scale: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<BulkInstanceTransform>() == 48);

impl BulkInstanceTransform {
    pub fn from_world_pos(pos: [f32; 3], rotation_ypr_deg: [f32; 3], scale: [f32; 3]) -> Self {
        Self {
            cell: [0, 0, 0],
            local_pos: pos,
            rotation_ypr_deg,
            scale,
        }
    }
}

/// Encodes a slice of [`BulkInstanceTransform`] records as raw `Pod` bytes.
pub fn encode_bulk_transforms(instances: &[BulkInstanceTransform]) -> Vec<u8> {
    bytemuck::cast_slice(instances).to_vec()
}

/// Decodes raw `Pod` bytes into [`BulkInstanceTransform`] records after validating alignment/length.
pub fn decode_bulk_transforms(bytes: &[u8], expected_count: u32) -> Result<Vec<BulkInstanceTransform>, String> {
    let stride = std::mem::size_of::<BulkInstanceTransform>();
    let expected_bytes = (expected_count as usize)
        .checked_mul(stride)
        .ok_or_else(|| "SpawnBulkSoA count overflow".to_string())?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "SpawnBulkSoA byte length mismatch: expected {} bytes ({} * {}), got {} bytes",
            expected_bytes,
            expected_count,
            stride,
            bytes.len()
        ));
    }
    let mut out = vec![BulkInstanceTransform::zeroed(); expected_count as usize];
    bytemuck::cast_slice_mut::<BulkInstanceTransform, u8>(&mut out).copy_from_slice(bytes);
    Ok(out)
}

/// Lazy-allocated `memmap2` bump-ring arena backed by `<project_root>/.sag_cache/shm/bus_<pid>.shm`.
pub struct ShmBulkArena {
    project_root: PathBuf,
    rel_shm_name: String,
    capacity: u64,
    cursor: u64,
    mmap: Option<MmapMut>,
}

impl ShmBulkArena {
    pub fn new(project_root: impl Into<PathBuf>, capacity: u64) -> Self {
        let root = project_root.into();
        let pid = std::process::id();
        let rel_shm_name = format!(".sag_cache/shm/bus_{pid}.shm");
        Self {
            project_root: root,
            rel_shm_name,
            capacity: capacity.clamp(64 * 1024, MAX_SHM_SLAB_BYTES),
            cursor: 0,
            mmap: None,
        }
    }

    #[inline]
    pub fn relative_name(&self) -> &str {
        &self.rel_shm_name
    }

    #[inline]
    pub fn backing_path(&self) -> PathBuf {
        self.project_root.join(&self.rel_shm_name)
    }

    fn ensure_mapped(&mut self, min_bytes: u64) -> Result<(), String> {
        let needed_cap = self.capacity.max(min_bytes.next_power_of_two());
        if needed_cap > MAX_SHM_SLAB_BYTES {
            return Err(format!(
                "bulk payload ({min_bytes} B) exceeds 64 MiB SHM arena ceiling"
            ));
        }
        if self.mmap.is_some() && needed_cap <= self.capacity {
            return Ok(());
        }
        self.capacity = needed_cap;
        self.cursor = 0;

        let path = self.backing_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create SHM dir {}: {e}", parent.display()))?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| format!("open SHM slab {}: {e}", path.display()))?;
        file.set_len(self.capacity)
            .map_err(|e| format!("resize SHM slab {}: {e}", path.display()))?;

        // SAFETY: Cooperative local IPC bump-ring slab written with 64-byte alignment and verified via BLAKE3 on read.
        let mmap = unsafe { MmapOptions::new().len(self.capacity as usize).map_mut(&file) }
            .map_err(|e| format!("mmap {}: {e}", path.display()))?;
        self.mmap = Some(mmap);
        Ok(())
    }

    /// Writes `bytes` into the `memmap2` shared-memory ring and returns a [`BulkPayloadRef::SharedMem`] descriptor.
    pub fn write_payload(&mut self, bytes: &[u8]) -> Result<BulkPayloadRef, String> {
        let len = bytes.len() as u64;
        self.ensure_mapped(len.max(64))?;

        let aligned_cursor = (self.cursor + 63) & !63;
        let offset = if aligned_cursor + len <= self.capacity {
            aligned_cursor
        } else {
            0
        };
        let end = offset + len;
        let mmap = self.mmap.as_mut().expect("mapped above");
        mmap[offset as usize..end as usize].copy_from_slice(bytes);
        let _ = mmap.flush_async();
        self.cursor = end;

        let digest = *blake3::hash(bytes).as_bytes();
        Ok(BulkPayloadRef::SharedMem {
            shm_name: self.rel_shm_name.clone(),
            offset,
            byte_len: len,
            blake3: digest,
        })
    }
}

/// Resolves either an inline or `memmap2` shared-memory [`BulkPayloadRef`] and verifies its `BLAKE3` digest.
pub fn resolve_bulk_payload(project_root: &Path, payload: &BulkPayloadRef) -> Result<Vec<u8>, String> {
    match payload {
        BulkPayloadRef::InlineBytes(bytes) => Ok(bytes.clone()),
        BulkPayloadRef::SharedMem {
            shm_name,
            offset,
            byte_len,
            blake3,
        } => {
            if *byte_len > MAX_SHM_SLAB_BYTES {
                return Err(format!("SHM payload byte_len {byte_len} exceeds 64 MiB limit"));
            }
            // Strictly confine SharedMem reads inside `<project_root>/.sag_cache/shm/` (no parent traversal,
            // no arbitrary OS absolute paths, and no symlinks escaping `.sag_cache/shm/`).
            let candidate = Path::new(shm_name);
            if candidate
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                return Err(format!(
                    "invalid shm_name '{shm_name}': parent traversal forbidden"
                ));
            }
            let shm_dir = project_root.join(".sag_cache").join("shm");
            let canon_shm_dir = std::fs::canonicalize(&shm_dir).map_err(|_| {
                format!(
                    "SHM directory {} does not exist",
                    shm_dir.display()
                )
            })?;
            let raw_target = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else {
                project_root.join(candidate)
            };
            let full_path = std::fs::canonicalize(&raw_target)
                .map_err(|e| format!("open SHM {}: {e}", raw_target.display()))?;
            if !full_path.starts_with(&canon_shm_dir) {
                return Err(format!(
                    "SHM path '{shm_name}' escapes .sag_cache/shm sandbox"
                ));
            }
            let file = OpenOptions::new()
                .read(true)
                .open(&full_path)
                .map_err(|e| format!("open SHM {}: {e}", full_path.display()))?;
            // SAFETY: Read-only map of local `.sag_cache/shm/` slab validated immediately via BLAKE3 checksum.
            let mmap = unsafe { MmapOptions::new().map(&file) }
                .map_err(|e| format!("mmap read {}: {e}", full_path.display()))?;

            let start = *offset as usize;
            let end = start
                .checked_add(*byte_len as usize)
                .ok_or_else(|| "SHM slice overflow".to_string())?;
            if end > mmap.len() {
                return Err(format!(
                    "SHM slice {}..{} out of bounds (file len {})",
                    start,
                    end,
                    mmap.len()
                ));
            }
            let slice = &mmap[start..end];
            let actual = *blake3::hash(slice).as_bytes();
            if actual != *blake3 {
                return Err("SHM payload BLAKE3 checksum mismatch (concurrent overwrite or corruption)".to_string());
            }
            Ok(slice.to_vec())
        }
    }
}
