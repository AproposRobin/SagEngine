//! Pluggable [`WorldPersistenceBackend`] & crash-resilient CRC32+BLAKE3 `.sag_state/`
//! [`EmbeddedWalPersistence`] (`TDD-001` §3, `TDD-004` §3.2 & Risk #7).

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Monotonic fencing token preventing split-brain server-mesh nodes from writing stale cell mutations (`TDD-004`/`006`).
pub type AuthorityLeaseEpoch = u64;

const WAL_FRAME_MAGIC: &[u8; 4] = b"SGWL";

/// Errors produced by [`WorldPersistenceBackend`] implementations.
#[derive(Debug, Error)]
pub enum PersistError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("stale authority lease epoch {attempted} < active epoch {current}")]
    StaleEpoch {
        attempted: AuthorityLeaseEpoch,
        current: AuthorityLeaseEpoch,
    },

    #[error("serialization error: {0}")]
    Codec(String),
}

pub type PersistResult<T> = Result<T, PersistError>;

/// Atomic cell-scoped mutation kind persisted into the `.sag_state/` WAL.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CellMutationKind {
    UpsertEntity {
        entity_raw: u64,
        local_pos: [f32; 3],
        payload_ron: String,
    },
    DespawnEntity {
        entity_raw: u64,
    },
    TerrainDelta {
        patch_bytes: Vec<u8>,
    },
}

/// Single cell-relative mutation record appended via [`WorldPersistenceBackend::append_cell_deltas`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CellMutationRecord {
    pub level_id: String,
    pub cell: [i32; 3],
    pub kind: CellMutationKind,
}

/// Folded persisted delta state for a single `(level_id, cell)` loaded on cell stream-in.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CompressedCellDelta {
    pub level_id: String,
    pub cell: [i32; 3],
    pub last_epoch: AuthorityLeaseEpoch,
    pub last_tick: u64,
    pub records: Vec<CellMutationRecord>,
}

/// Cryptographic checkpoint summary returned by [`WorldPersistenceBackend::flush_checkpoint`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointDigest {
    pub tick: u64,
    pub epoch: AuthorityLeaseEpoch,
    pub cells_persisted: usize,
    pub blake3_digest: [u8; 32],
}

/// Pluggable persistence boundary shared between single-player save games, dedicated servers,
/// and 1,000+ player `sag-net-mesh` clusters (`TDD-004` §3.2).
pub trait WorldPersistenceBackend: Send + Sync {
    fn append_cell_deltas(
        &self,
        epoch: AuthorityLeaseEpoch,
        tick: u64,
        deltas: &[CellMutationRecord],
    ) -> PersistResult<()>;

    fn load_cell_state(
        &self,
        level_id: &str,
        cell: [i32; 3],
    ) -> PersistResult<Option<CompressedCellDelta>>;

    fn flush_checkpoint(&self, tick: u64) -> PersistResult<CheckpointDigest>;
}

#[derive(Serialize, Deserialize)]
struct WalFramePayload {
    epoch: AuthorityLeaseEpoch,
    tick: u64,
    deltas: Vec<CellMutationRecord>,
}

struct WalInner {
    state_dir: PathBuf,
    wal_path: PathBuf,
    max_epoch: AuthorityLeaseEpoch,
    cells: BTreeMap<(String, [i32; 3]), CompressedCellDelta>,
    valid_frames_recovered: usize,
    truncated_tail_bytes: u64,
}

/// Embedded `.sag_state/` cell-delta Write-Ahead Log with CRC32 + BLAKE3 framing and
/// automatic crash-tail truncation recovery (`TDD-004` Risk #7).
pub struct EmbeddedWalPersistence {
    inner: Mutex<WalInner>,
}

impl std::fmt::Debug for EmbeddedWalPersistence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let g = self.inner.lock();
        f.debug_struct("EmbeddedWalPersistence")
            .field("wal_path", &g.wal_path)
            .field("max_epoch", &g.max_epoch)
            .field("cells", &g.cells.len())
            .field("truncated_tail_bytes", &g.truncated_tail_bytes)
            .finish()
    }
}

impl EmbeddedWalPersistence {
    /// Opens (or initializes) `.sag_state/cells.wal`, replaying valid frames and cleanly truncating
    /// any torn/corrupted tail frame caused by an unexpected crash or power loss.
    pub fn open(state_dir: impl Into<PathBuf>) -> PersistResult<Self> {
        let state_dir = state_dir.into();
        std::fs::create_dir_all(&state_dir)?;
        let wal_path = state_dir.join("cells.wal");

        let mut inner = WalInner {
            state_dir,
            wal_path: wal_path.clone(),
            max_epoch: 0,
            cells: BTreeMap::new(),
            valid_frames_recovered: 0,
            truncated_tail_bytes: 0,
        };

        if wal_path.is_file() {
            recover_wal_file(&mut inner)?;
        }

        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Number of corrupted/incomplete tail bytes truncated during WAL recovery.
    pub fn truncated_tail_bytes(&self) -> u64 {
        self.inner.lock().truncated_tail_bytes
    }

    /// Number of valid WAL commit frames replayed on open.
    pub fn recovered_frame_count(&self) -> usize {
        self.inner.lock().valid_frames_recovered
    }
}

fn recover_wal_file(inner: &mut WalInner) -> PersistResult<()> {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&inner.wal_path)?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw)?;

    let mut cursor = 0usize;
    let mut last_valid_offset = 0usize;

    // Frame header: 4B magic ("SGWL") + 4B payload_len_u32 + 4B crc32_u32 + 8B blake3_u64 = 20 bytes
    while cursor + 20 <= raw.len() {
        if &raw[cursor..cursor + 4] != WAL_FRAME_MAGIC {
            break;
        }
        let payload_len =
            u32::from_le_bytes(raw[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(raw[cursor + 8..cursor + 12].try_into().unwrap());
        let expected_b3 = u64::from_le_bytes(raw[cursor + 12..cursor + 20].try_into().unwrap());

        let frame_end = cursor.saturating_add(20).saturating_add(payload_len);
        if frame_end > raw.len() {
            // Truncated tail frame on power loss!
            break;
        }

        let payload_slice = &raw[cursor + 20..frame_end];
        let actual_crc = crc32fast::hash(payload_slice);
        let actual_b3 = sag_kernel::hash_bytes_u64(payload_slice);
        if actual_crc != expected_crc || actual_b3 != expected_b3 {
            break;
        }

        let Ok(decoded) = serde_json::from_slice::<WalFramePayload>(payload_slice) else {
            break;
        };

        if decoded.epoch >= inner.max_epoch {
            inner.max_epoch = decoded.epoch;
            apply_frame_to_memory(&mut inner.cells, decoded);
            inner.valid_frames_recovered += 1;
            last_valid_offset = frame_end;
            cursor = frame_end;
        } else {
            break;
        }
    }

    if last_valid_offset < raw.len() {
        inner.truncated_tail_bytes = (raw.len() - last_valid_offset) as u64;
        file.set_len(last_valid_offset as u64)?;
        file.seek(SeekFrom::End(0))?;
        file.sync_all()?;
    }

    Ok(())
}

fn apply_frame_to_memory(
    cells: &mut BTreeMap<(String, [i32; 3]), CompressedCellDelta>,
    frame: WalFramePayload,
) {
    for rec in frame.deltas {
        let key = (rec.level_id.clone(), rec.cell);
        let entry = cells.entry(key).or_insert_with(|| CompressedCellDelta {
            level_id: rec.level_id.clone(),
            cell: rec.cell,
            last_epoch: frame.epoch,
            last_tick: frame.tick,
            records: Vec::new(),
        });
        entry.last_epoch = frame.epoch;
        entry.last_tick = frame.tick;
        entry.records.push(rec);
    }
}

impl WorldPersistenceBackend for EmbeddedWalPersistence {
    fn append_cell_deltas(
        &self,
        epoch: AuthorityLeaseEpoch,
        tick: u64,
        deltas: &[CellMutationRecord],
    ) -> PersistResult<()> {
        if deltas.is_empty() {
            return Ok(());
        }
        let mut inner = self.inner.lock();
        if epoch < inner.max_epoch {
            return Err(PersistError::StaleEpoch {
                attempted: epoch,
                current: inner.max_epoch,
            });
        }
        inner.max_epoch = epoch;

        let frame = WalFramePayload {
            epoch,
            tick,
            deltas: deltas.to_vec(),
        };
        let payload =
            serde_json::to_vec(&frame).map_err(|e| PersistError::Codec(e.to_string()))?;
        let crc = crc32fast::hash(&payload);
        let b3 = sag_kernel::hash_bytes_u64(&payload);

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&inner.wal_path)?;
        let mut buf = Vec::with_capacity(20 + payload.len());
        buf.extend_from_slice(WAL_FRAME_MAGIC);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&b3.to_le_bytes());
        buf.extend_from_slice(&payload);
        file.write_all(&buf)?;
        file.flush()?;

        apply_frame_to_memory(&mut inner.cells, frame);
        Ok(())
    }

    fn load_cell_state(
        &self,
        level_id: &str,
        cell: [i32; 3],
    ) -> PersistResult<Option<CompressedCellDelta>> {
        let inner = self.inner.lock();
        Ok(inner.cells.get(&(level_id.to_string(), cell)).cloned())
    }

    fn flush_checkpoint(&self, tick: u64) -> PersistResult<CheckpointDigest> {
        let inner = self.inner.lock();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&tick.to_le_bytes());
        hasher.update(&inner.max_epoch.to_le_bytes());
        hasher.update(&(inner.cells.len() as u64).to_le_bytes());

        for ((lvl, cell), delta) in &inner.cells {
            hasher.update(&(lvl.len() as u32).to_le_bytes());
            hasher.update(lvl.as_bytes());
            for c in cell {
                hasher.update(&c.to_le_bytes());
            }
            hasher.update(&(delta.records.len() as u32).to_le_bytes());
        }
        let digest = *hasher.finalize().as_bytes();

        let ckpt = CheckpointDigest {
            tick,
            epoch: inner.max_epoch,
            cells_persisted: inner.cells.len(),
            blake3_digest: digest,
        };
        let ckpt_path = inner.state_dir.join("checkpoint_latest.json");
        let tmp_path = inner.state_dir.join(".checkpoint_latest.json.tmp");
        let json =
            serde_json::to_vec_pretty(&ckpt).map_err(|e| PersistError::Codec(e.to_string()))?;
        std::fs::write(&tmp_path, json)?;
        if std::fs::rename(&tmp_path, &ckpt_path).is_err() {
            let _ = std::fs::remove_file(&ckpt_path);
            std::fs::rename(&tmp_path, &ckpt_path)?;
        }
        Ok(ckpt)
    }
}
