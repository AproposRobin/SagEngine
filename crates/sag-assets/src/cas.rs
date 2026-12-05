//! Content-Addressed Storage (`BLAKE3` `AssetId(u128)`), atomic ref-counted `AssetHandle<T>`,
//! `.sag_cache/cooked/cas/` disk deduplication, and `memmap2` `.sagpak` shipping archives (`TDD-005` §1, §3, §6).

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

use crate::cooker::{CookedAudio, CookedMesh, CookedTexture};
use crate::error::AssetError;

const SAGPAK_MAGIC: &[u8; 8] = b"SAGPAK02";

/// Truncated 128-bit `BLAKE3` content-addressed asset identifier (`TDD-005` §1, §3).
#[repr(transparent)]
#[derive(
    Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct AssetId(pub u128);

impl AssetId {
    pub const NONE: Self = Self(0);

    /// Computes a deterministic 128-bit `BLAKE3` digest over `payload` (with domain tag `domain`).
    #[inline]
    pub fn from_tagged_bytes(domain: &[u8], payload: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(domain.len() as u32).to_le_bytes());
        hasher.update(domain);
        hasher.update(payload);
        let digest = hasher.finalize();
        let bytes = digest.as_bytes();
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&bytes[..16]);
        let val = u128::from_le_bytes(raw);
        Self(if val == 0 { 1 } else { val })
    }

    /// Computes a 128-bit `BLAKE3` digest directly over `payload`.
    #[inline]
    pub fn from_bytes(payload: &[u8]) -> Self {
        let digest = blake3::hash(payload);
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&digest.as_bytes()[..16]);
        let val = u128::from_le_bytes(raw);
        Self(if val == 0 { 1 } else { val })
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    pub fn to_hex(self) -> String {
        format!("{:032x}", self.0)
    }

    pub fn from_hex(hex: &str) -> Option<Self> {
        u128::from_str_radix(hex.trim(), 16).ok().map(Self)
    }
}

impl fmt::Debug for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AssetId({:032x})", self.0)
    }
}

impl fmt::Display for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// Ref-counted content-addressed asset handle (`TDD-005` §1 & `OQ-01`).
///
/// Cloning an `AssetHandle<T>` bumps an atomic `Arc` reference count (`O(1)`) without duplicating
/// CPU RAM or GPU pool slots across 100+ archetypes sharing the same mesh, trim-sheet texture, or audio clip.
#[derive(Debug)]
pub struct AssetHandle<T> {
    id: AssetId,
    inner: Arc<T>,
}

impl<T> Clone for AssetHandle<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> PartialEq for AssetHandle<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<T> Eq for AssetHandle<T> {}

impl<T> AssetHandle<T> {
    #[inline]
    pub fn new(id: AssetId, value: T) -> Self {
        Self {
            id,
            inner: Arc::new(value),
        }
    }

    #[inline]
    pub fn from_arc(id: AssetId, inner: Arc<T>) -> Self {
        Self { id, inner }
    }

    #[inline]
    pub const fn id(&self) -> AssetId {
        self.id
    }

    #[inline]
    pub fn ref_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    #[inline]
    pub fn arc(&self) -> &Arc<T> {
        &self.inner
    }
}

impl<T> Deref for AssetHandle<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// Physical CAS payload category determining the `.sag*` file extension on disk.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CasKind {
    Mesh = 1,
    Texture = 2,
    Audio = 3,
    Raw = 4,
}

impl CasKind {
    pub const fn extension(self) -> &'static str {
        match self {
            CasKind::Mesh => "sagmesh",
            CasKind::Texture => "sagtex",
            CasKind::Audio => "sagaud",
            CasKind::Raw => "sagbin",
        }
    }

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(CasKind::Mesh),
            2 => Some(CasKind::Texture),
            3 => Some(CasKind::Audio),
            4 => Some(CasKind::Raw),
            _ => None,
        }
    }
}

/// Deduplication telemetry reported by [`CasStore`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasStats {
    pub unique_blobs: usize,
    pub mesh_entries: usize,
    pub texture_entries: usize,
    pub audio_entries: usize,
    pub dedup_hits: u64,
    pub bytes_stored: u64,
    pub bytes_deduplicated: u64,
}

#[derive(Default)]
struct CasMaps {
    meshes: BTreeMap<AssetId, Arc<CookedMesh>>,
    textures: BTreeMap<AssetId, Arc<CookedTexture>>,
    audio: BTreeMap<AssetId, Arc<CookedAudio>>,
    blob_kinds: BTreeMap<AssetId, (CasKind, u64)>,
}

/// Thread-safe Content-Addressed Store (`.sag_cache/cooked/cas/<blake3>.sag*`).
pub struct CasStore {
    cas_dir: PathBuf,
    maps: RwLock<CasMaps>,
    dedup_hits: AtomicU64,
    bytes_stored: AtomicU64,
    bytes_deduplicated: AtomicU64,
}

impl fmt::Debug for CasStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CasStore")
            .field("cas_dir", &self.cas_dir)
            .field("stats", &self.stats())
            .finish()
    }
}

impl CasStore {
    /// Creates a `CasStore` rooted at `<project_root>/.sag_cache/cooked/cas`.
    pub fn for_project(project_root: impl AsRef<Path>) -> Self {
        Self::new(
            project_root
                .as_ref()
                .join(".sag_cache")
                .join("cooked")
                .join("cas"),
        )
    }

    pub fn new(cas_dir: impl Into<PathBuf>) -> Self {
        Self {
            cas_dir: cas_dir.into(),
            maps: RwLock::new(CasMaps::default()),
            dedup_hits: AtomicU64::new(0),
            bytes_stored: AtomicU64::new(0),
            bytes_deduplicated: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn cas_dir(&self) -> &Path {
        &self.cas_dir
    }

    pub fn blob_path(&self, id: AssetId, kind: CasKind) -> PathBuf {
        self.cas_dir
            .join(format!("{}.{}", id.to_hex(), kind.extension()))
    }

    /// Writes `bytes` atomically (`<file>.tmp` -> `rename`) into `.sag_cache/cooked/cas/`
    /// only if not already present on disk.
    pub fn write_blob_if_missing(
        &self,
        id: AssetId,
        kind: CasKind,
        bytes: &[u8],
    ) -> Result<PathBuf, AssetError> {
        let target = self.blob_path(id, kind);
        if target.is_file() {
            self.dedup_hits.fetch_add(1, Ordering::Relaxed);
            self.bytes_deduplicated
                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
            self.maps
                .write()
                .blob_kinds
                .entry(id)
                .or_insert((kind, bytes.len() as u64));
            return Ok(target);
        }

        if !self.cas_dir.as_os_str().is_empty() {
            fs::create_dir_all(&self.cas_dir).map_err(|source| AssetError::Io {
                path: self.cas_dir.clone(),
                source,
            })?;
        }

        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self.cas_dir.join(format!(
            ".{}.{}.{}.tmp",
            id.to_hex(),
            std::process::id(),
            n
        ));
        {
            let mut file = File::create(&tmp).map_err(|source| AssetError::Io {
                path: tmp.clone(),
                source,
            })?;
            file.write_all(bytes).map_err(|source| AssetError::Io {
                path: tmp.clone(),
                source,
            })?;
            file.flush().map_err(|source| AssetError::Io {
                path: tmp.clone(),
                source,
            })?;
        }
        if let Err(err) = fs::rename(&tmp, &target) {
            if target.is_file() {
                let _ = fs::remove_file(&tmp);
            } else {
                let _ = fs::remove_file(&tmp);
                return Err(AssetError::Io {
                    path: target,
                    source: err,
                });
            }
        }

        let mut guard = self.maps.write();
        if guard
            .blob_kinds
            .insert(id, (kind, bytes.len() as u64))
            .is_none()
        {
            self.bytes_stored
                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        }
        Ok(target)
    }

    /// Inserts or deduplicates a cooked `.sagmesh` in RAM and (when `persist_disk` is true) on disk.
    pub fn put_mesh(
        &self,
        cooked: CookedMesh,
        persist_disk: bool,
    ) -> Result<AssetHandle<CookedMesh>, AssetError> {
        let id = cooked.asset_id;
        {
            let guard = self.maps.read();
            if let Some(existing) = guard.meshes.get(&id) {
                self.dedup_hits.fetch_add(1, Ordering::Relaxed);
                self.bytes_deduplicated
                    .fetch_add(existing.byte_size() as u64, Ordering::Relaxed);
                return Ok(AssetHandle::from_arc(id, Arc::clone(existing)));
            }
        }

        if persist_disk {
            let encoded = cooked.to_sagmesh_bytes();
            let _ = self.write_blob_if_missing(id, CasKind::Mesh, &encoded)?;
        }

        let mut guard = self.maps.write();
        if let Some(existing) = guard.meshes.get(&id) {
            self.dedup_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(AssetHandle::from_arc(id, Arc::clone(existing)));
        }
        let byte_len = cooked.byte_size() as u64;
        let arc = Arc::new(cooked);
        guard.meshes.insert(id, Arc::clone(&arc));
        if guard
            .blob_kinds
            .insert(id, (CasKind::Mesh, byte_len))
            .is_none()
        {
            self.bytes_stored.fetch_add(byte_len, Ordering::Relaxed);
        }
        Ok(AssetHandle::from_arc(id, arc))
    }

    pub fn get_mesh(&self, id: AssetId) -> Option<AssetHandle<CookedMesh>> {
        let guard = self.maps.read();
        guard
            .meshes
            .get(&id)
            .map(|arc| AssetHandle::from_arc(id, Arc::clone(arc)))
    }

    /// Inserts or deduplicates a cooked `.sagtex` texture in RAM and optionally on disk.
    pub fn put_texture(
        &self,
        cooked: CookedTexture,
        persist_disk: bool,
    ) -> Result<AssetHandle<CookedTexture>, AssetError> {
        let id = cooked.asset_id;
        {
            let guard = self.maps.read();
            if let Some(existing) = guard.textures.get(&id) {
                self.dedup_hits.fetch_add(1, Ordering::Relaxed);
                self.bytes_deduplicated
                    .fetch_add(existing.total_byte_len() as u64, Ordering::Relaxed);
                return Ok(AssetHandle::from_arc(id, Arc::clone(existing)));
            }
        }

        if persist_disk {
            let encoded = cooked.to_sagtex_bytes();
            let _ = self.write_blob_if_missing(id, CasKind::Texture, &encoded)?;
        }

        let mut guard = self.maps.write();
        if let Some(existing) = guard.textures.get(&id) {
            self.dedup_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(AssetHandle::from_arc(id, Arc::clone(existing)));
        }
        let byte_len = cooked.total_byte_len() as u64;
        let arc = Arc::new(cooked);
        guard.textures.insert(id, Arc::clone(&arc));
        if guard
            .blob_kinds
            .insert(id, (CasKind::Texture, byte_len))
            .is_none()
        {
            self.bytes_stored.fetch_add(byte_len, Ordering::Relaxed);
        }
        Ok(AssetHandle::from_arc(id, arc))
    }

    pub fn get_texture(&self, id: AssetId) -> Option<AssetHandle<CookedTexture>> {
        let guard = self.maps.read();
        guard
            .textures
            .get(&id)
            .map(|arc| AssetHandle::from_arc(id, Arc::clone(arc)))
    }

    /// Inserts or deduplicates a cooked `.sagaud` audio clip in RAM and optionally on disk.
    pub fn put_audio(
        &self,
        cooked: CookedAudio,
        persist_disk: bool,
    ) -> Result<AssetHandle<CookedAudio>, AssetError> {
        let id = cooked.asset_id;
        {
            let guard = self.maps.read();
            if let Some(existing) = guard.audio.get(&id) {
                self.dedup_hits.fetch_add(1, Ordering::Relaxed);
                self.bytes_deduplicated
                    .fetch_add(existing.raw_bytes.len() as u64, Ordering::Relaxed);
                return Ok(AssetHandle::from_arc(id, Arc::clone(existing)));
            }
        }

        if persist_disk {
            let _ = self.write_blob_if_missing(id, CasKind::Audio, &cooked.raw_bytes)?;
        }

        let mut guard = self.maps.write();
        if let Some(existing) = guard.audio.get(&id) {
            self.dedup_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(AssetHandle::from_arc(id, Arc::clone(existing)));
        }
        let byte_len = cooked.raw_bytes.len() as u64;
        let arc = Arc::new(cooked);
        guard.audio.insert(id, Arc::clone(&arc));
        if guard
            .blob_kinds
            .insert(id, (CasKind::Audio, byte_len))
            .is_none()
        {
            self.bytes_stored.fetch_add(byte_len, Ordering::Relaxed);
        }
        Ok(AssetHandle::from_arc(id, arc))
    }

    pub fn get_audio(&self, id: AssetId) -> Option<AssetHandle<CookedAudio>> {
        let guard = self.maps.read();
        guard
            .audio
            .get(&id)
            .map(|arc| AssetHandle::from_arc(id, Arc::clone(arc)))
    }

    pub fn stats(&self) -> CasStats {
        let guard = self.maps.read();
        CasStats {
            unique_blobs: guard.blob_kinds.len(),
            mesh_entries: guard.meshes.len(),
            texture_entries: guard.textures.len(),
            audio_entries: guard.audio.len(),
            dedup_hits: self.dedup_hits.load(Ordering::Relaxed),
            bytes_stored: self.bytes_stored.load(Ordering::Relaxed),
            bytes_deduplicated: self.bytes_deduplicated.load(Ordering::Relaxed),
        }
    }

    /// Packs all resident/on-disk CAS blobs into a deterministic 64-byte aligned `.sagpak`
    /// shipping archive (`sag build --release`, `TDD-005` §6).
    pub fn pack_sagpak(&self, output_path: &Path) -> Result<usize, AssetError> {
        let entries: Vec<(AssetId, CasKind, Vec<u8>)> = {
            let guard = self.maps.read();
            let mut list = Vec::with_capacity(guard.blob_kinds.len());
            for (&id, &(kind, _)) in &guard.blob_kinds {
                let bytes = match kind {
                    CasKind::Mesh => {
                        if let Some(m) = guard.meshes.get(&id) {
                            m.to_sagmesh_bytes()
                        } else {
                            self.read_disk_blob(id, kind)?
                        }
                    }
                    CasKind::Texture => {
                        if let Some(t) = guard.textures.get(&id) {
                            t.to_sagtex_bytes()
                        } else {
                            self.read_disk_blob(id, kind)?
                        }
                    }
                    CasKind::Audio => {
                        if let Some(a) = guard.audio.get(&id) {
                            a.raw_bytes.clone()
                        } else {
                            self.read_disk_blob(id, kind)?
                        }
                    }
                    CasKind::Raw => self.read_disk_blob(id, kind)?,
                };
                list.push((id, kind, bytes));
            }
            list
        };

        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|source| AssetError::Io {
                    path: parent.to_path_buf(),
                    source,
                })?;
            }
        }

        // Header: 8B magic + 4B count + 4B reserved = 16B
        // TOC entry: 16B AssetId + 8B offset + 8B len + 4B crc32 + 1B kind + 3B pad = 40B
        let header_size = 16usize;
        let toc_size = entries.len() * 40;
        let mut cursor = align_up(header_size + toc_size, 64);

        let mut toc_bytes = Vec::with_capacity(toc_size);
        let mut offsets = Vec::with_capacity(entries.len());
        for (id, kind, payload) in &entries {
            let crc = crc32fast::hash(payload);
            offsets.push(cursor);
            toc_bytes.extend_from_slice(&id.0.to_le_bytes());
            toc_bytes.extend_from_slice(&(cursor as u64).to_le_bytes());
            toc_bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            toc_bytes.extend_from_slice(&crc.to_le_bytes());
            toc_bytes.push(*kind as u8);
            toc_bytes.extend_from_slice(&[0u8; 3]);
            cursor = align_up(cursor + payload.len(), 64);
        }

        let mut out = Vec::with_capacity(cursor);
        out.extend_from_slice(SAGPAK_MAGIC);
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&toc_bytes);

        for (idx, (_, _, payload)) in entries.iter().enumerate() {
            let target_off = offsets[idx];
            if out.len() < target_off {
                out.resize(target_off, 0);
            }
            out.extend_from_slice(payload);
        }

        fs::write(output_path, &out).map_err(|source| AssetError::Io {
            path: output_path.to_path_buf(),
            source,
        })?;

        Ok(entries.len())
    }

    fn read_disk_blob(&self, id: AssetId, kind: CasKind) -> Result<Vec<u8>, AssetError> {
        let path = self.blob_path(id, kind);
        let mut buf = Vec::new();
        let mut f = File::open(&path).map_err(|source| AssetError::Io { path, source })?;
        f.read_to_end(&mut buf).map_err(|source| AssetError::Io {
            path: self.blob_path(id, kind),
            source,
        })?;
        Ok(buf)
    }
}

#[inline]
const fn align_up(val: usize, align: usize) -> usize {
    (val + (align - 1)) & !(align - 1)
}

/// Entry metadata inside a memory-mapped `.sagpak` shipping archive.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SagPakTocEntry {
    pub id: AssetId,
    pub kind: CasKind,
    pub offset: u64,
    pub byte_len: u64,
    pub crc32: u32,
}

/// Zero-copy `memmap2` `.sagpak` archive reader for shipping builds.
pub struct SagPakArchive {
    mmap: Mmap,
    toc: BTreeMap<AssetId, SagPakTocEntry>,
}

impl fmt::Debug for SagPakArchive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SagPakArchive")
            .field("entries", &self.toc.len())
            .field("byte_len", &self.mmap.len())
            .finish()
    }
}

impl SagPakArchive {
    pub fn open(path: &Path) -> Result<Self, AssetError> {
        let file = File::open(path).map_err(|source| AssetError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        // SAFETY: Shipping `.sagpak` archives are read-only immutable asset packs on disk.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|source| AssetError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if mmap.len() < 16 || &mmap[..8] != SAGPAK_MAGIC {
            return Err(AssetError::UnsupportedFormat(
                "invalid .sagpak header magic".to_string(),
            ));
        }
        let count = u32::from_le_bytes([mmap[8], mmap[9], mmap[10], mmap[11]]) as usize;
        let toc_end = 16usize.saturating_add(count.saturating_mul(40));
        if mmap.len() < toc_end {
            return Err(AssetError::UnsupportedFormat(
                "truncated .sagpak TOC".to_string(),
            ));
        }

        let mut toc = BTreeMap::new();
        for i in 0..count {
            let base = 16 + i * 40;
            let mut id_bytes = [0u8; 16];
            id_bytes.copy_from_slice(&mmap[base..base + 16]);
            let id = AssetId(u128::from_le_bytes(id_bytes));
            let offset = u64::from_le_bytes(mmap[base + 16..base + 24].try_into().unwrap());
            let byte_len = u64::from_le_bytes(mmap[base + 24..base + 32].try_into().unwrap());
            let crc32 = u32::from_le_bytes(mmap[base + 32..base + 36].try_into().unwrap());
            let kind = CasKind::from_u8(mmap[base + 36]).ok_or_else(|| {
                AssetError::UnsupportedFormat(format!("unknown .sagpak CasKind {}", mmap[base + 36]))
            })?;
            let end = offset.saturating_add(byte_len) as usize;
            if end > mmap.len() {
                return Err(AssetError::UnsupportedFormat(
                    "out-of-bounds .sagpak payload slice".to_string(),
                ));
            }
            toc.insert(
                id,
                SagPakTocEntry {
                    id,
                    kind,
                    offset,
                    byte_len,
                    crc32,
                },
            );
        }

        Ok(Self { mmap, toc })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.toc.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.toc.is_empty()
    }

    /// Returns a zero-copy slice directly into the memory-mapped `.sagpak` file, verifying CRC32.
    pub fn get_verified_slice(&self, id: AssetId) -> Option<&[u8]> {
        let entry = self.toc.get(&id)?;
        let start = entry.offset as usize;
        let end = start + (entry.byte_len as usize);
        let slice = &self.mmap[start..end];
        if crc32fast::hash(slice) == entry.crc32 {
            Some(slice)
        } else {
            None
        }
    }
}
