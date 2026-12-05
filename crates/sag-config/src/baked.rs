//! `.rodata`-compatible [`BakedConfigTable`] indexed in O(1) by [`ConfigHandle(u16)`]
//! (`TDD-001` §1/§6, `TDD-004` §2/§3).

use std::any::TypeId;
use std::collections::BTreeMap;
use std::sync::Arc;

use bytemuck::Pod;
use sag_kernel::{hash_bytes_u64, hash_str_u64};
use serde::{Deserialize, Serialize};

use crate::store::ConfigStore;
use crate::types::{ConfigDocument, ConfigError};

const RODATA_MAGIC: &[u8; 8] = b"SAGCFG02";

/// Compact 16-bit O(1) handle into [`BakedConfigTable`] (`TDD-001` / `TDD-004`).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct ConfigHandle(pub u16);

impl ConfigHandle {
    pub const INVALID: Self = Self(u16::MAX);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Optional trait implemented for `#[repr(C)] Pod` config structs to sync fields from a [`ConfigDocument`].
pub trait SagConfigBake: Pod + Send + Sync + 'static {
    const CONFIG_NAME: &'static str;
    fn sync_from_document(&mut self, doc: &ConfigDocument);
}

type RawBakedSyncFn = Arc<dyn Fn(&ConfigDocument, &mut [u8]) + Send + Sync>;

#[derive(Clone)]
struct BakedSlot {
    name: String,
    name_hash: u64,
    type_id: Option<TypeId>,
    slab_offset: usize,
    byte_len: usize,
    sync_fn: Option<RawBakedSyncFn>,
}

fn extract_doc_stem(name: &str) -> &str {
    let file_part = name.rsplit(['/', '\\']).next().unwrap_or(name);
    file_part.strip_suffix(".ron").unwrap_or(file_part)
}

/// Dense binary table of `#[repr(C)] Pod` configuration structs indexed by [`ConfigHandle(u16)`].
///
/// - **Shipping Mode:** Decoded directly from `.rodata` bytes in O(1) with zero disk I/O.
/// - **Dev Mode:** Hot-synced from [`ConfigStore`] and mirrored as a single contiguous byte slab
///   into WASM sandboxes (`as_wasm_slab()`).
#[derive(Clone)]
pub struct BakedConfigTable {
    slots: Vec<BakedSlot>,
    slab: Vec<u8>,
    by_name: BTreeMap<String, ConfigHandle>,
    by_hash: BTreeMap<u64, ConfigHandle>,
    by_type: BTreeMap<TypeId, ConfigHandle>,
    bake_hash: u64,
}

impl std::fmt::Debug for BakedConfigTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BakedConfigTable")
            .field("slot_count", &self.slots.len())
            .field("slab_bytes", &self.slab.len())
            .field("bake_hash", &self.bake_hash)
            .finish()
    }
}

impl Default for BakedConfigTable {
    fn default() -> Self {
        Self::new()
    }
}

impl BakedConfigTable {
    pub fn new() -> Self {
        let mut table = Self {
            slots: Vec::new(),
            slab: Vec::new(),
            by_name: BTreeMap::new(),
            by_hash: BTreeMap::new(),
            by_type: BTreeMap::new(),
            bake_hash: 0,
        };
        table.recompute_hash();
        table
    }

    /// Number of registered config structs.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Deterministic 64-bit BLAKE3 fingerprint of the entire baked binary slab (verified in `sag-net` handshakes).
    #[inline]
    pub fn bake_hash(&self) -> u64 {
        self.bake_hash
    }

    /// Contiguous 16-byte-aligned binary config slab mirrored into WASM guest windows.
    #[inline]
    pub fn as_wasm_slab(&self) -> &[u8] {
        &self.slab
    }

    /// Registers a `Pod` config struct implementing [`SagConfigBake`] and returns its [`ConfigHandle`].
    pub fn register_bakeable<T: SagConfigBake>(&mut self, default_val: T) -> ConfigHandle {
        let sync: RawBakedSyncFn = Arc::new(|doc: &ConfigDocument, bytes: &mut [u8]| {
            if let Ok(val) = bytemuck::try_from_bytes_mut::<T>(bytes) {
                val.sync_from_document(doc);
            }
        });
        self.register_raw(
            T::CONFIG_NAME,
            Some(TypeId::of::<T>()),
            bytemuck::bytes_of(&default_val),
            Some(sync),
        )
    }

    /// Registers any `Pod` config struct by document name with an optional custom sync function.
    pub fn register_pod<T: Pod + 'static>(
        &mut self,
        doc_name: &str,
        default_val: T,
        sync_fn: Option<fn(&ConfigDocument, &mut T)>,
    ) -> ConfigHandle {
        let raw_sync: Option<RawBakedSyncFn> = sync_fn.map(|f| {
            Arc::new(move |doc: &ConfigDocument, bytes: &mut [u8]| {
                if let Ok(val) = bytemuck::try_from_bytes_mut::<T>(bytes) {
                    f(doc, val);
                }
            }) as RawBakedSyncFn
        });
        self.register_raw(
            doc_name,
            Some(TypeId::of::<T>()),
            bytemuck::bytes_of(&default_val),
            raw_sync,
        )
    }

    /// Registers a `Pod` config struct with a stateless document-to-bytes synchronizer.
    pub fn register_pod_raw<T: Pod + 'static>(
        &mut self,
        doc_name: &str,
        default_val: T,
        sync_raw: fn(&ConfigDocument, &mut [u8]),
    ) -> ConfigHandle {
        self.register_raw(
            doc_name,
            Some(TypeId::of::<T>()),
            bytemuck::bytes_of(&default_val),
            Some(Arc::new(sync_raw)),
        )
    }

    fn register_raw(
        &mut self,
        doc_name: &str,
        type_id: Option<TypeId>,
        initial_bytes: &[u8],
        sync_fn: Option<RawBakedSyncFn>,
    ) -> ConfigHandle {
        if let Some(&existing) = self.by_name.get(doc_name) {
            let slot = &mut self.slots[existing.index()];
            if slot.byte_len == initial_bytes.len() {
                self.slab[slot.slab_offset..slot.slab_offset + slot.byte_len]
                    .copy_from_slice(initial_bytes);
                if sync_fn.is_some() {
                    slot.sync_fn = sync_fn;
                }
                if let Some(tid) = type_id {
                    slot.type_id = Some(tid);
                    self.by_type.insert(tid, existing);
                }
                self.recompute_hash();
                return existing;
            }
        }

        assert!(
            self.slots.len() < (u16::MAX as usize),
            "BakedConfigTable exceeded 65,534 ConfigHandles"
        );
        // Pad every slot start to 16-byte alignment inside the contiguous slab.
        let aligned_start = (self.slab.len() + 15) & !15;
        if aligned_start > self.slab.len() {
            self.slab.resize(aligned_start, 0);
        }
        let byte_len = initial_bytes.len();
        self.slab.extend_from_slice(initial_bytes);

        let handle = ConfigHandle(self.slots.len() as u16);
        let name_hash = hash_str_u64(doc_name);
        self.slots.push(BakedSlot {
            name: doc_name.to_string(),
            name_hash,
            type_id,
            slab_offset: aligned_start,
            byte_len,
            sync_fn,
        });
        self.by_name.insert(doc_name.to_string(), handle);
        self.by_hash.insert(name_hash, handle);
        if let Some(tid) = type_id {
            self.by_type.insert(tid, handle);
        }
        self.recompute_hash();
        handle
    }

    /// O(1) zero-hash lookup of a `Pod` config struct by [`ConfigHandle`].
    #[inline]
    pub fn get<T: Pod>(&self, handle: ConfigHandle) -> Option<&T> {
        let slot = self.slots.get(handle.index())?;
        let slice = self.slab.get(slot.slab_offset..slot.slab_offset + slot.byte_len)?;
        bytemuck::try_from_bytes::<T>(slice).ok()
    }

    /// Overwrites a `Pod` config struct in-place by [`ConfigHandle`].
    pub fn set<T: Pod>(&mut self, handle: ConfigHandle, value: T) -> bool {
        let Some(slot) = self.slots.get(handle.index()) else {
            return false;
        };
        let bytes = bytemuck::bytes_of(&value);
        if bytes.len() != slot.byte_len {
            return false;
        }
        self.slab[slot.slab_offset..slot.slab_offset + slot.byte_len].copy_from_slice(bytes);
        self.recompute_hash();
        true
    }

    /// Looks up a registered `Pod` config by static Rust type.
    #[inline]
    pub fn get_by_type<T: Pod + 'static>(&self) -> Option<&T> {
        let &handle = self.by_type.get(&TypeId::of::<T>())?;
        self.get::<T>(handle)
    }

    /// Resolves a document name (e.g. `"dash"`, `"configs/dash"`, or `"configs\\dash.ron"`) to its [`ConfigHandle`].
    pub fn handle_of(&self, name: &str) -> Option<ConfigHandle> {
        if let Some(&h) = self.by_name.get(name) {
            return Some(h);
        }
        let stem = extract_doc_stem(name);
        self.by_name.get(stem).copied()
    }

    /// Returns `(slab_offset, byte_len)` for `handle` inside [`Self::as_wasm_slab`].
    #[inline]
    pub fn slab_span(&self, handle: ConfigHandle) -> Option<(u32, u32)> {
        let slot = self.slots.get(handle.index())?;
        Some((slot.slab_offset as u32, slot.byte_len as u32))
    }

    /// Returns `(slab_offset, byte_len)` by `name_hash` (`hash_str_u64(doc_name)`).
    #[inline]
    pub fn slab_span_by_hash(&self, name_hash: u64) -> Option<(u32, u32)> {
        let &h = self.by_hash.get(&name_hash)?;
        self.slab_span(h)
    }

    /// Synchronizes all registered `Pod` slots from `store` and updates `bake_hash()`.
    pub fn sync_from_store(&mut self, store: &ConfigStore) {
        for slot in &self.slots {
            let Some(ref sync_fn) = slot.sync_fn else {
                continue;
            };
            let stem = extract_doc_stem(&slot.name);
            let doc = store.get_doc(&slot.name).or_else(|| store.get_doc(stem));
            if let Some(doc) = doc {
                let slice = &mut self.slab[slot.slab_offset..slot.slab_offset + slot.byte_len];
                sync_fn(doc, slice);
            }
        }
        self.recompute_hash();
    }

    /// Serializes this table into a deterministic `.rodata` binary blob for `sag build --release`.
    pub fn encode_rodata_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + self.slots.len() * 32 + self.slab.len());
        out.extend_from_slice(RODATA_MAGIC);
        out.extend_from_slice(&(self.slots.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.slab.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.bake_hash.to_le_bytes());

        for slot in &self.slots {
            let name_bytes = slot.name.as_bytes();
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&slot.name_hash.to_le_bytes());
            out.extend_from_slice(&(slot.slab_offset as u32).to_le_bytes());
            out.extend_from_slice(&(slot.byte_len as u32).to_le_bytes());
        }
        out.extend_from_slice(&self.slab);
        out
    }

    /// Reconstructs a [`BakedConfigTable`] from a `.rodata` blob with integrity verification.
    pub fn from_rodata_bytes(bytes: &[u8]) -> Result<Self, ConfigError> {
        if bytes.len() < 22 || &bytes[0..8] != RODATA_MAGIC {
            return Err(ConfigError::Ron("invalid BakedConfigTable .rodata header".into()));
        }
        let slot_count = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let slab_len = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let expected_hash = u64::from_le_bytes(bytes[14..22].try_into().unwrap());

        let mut cursor = 22usize;
        let mut slots = Vec::with_capacity(slot_count);
        let mut by_name = BTreeMap::new();
        let mut by_hash = BTreeMap::new();

        for idx in 0..slot_count {
            if cursor + 2 > bytes.len() {
                return Err(ConfigError::Ron("truncated .rodata slot name length".into()));
            }
            let name_len = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
            cursor += 2;
            if cursor + name_len + 16 > bytes.len() {
                return Err(ConfigError::Ron("truncated .rodata slot descriptor".into()));
            }
            let name = std::str::from_utf8(&bytes[cursor..cursor + name_len])
                .map_err(|e| ConfigError::Ron(e.to_string()))?
                .to_string();
            cursor += name_len;
            let name_hash = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
            cursor += 8;
            let slab_offset =
                u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4;
            let byte_len =
                u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4;

            if slab_offset.saturating_add(byte_len) > slab_len {
                return Err(ConfigError::Ron("corrupt .rodata slot bounds".into()));
            }
            let handle = ConfigHandle(idx as u16);
            by_name.insert(name.clone(), handle);
            by_hash.insert(name_hash, handle);
            slots.push(BakedSlot {
                name,
                name_hash,
                type_id: None,
                slab_offset,
                byte_len,
                sync_fn: None,
            });
        }

        if cursor + slab_len != bytes.len() {
            return Err(ConfigError::Ron("mismatched .rodata slab byte length".into()));
        }
        let slab = bytes[cursor..cursor + slab_len].to_vec();

        let mut table = Self {
            slots,
            slab,
            by_name,
            by_hash,
            by_type: BTreeMap::new(),
            bake_hash: 0,
        };
        table.recompute_hash();
        if table.bake_hash != expected_hash {
            return Err(ConfigError::Ron("BakedConfigTable .rodata hash mismatch".into()));
        }
        Ok(table)
    }

    fn recompute_hash(&mut self) {
        let mut buf = Vec::with_capacity(16 + self.slots.len() * 16 + self.slab.len());
        buf.extend_from_slice(RODATA_MAGIC);
        buf.extend_from_slice(&(self.slots.len() as u32).to_le_bytes());
        for s in &self.slots {
            buf.extend_from_slice(&s.name_hash.to_le_bytes());
            buf.extend_from_slice(&(s.byte_len as u32).to_le_bytes());
        }
        buf.extend_from_slice(&self.slab);
        self.bake_hash = hash_bytes_u64(&buf);
    }
}
