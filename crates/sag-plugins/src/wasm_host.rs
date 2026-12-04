//! Sandboxed `wasmtime` (`>= 29` / `30.x`) WASM host for Tier-2 gameplay plugins (`TDD-004` §3.3).
//!
//! Combines:
//! - Shared `Engine` with `consume_fuel(true)`, `epoch_interruption(true)`, and `cranelift_nan_canonicalization(true)`.
//! - Cooperative `50 ms` background `EpochWatchdog` thread + per-tick CPU fuel limits.
//! - Content-addressed in-memory + `.cwasm` AOT precompiled `Module` cache (compiling once on hot-swap!).
//! - Zero-encode `64 KiB` [`SagColumnView`] window execution (`FLAG_COL_WRITTEN` selective writeback)
//!   alongside legacy v1 `EntityBatchRow` compatibility.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use parking_lot::Mutex;
use sag_sdk::{
    EntityBatchRow, PluginManifestDto, RawPluginCommand, SagColumnView, SagWindowHeader,
    FLAG_COL_WRITABLE, FLAG_COL_WRITTEN, SAG_ABI_VERSION, SAG_MAX_SYSTEM_COLUMNS,
    SAG_WINDOW_BYTES, SAG_WINDOW_HEADER_BYTES,
};
use serde::{Deserialize, Serialize};
use wasmtime::{
    Config, Engine, Instance, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, Trap,
    TypedFunc,
};

use crate::error::PluginError;

/// Default maximum linear memory allowed per WASM plugin sandbox (`32 MiB`).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 32 * 1024 * 1024;
/// Default CPU fuel budget per fixed simulation tick per plugin (`5,000,000` instructions).
pub const DEFAULT_FUEL_PER_TICK: u64 = 5_000_000;
/// Watchdog tick interval (`25 ms` * `3` epochs = `50–75 ms` cooperative hard wall-clock ceiling).
const EPOCH_TICK_INTERVAL_MS: u64 = 25;
const EPOCH_DEADLINE_TICKS: u64 = 3;

/// Resource limits enforced on a sandboxed [`WasmPluginInstance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmSandboxLimits {
    /// Hard ceiling on WASM linear memory in bytes.
    pub max_memory_bytes: usize,
    /// Per-tick instruction fuel budget before trapping with [`PluginError::FuelExhausted`].
    pub fuel_per_tick: u64,
}

impl Default for WasmSandboxLimits {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            fuel_per_tick: DEFAULT_FUEL_PER_TICK,
        }
    }
}

/// Shared Wasmtime 30 `Engine`, cooperative `EpochWatchdog`, and `[u8; 32]` -> `Module` / `.cwasm` cache.
pub struct WasmHostEngine {
    engine: Engine,
    module_cache: Mutex<BTreeMap<[u8; 32], Module>>,
}

impl WasmHostEngine {
    pub fn global() -> &'static Arc<Self> {
        static GLOBAL: OnceLock<Arc<WasmHostEngine>> = OnceLock::new();
        GLOBAL.get_or_init(|| {
            let mut config = Config::new();
            config.consume_fuel(true);
            config.epoch_interruption(true);
            config.cranelift_nan_canonicalization(true);
            config.wasm_relaxed_simd(false);

            let engine = Engine::new(&config).expect("failed to initialize Wasmtime 30 Engine");
            let watchdog_engine = engine.clone();
            let _ = std::thread::Builder::new()
                .name("sag-wasm-epoch-watchdog".into())
                .spawn(move || loop {
                    std::thread::sleep(Duration::from_millis(EPOCH_TICK_INTERVAL_MS));
                    watchdog_engine.increment_epoch();
                });

            Arc::new(Self {
                engine,
                module_cache: Mutex::new(BTreeMap::new()),
            })
        })
    }

    #[inline]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Compiles `wasm_bytes` once per `wasm_hash` (with optional `.cwasm` disk AOT cache in `aot_dir`).
    pub fn get_or_compile_module(
        &self,
        wasm_bytes: &[u8],
        wasm_hash: [u8; 32],
        aot_dir: Option<&Path>,
    ) -> Result<Module, PluginError> {
        let hex_hash: String = wasm_hash.iter().map(|b| format!("{b:02x}")).collect();

        if let Some(cached) = self.module_cache.lock().get(&wasm_hash).cloned() {
            if let Some(dir) = aot_dir {
                let cwasm_path = dir.join(format!("{hex_hash}.cwasm"));
                if !cwasm_path.is_file() && std::fs::create_dir_all(dir).is_ok() {
                    if let Ok(serialized) = cached.serialize() {
                        let tmp_path = dir.join(format!(".{hex_hash}.cwasm.tmp"));
                        if std::fs::write(&tmp_path, serialized).is_ok() {
                            let _ = std::fs::rename(&tmp_path, &cwasm_path);
                        }
                    }
                }
            }
            return Ok(cached);
        }

        if let Some(dir) = aot_dir {
            let cwasm_path = dir.join(format!("{hex_hash}.cwasm"));
            if cwasm_path.is_file() {
                // SAFETY: `.cwasm` artifact in local engine `.sag_cache/aot` keyed by BLAKE3 + Wasmtime compatibility check.
                if let Ok(module) = unsafe { Module::deserialize_file(&self.engine, &cwasm_path) }
                {
                    self.module_cache.lock().insert(wasm_hash, module.clone());
                    return Ok(module);
                }
            }
        }

        let module = Module::new(&self.engine, wasm_bytes)
            .map_err(|e| PluginError::Compile(e.to_string()))?;

        if let Some(dir) = aot_dir {
            if std::fs::create_dir_all(dir).is_ok() {
                if let Ok(serialized) = module.serialize() {
                    let cwasm_path = dir.join(format!("{hex_hash}.cwasm"));
                    let tmp_path = dir.join(format!(".{hex_hash}.cwasm.tmp"));
                    if std::fs::write(&tmp_path, serialized).is_ok() {
                        let _ = std::fs::rename(&tmp_path, &cwasm_path);
                    }
                }
            }
        }

        self.module_cache.lock().insert(wasm_hash, module.clone());
        Ok(module)
    }
}

struct HostState {
    limits: StoreLimits,
}

type LegacyV1Funcs = (TypedFunc<u32, u32>, TypedFunc<(u32, u32), u32>);

enum GuestEntryExports {
    /// v2.0 Zero-Encode 64 KiB `SagColumnView` Window ABI (`export_sag_plugin!`)
    V2ColumnWindow {
        window_ptr: u32,
        fn_system_exec: TypedFunc<u32, u32>,
        legacy_v1: Option<LegacyV1Funcs>,
    },
    /// Legacy v1 `EntityBatchRow` ABI (`export_wasm_plugin!` / WAT fixtures)
    V1BatchRow {
        fn_alloc: TypedFunc<u32, u32>,
        fn_tick: TypedFunc<(u32, u32), u32>,
    },
}

/// Input column slice descriptor passed into [`WasmPluginInstance::exec_column_window`].
pub struct HostColumnBinding<'a> {
    pub component_id: u16,
    pub writable: bool,
    pub elem_size: usize,
    pub name_hash: u32,
    pub data: &'a mut [u8],
}

/// Live sandboxed WASM plugin instance backed by `wasmtime` 30.
pub struct WasmPluginInstance {
    name: String,
    limits: WasmSandboxLimits,
    store: Store<HostState>,
    memory: Memory,
    exports: GuestEntryExports,
    manifest: Option<PluginManifestDto>,
    scratch_bytes: Vec<u8>,
    /// Fuel consumed during the most recent execution call.
    pub last_fuel_used: u64,
    /// Deterministic BLAKE3 digest of the loaded `.wasm` module bytes.
    pub wasm_hash: [u8; 32],
}

impl std::fmt::Debug for WasmPluginInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmPluginInstance")
            .field("name", &self.name)
            .field("abi_v2", &self.is_v2_column_abi())
            .field("limits", &self.limits)
            .field("last_fuel_used", &self.last_fuel_used)
            .field("wasm_hash", &self.wasm_hash)
            .finish_non_exhaustive()
    }
}

impl WasmPluginInstance {
    /// Compiles (or reuses cached `Module`) and instantiates `wasm_bytes` inside a fuel-, epoch-,
    /// and memory-capped Wasmtime 30 sandbox.
    pub fn from_bytes(
        name: impl Into<String>,
        wasm_bytes: &[u8],
        limits: WasmSandboxLimits,
    ) -> Result<Self, PluginError> {
        Self::from_bytes_with_aot(name, wasm_bytes, limits, None)
    }

    /// Instantiates `wasm_bytes` with an optional `.cwasm` AOT cache directory (`TDD-004` §3.3).
    pub fn from_bytes_with_aot(
        name: impl Into<String>,
        wasm_bytes: &[u8],
        limits: WasmSandboxLimits,
        aot_dir: Option<&Path>,
    ) -> Result<Self, PluginError> {
        let name = name.into();
        let wasm_hash = *blake3::hash(wasm_bytes).as_bytes();
        let host = WasmHostEngine::global();
        let module = host.get_or_compile_module(wasm_bytes, wasm_hash, aot_dir)?;

        let store_limits = StoreLimitsBuilder::new()
            .memory_size(limits.max_memory_bytes)
            .build();
        let mut store = Store::new(
            host.engine(),
            HostState {
                limits: store_limits,
            },
        );
        store.limiter(|state| &mut state.limits);
        store
            .set_fuel(limits.fuel_per_tick)
            .map_err(|e| PluginError::Compile(format!("failed to set initial fuel: {e}")))?;
        store.epoch_deadline_trap();
        store.set_epoch_deadline(EPOCH_DEADLINE_TICKS);

        let instance =
            Instance::new(&mut store, &module, &[]).map_err(classify_instantiation_error)?;

        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or(PluginError::MissingExport("memory"))?;

        // Probe for v2.0 `SagColumnView` ABI first (`sag_abi_version == 2`).
        let abi_ver = instance
            .get_typed_func::<(), u32>(&mut store, "sag_abi_version")
            .ok()
            .and_then(|f| f.call(&mut store, ()).ok());

        let (exports, manifest) = if abi_ver == Some(SAG_ABI_VERSION) {
            let fn_win_ptr = instance
                .get_typed_func::<(), u32>(&mut store, "sag_window_ptr")
                .map_err(|_| PluginError::MissingExport("sag_window_ptr"))?;
            let fn_man_ptr = instance
                .get_typed_func::<(), u32>(&mut store, "sag_manifest_ptr")
                .map_err(|_| PluginError::MissingExport("sag_manifest_ptr"))?;
            let fn_man_len = instance
                .get_typed_func::<(), u32>(&mut store, "sag_manifest_len")
                .map_err(|_| PluginError::MissingExport("sag_manifest_len"))?;
            let fn_system_exec = instance
                .get_typed_func::<u32, u32>(&mut store, "sag_system_exec")
                .map_err(|_| PluginError::MissingExport("sag_system_exec"))?;

            let window_ptr = fn_win_ptr
                .call(&mut store, ())
                .map_err(classify_runtime_error)?;
            let win_end = (window_ptr as usize)
                .checked_add(SAG_WINDOW_BYTES)
                .ok_or_else(|| PluginError::InvalidGuestMemory("window_ptr overflow".into()))?;
            let mem_len = memory.data_size(&store);
            if win_end > mem_len || !(window_ptr as usize).is_multiple_of(64) {
                return Err(PluginError::InvalidGuestMemory(format!(
                    "guest sag_window_ptr {window_ptr} (..{win_end}) invalid or not 64B-aligned in {mem_len}B memory"
                )));
            }

            let man_len = fn_man_len
                .call(&mut store, ())
                .map_err(classify_runtime_error)? as usize;
            let man_ptr = fn_man_ptr
                .call(&mut store, ())
                .map_err(classify_runtime_error)? as usize;
            let post_mem_len = memory.data_size(&store);
            if man_ptr.saturating_add(man_len) > post_mem_len {
                return Err(PluginError::InvalidGuestMemory(
                    "sag_manifest_ptr..len exceeds guest linear memory".into(),
                ));
            }
            let manifest_slice = &memory.data(&store)[man_ptr..man_ptr + man_len];
            let parsed_manifest: PluginManifestDto = serde_json::from_slice(manifest_slice)
                .map_err(|e| PluginError::Compile(format!("invalid PluginManifestDto JSON: {e}")))?;

            let legacy_v1 = match (
                instance.get_typed_func::<u32, u32>(&mut store, "sag_alloc"),
                instance.get_typed_func::<(u32, u32), u32>(&mut store, "sag_plugin_tick"),
            ) {
                (Ok(fa), Ok(ft)) => Some((fa, ft)),
                _ => None,
            };

            (
                GuestEntryExports::V2ColumnWindow {
                    window_ptr,
                    fn_system_exec,
                    legacy_v1,
                },
                Some(parsed_manifest),
            )
        } else {
            let fn_alloc = instance
                .get_typed_func::<u32, u32>(&mut store, "sag_alloc")
                .map_err(|_| PluginError::MissingExport("sag_alloc"))?;

            let fn_tick = instance
                .get_typed_func::<(u32, u32), u32>(&mut store, "sag_plugin_tick")
                .map_err(|_| PluginError::MissingExport("sag_plugin_tick"))?;

            (GuestEntryExports::V1BatchRow { fn_alloc, fn_tick }, None)
        };

        let init_remaining = store.get_fuel().unwrap_or(limits.fuel_per_tick);
        let init_used = limits.fuel_per_tick.saturating_sub(init_remaining);

        Ok(Self {
            name,
            limits,
            store,
            memory,
            exports,
            manifest,
            scratch_bytes: Vec::new(),
            last_fuel_used: init_used,
            wasm_hash,
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn limits(&self) -> WasmSandboxLimits {
        self.limits
    }

    #[inline]
    pub fn wasm_hash(&self) -> [u8; 32] {
        self.wasm_hash
    }

    #[inline]
    pub fn last_fuel_used(&self) -> u64 {
        self.last_fuel_used
    }

    #[inline]
    pub fn is_v2_column_abi(&self) -> bool {
        matches!(self.exports, GuestEntryExports::V2ColumnWindow { .. })
    }

    #[inline]
    pub fn manifest(&self) -> Option<&PluginManifestDto> {
        self.manifest.as_ref()
    }

    /// Executes `system_idx` of a v2.0 `SagPlugin` over a single ECS chunk's contiguous `Pod` columns
    /// using the `64 KiB` 64B-aligned `SagColumnView` guest window (`0` field-by-field row encoding!).
    ///
    /// Copies back **ONLY** columns stamped with `FLAG_COL_WRITTEN` by the guest, returning
    /// `(written_column_count, commands)`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_column_window(
        &mut self,
        system_idx: u32,
        row_count: usize,
        fixed_dt: f32,
        tick: u64,
        world_seed: u64,
        cfg_window_blob: &[u8],
        columns: &mut [HostColumnBinding<'_>],
    ) -> Result<(u32, Vec<RawPluginCommand>), PluginError> {
        let GuestEntryExports::V2ColumnWindow {
            window_ptr,
            fn_system_exec,
            ..
        } = &self.exports
        else {
            return Err(PluginError::MissingExport("sag_system_exec"));
        };
        let win_base = *window_ptr as usize;
        let exec_fn = fn_system_exec.clone();

        if columns.len() > SAG_MAX_SYSTEM_COLUMNS {
            return Err(PluginError::InvalidGuestMemory(format!(
                "system column count {} exceeds SAG_MAX_SYSTEM_COLUMNS ({SAG_MAX_SYSTEM_COLUMNS})",
                columns.len()
            )));
        }
        if row_count == 0 {
            self.last_fuel_used = 0;
            return Ok((0, Vec::new()));
        }

        // Layout columns at 64-byte-aligned offsets inside `[320 .. 65536]`
        let mut cursor = SAG_WINDOW_HEADER_BYTES;
        let mut views = [SagColumnView::default(); SAG_MAX_SYSTEM_COLUMNS];
        for (i, col) in columns.iter().enumerate() {
            cursor = (cursor + 63) & !63;
            let byte_len = row_count.saturating_mul(col.elem_size);
            if col.data.len() < byte_len {
                return Err(PluginError::InvalidGuestMemory(
                    "host column slice shorter than row_count * elem_size".into(),
                ));
            }
            views[i] = SagColumnView {
                component_id: col.component_id,
                flags: if col.writable { FLAG_COL_WRITABLE } else { 0 },
                elem_size: col.elem_size as u32,
                guest_offset: cursor as u32,
                name_hash: col.name_hash,
            };
            cursor = cursor.saturating_add(byte_len);
        }

        // Place config directory/slab at 8-byte alignment after columns
        cursor = (cursor + 7) & !7;
        let cfg_offset = cursor;
        let cfg_len = cfg_window_blob.len();
        cursor = cursor.saturating_add(cfg_len);

        // Remaining space up to 64 KiB is reserved for deterministic RawPluginCommand output
        cursor = (cursor + 7) & !7;
        if cursor > SAG_WINDOW_BYTES {
            return Err(PluginError::InvalidGuestMemory(format!(
                "chunk columns + config ({cursor} B) exceed 64 KiB SagGuestWindow"
            )));
        }
        let cmd_offset = cursor;
        let cmd_cap = SAG_WINDOW_BYTES - cmd_offset;

        let header = SagWindowHeader {
            abi_version: SAG_ABI_VERSION,
            row_count: row_count as u32,
            col_count: columns.len() as u32,
            fixed_dt,
            tick,
            world_seed,
            config_offset: cfg_offset as u32,
            config_len: cfg_len as u32,
            cmd_offset: cmd_offset as u32,
            cmd_cap: cmd_cap as u32,
            cmd_count: 0,
            _pad0: [0; 3],
            columns: views,
        };

        self.store
            .set_fuel(self.limits.fuel_per_tick)
            .map_err(|e| PluginError::Trap(format!("failed to replenish fuel: {e}")))?;
        self.store.set_epoch_deadline(EPOCH_DEADLINE_TICKS);

        // Single contiguous memcpy per column into the 64 KiB guest window
        {
            let mem = self.memory.data_mut(&mut self.store);
            let win = &mut mem[win_base..win_base + SAG_WINDOW_BYTES];
            win[..SAG_WINDOW_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&header));
            for (i, col) in columns.iter().enumerate() {
                let off = views[i].guest_offset as usize;
                let byte_len = row_count * col.elem_size;
                win[off..off + byte_len].copy_from_slice(&col.data[..byte_len]);
            }
            if cfg_len > 0 {
                win[cfg_offset..cfg_offset + cfg_len].copy_from_slice(cfg_window_blob);
            }
        }

        let rc = match exec_fn.call(&mut self.store, system_idx) {
            Ok(v) => {
                self.record_fuel_used();
                v
            }
            Err(err) => {
                self.record_fuel_used();
                return Err(classify_runtime_error(err));
            }
        };
        if rc == u32::MAX {
            return Err(PluginError::Trap(
                "sag_system_exec returned ABI validation error (u32::MAX)".into(),
            ));
        }

        // Selective writeback: copy back ONLY columns stamped with FLAG_COL_WRITTEN!
        let post_mem = self.memory.data(&self.store);
        if win_base + SAG_WINDOW_BYTES > post_mem.len() {
            return Err(PluginError::InvalidGuestMemory(
                "guest window out of bounds post-execution".into(),
            ));
        }
        let win = &post_mem[win_base..win_base + SAG_WINDOW_BYTES];
        let out_header: SagWindowHeader =
            *bytemuck::from_bytes(&win[..core::mem::size_of::<SagWindowHeader>()]);

        let mut written_cols = 0u32;
        for (i, col) in columns.iter_mut().enumerate() {
            if col.writable && (out_header.columns[i].flags & FLAG_COL_WRITTEN) != 0 {
                let off = views[i].guest_offset as usize;
                let byte_len = row_count * col.elem_size;
                col.data[..byte_len].copy_from_slice(&win[off..off + byte_len]);
                written_cols += 1;
            }
        }

        let cmd_sz = core::mem::size_of::<RawPluginCommand>();
        let max_cmds = cmd_cap / cmd_sz;
        let cmd_n = (out_header.cmd_count as usize).min(max_cmds);
        let mut commands = Vec::with_capacity(cmd_n);
        for c_idx in 0..cmd_n {
            let off = cmd_offset + c_idx * cmd_sz;
            let cmd: RawPluginCommand = *bytemuck::from_bytes(&win[off..off + cmd_sz]);
            commands.push(cmd);
        }

        Ok((written_cols, commands))
    }

    /// Marshals `rows` into WASM linear memory, executes `sag_plugin_tick`, and writes back modified rows.
    pub fn tick_batch(&mut self, rows: &mut [EntityBatchRow]) -> Result<u32, PluginError> {
        if rows.is_empty() {
            self.last_fuel_used = 0;
            return Ok(0);
        }

        let (fn_alloc, fn_tick) = match &self.exports {
            GuestEntryExports::V1BatchRow { fn_alloc, fn_tick } => {
                (fn_alloc.clone(), fn_tick.clone())
            }
            GuestEntryExports::V2ColumnWindow {
                legacy_v1: Some((fa, ft)),
                ..
            } => (fa.clone(), ft.clone()),
            GuestEntryExports::V2ColumnWindow {
                legacy_v1: None, ..
            } => {
                return Err(PluginError::MissingExport("sag_plugin_tick"));
            }
        };

        let byte_len = rows
            .len()
            .checked_mul(EntityBatchRow::SIZE_BYTES)
            .ok_or_else(|| PluginError::InvalidGuestMemory("batch byte size overflow".into()))?;
        let byte_len_u32 = u32::try_from(byte_len).map_err(|_| {
            PluginError::InvalidGuestMemory(format!("batch size {byte_len} exceeds u32::MAX"))
        })?;
        let count_u32 = u32::try_from(rows.len()).map_err(|_| {
            PluginError::InvalidGuestMemory(format!("row count {} exceeds u32::MAX", rows.len()))
        })?;

        self.store
            .set_fuel(self.limits.fuel_per_tick)
            .map_err(|e| PluginError::Trap(format!("failed to replenish fuel: {e}")))?;
        self.store.set_epoch_deadline(EPOCH_DEADLINE_TICKS);

        let ptr = match fn_alloc.call(&mut self.store, byte_len_u32) {
            Ok(p) => p,
            Err(err) => {
                self.record_fuel_used();
                return Err(classify_runtime_error(err));
            }
        };

        let start = ptr as usize;
        let end = start.checked_add(byte_len).ok_or_else(|| {
            PluginError::InvalidGuestMemory(format!(
                "guest pointer {ptr} + {byte_len} overflows usize"
            ))
        })?;
        let mem_size = self.memory.data_size(&self.store);
        if end > mem_size {
            self.record_fuel_used();
            return Err(PluginError::InvalidGuestMemory(format!(
                "sag_alloc returned range {start}..{end}, but guest linear memory size is {mem_size}"
            )));
        }

        self.scratch_bytes.resize(byte_len, 0);
        for (idx, row) in rows.iter().enumerate() {
            let offset = idx * EntityBatchRow::SIZE_BYTES;
            encode_row(
                row,
                &mut self.scratch_bytes[offset..offset + EntityBatchRow::SIZE_BYTES],
            );
        }

        self.memory
            .write(&mut self.store, start, &self.scratch_bytes)
            .map_err(|e| PluginError::InvalidGuestMemory(e.to_string()))?;

        let dirty_count = match fn_tick.call(&mut self.store, (ptr, count_u32)) {
            Ok(count) => {
                self.record_fuel_used();
                count
            }
            Err(err) => {
                self.record_fuel_used();
                return Err(classify_runtime_error(err));
            }
        };

        let post_mem_size = self.memory.data_size(&self.store);
        if end > post_mem_size {
            return Err(PluginError::InvalidGuestMemory(format!(
                "post-tick range {start}..{end} exceeds guest linear memory size {post_mem_size}"
            )));
        }

        self.memory
            .read(&self.store, start, &mut self.scratch_bytes)
            .map_err(|e| PluginError::InvalidGuestMemory(e.to_string()))?;

        for (idx, row) in rows.iter_mut().enumerate() {
            let offset = idx * EntityBatchRow::SIZE_BYTES;
            *row = decode_row(&self.scratch_bytes[offset..offset + EntityBatchRow::SIZE_BYTES]);
        }

        Ok(dirty_count)
    }

    fn record_fuel_used(&mut self) {
        let remaining = self.store.get_fuel().unwrap_or(0);
        self.last_fuel_used = self.limits.fuel_per_tick.saturating_sub(remaining);
    }
}

fn classify_runtime_error(err: wasmtime::Error) -> PluginError {
    if let Some(trap) = err.downcast_ref::<Trap>() {
        if *trap == Trap::OutOfFuel {
            return PluginError::FuelExhausted;
        }
        return PluginError::Trap(trap.to_string());
    }

    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();
    if lower.contains("all fuel consumed") || lower.contains("out of fuel") {
        return PluginError::FuelExhausted;
    }

    PluginError::Trap(msg)
}

fn classify_instantiation_error(err: wasmtime::Error) -> PluginError {
    if let Some(trap) = err.downcast_ref::<Trap>() {
        if *trap == Trap::OutOfFuel {
            return PluginError::FuelExhausted;
        }
        return PluginError::Trap(trap.to_string());
    }

    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();
    if lower.contains("memory")
        && (lower.contains("limit") || lower.contains("minimum") || lower.contains("exceed"))
    {
        return PluginError::Trap(msg);
    }

    PluginError::Compile(msg)
}

/// Encodes an [`EntityBatchRow`] into its exact 72-byte little-endian `#[repr(C)]` ABI wire form.
pub(crate) fn encode_row(row: &EntityBatchRow, out: &mut [u8]) {
    debug_assert_eq!(out.len(), EntityBatchRow::SIZE_BYTES);
    out[0..8].copy_from_slice(&row.entity_id.to_le_bytes());
    out[8..12].copy_from_slice(&row.pos[0].to_le_bytes());
    out[12..16].copy_from_slice(&row.pos[1].to_le_bytes());
    out[16..20].copy_from_slice(&row.pos[2].to_le_bytes());
    out[20..24].copy_from_slice(&row.vel[0].to_le_bytes());
    out[24..28].copy_from_slice(&row.vel[1].to_le_bytes());
    out[28..32].copy_from_slice(&row.vel[2].to_le_bytes());
    out[32..36].copy_from_slice(&row.dash_remaining_cd.to_le_bytes());
    out[36..40].copy_from_slice(&row.dash_active_timer.to_le_bytes());
    out[40..44].copy_from_slice(&row.move_dir[0].to_le_bytes());
    out[44..48].copy_from_slice(&row.move_dir[1].to_le_bytes());
    out[48..52].copy_from_slice(&row.move_dir[2].to_le_bytes());
    out[52..56].copy_from_slice(&row.action_bits.to_le_bytes());
    out[56..60].copy_from_slice(&row.impulse_speed.to_le_bytes());
    out[60..64].copy_from_slice(&row.cooldown_sec.to_le_bytes());
    out[64..68].copy_from_slice(&row.dt.to_le_bytes());
    out[68..72].copy_from_slice(&row.dirty.to_le_bytes());
}

/// Decodes a 72-byte little-endian `#[repr(C)]` slice back into an [`EntityBatchRow`].
pub(crate) fn decode_row(bytes: &[u8]) -> EntityBatchRow {
    debug_assert_eq!(bytes.len(), EntityBatchRow::SIZE_BYTES);
    let read_u64 =
        |offset: usize| -> u64 { u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()) };
    let read_u32 =
        |offset: usize| -> u32 { u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) };
    let read_f32 =
        |offset: usize| -> f32 { f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) };

    EntityBatchRow {
        entity_id: read_u64(0),
        pos: [read_f32(8), read_f32(12), read_f32(16)],
        vel: [read_f32(20), read_f32(24), read_f32(28)],
        dash_remaining_cd: read_f32(32),
        dash_active_timer: read_f32(36),
        move_dir: [read_f32(40), read_f32(44), read_f32(48)],
        action_bits: read_u32(52),
        impulse_speed: read_f32(56),
        cooldown_sec: read_f32(60),
        dt: read_f32(64),
        dirty: read_u32(68),
    }
}
