//! Sandboxed `wasmtime` WASM host for Tier-2 gameplay plugins.
//!
//! Enforces strict per-tick CPU fuel limits and linear memory ceilings so runaway or
//! panicking AI-authored plugins trap cleanly without ever crashing the engine host.

use sag_sdk::EntityBatchRow;
use serde::{Deserialize, Serialize};
use wasmtime::{
    Config, Engine, Instance, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, Trap,
    TypedFunc,
};

use crate::error::PluginError;

/// Default maximum linear memory allowed per WASM plugin sandbox (32 MiB).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 32 * 1024 * 1024;
/// Default CPU fuel budget per fixed simulation tick per plugin.
pub const DEFAULT_FUEL_PER_TICK: u64 = 5_000_000;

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

struct HostState {
    limits: StoreLimits,
}

/// Live sandboxed WASM plugin instance backed by `wasmtime`.
pub struct WasmPluginInstance {
    name: String,
    limits: WasmSandboxLimits,
    store: Store<HostState>,
    memory: Memory,
    fn_alloc: TypedFunc<u32, u32>,
    fn_tick: TypedFunc<(u32, u32), u32>,
    scratch_bytes: Vec<u8>,
    /// Fuel consumed during the most recent [`Self::tick_batch`] call.
    pub last_fuel_used: u64,
    /// Deterministic BLAKE3 digest of the loaded `.wasm` module bytes.
    pub wasm_hash: [u8; 32],
}

impl std::fmt::Debug for WasmPluginInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmPluginInstance")
            .field("name", &self.name)
            .field("limits", &self.limits)
            .field("last_fuel_used", &self.last_fuel_used)
            .field("wasm_hash", &self.wasm_hash)
            .finish_non_exhaustive()
    }
}

impl WasmPluginInstance {
    /// Compiles and instantiates a `.wasm` (or WAT) module inside a fuel- and memory-capped sandbox.
    pub fn from_bytes(
        name: impl Into<String>,
        wasm_bytes: &[u8],
        limits: WasmSandboxLimits,
    ) -> Result<Self, PluginError> {
        let name = name.into();
        let wasm_hash = *blake3::hash(wasm_bytes).as_bytes();

        let mut config = Config::new();
        config.consume_fuel(true);

        let engine = Engine::new(&config).map_err(|e| PluginError::Compile(e.to_string()))?;
        let module =
            Module::new(&engine, wasm_bytes).map_err(|e| PluginError::Compile(e.to_string()))?;

        let store_limits = StoreLimitsBuilder::new()
            .memory_size(limits.max_memory_bytes)
            .build();
        let mut store = Store::new(
            &engine,
            HostState {
                limits: store_limits,
            },
        );
        store.limiter(|state| &mut state.limits);
        store
            .set_fuel(limits.fuel_per_tick)
            .map_err(|e| PluginError::Compile(format!("failed to set initial fuel: {e}")))?;

        let instance = Instance::new(&mut store, &module, &[])
            .map_err(classify_instantiation_error)?;

        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or(PluginError::MissingExport("memory"))?;

        let fn_alloc = instance
            .get_typed_func::<u32, u32>(&mut store, "sag_alloc")
            .map_err(|_| PluginError::MissingExport("sag_alloc"))?;

        let fn_tick = instance
            .get_typed_func::<(u32, u32), u32>(&mut store, "sag_plugin_tick")
            .map_err(|_| PluginError::MissingExport("sag_plugin_tick"))?;

        let init_remaining = store.get_fuel().unwrap_or(limits.fuel_per_tick);
        let init_used = limits.fuel_per_tick.saturating_sub(init_remaining);

        tracing::debug!(
            plugin = %name,
            max_memory_bytes = limits.max_memory_bytes,
            fuel_per_tick = limits.fuel_per_tick,
            init_fuel_used = init_used,
            "instantiated WASM plugin sandbox"
        );

        Ok(Self {
            name,
            limits,
            store,
            memory,
            fn_alloc,
            fn_tick,
            scratch_bytes: Vec::new(),
            last_fuel_used: init_used,
            wasm_hash,
        })
    }

    /// Returns the plugin's registered name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the configured sandbox limits.
    pub fn limits(&self) -> WasmSandboxLimits {
        self.limits
    }

    /// Returns the BLAKE3 digest of the loaded WASM module.
    pub fn wasm_hash(&self) -> [u8; 32] {
        self.wasm_hash
    }

    /// Returns the fuel consumed during the previous tick.
    pub fn last_fuel_used(&self) -> u64 {
        self.last_fuel_used
    }

    /// Marshals `rows` into WASM linear memory, executes `sag_plugin_tick`, and writes back modified rows.
    ///
    /// Returns the number of dirty rows reported by the guest. If the guest traps or runs out
    /// of fuel, `rows` is left unmodified and a structured [`PluginError`] is returned.
    pub fn tick_batch(&mut self, rows: &mut [EntityBatchRow]) -> Result<u32, PluginError> {
        if rows.is_empty() {
            self.last_fuel_used = 0;
            return Ok(0);
        }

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

        let ptr = match self.fn_alloc.call(&mut self.store, byte_len_u32) {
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
            encode_row(row, &mut self.scratch_bytes[offset..offset + EntityBatchRow::SIZE_BYTES]);
        }

        self.memory
            .write(&mut self.store, start, &self.scratch_bytes)
            .map_err(|e| PluginError::InvalidGuestMemory(e.to_string()))?;

        let dirty_count = match self.fn_tick.call(&mut self.store, (ptr, count_u32)) {
            Ok(count) => {
                self.record_fuel_used();
                count
            }
            Err(err) => {
                self.record_fuel_used();
                return Err(classify_runtime_error(err));
            }
        };

        // Re-check bounds in case the guest grew or mutated memory layout unexpectedly.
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
    if lower.contains("memory") && (lower.contains("limit") || lower.contains("minimum") || lower.contains("exceed")) {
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
    let read_u64 = |offset: usize| -> u64 {
        u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
    };
    let read_u32 = |offset: usize| -> u32 {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    };
    let read_f32 = |offset: usize| -> f32 {
        f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    };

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
