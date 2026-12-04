//! Hybrid Tier-2 plugin manager supporting:
//! 1. `WasmSandbox`: Wasmtime 30 fuel + 50 ms epoch sandboxed `64 KiB` `SagColumnView` & v1 `EntityBatchRow` hot-reload,
//! 2. `NativeDylib`: Shadow-copied `cdylib` (`libloading` + `catch_unwind` isolation), and
//! 3. `StaticNative`: Zero-FFI statically compiled `SagPlugin` & `SagBatchPlugin` shipping execution (`TDD-004`).

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sag_config::{ConfigStore, ConfigValue};
use sag_sdk::{
    ConfigSlabEntry, EntityBatchRow, PluginComponentDecl, PluginConfigDecl, PluginManifestDto,
    RawColBorrow, RawPluginCommand, SagBatchPlugin, SagDylibVtable, SagPlugin, SagSystemCtx,
    ACTION_DASH, SAG_ABI_VERSION,
};
use sag_world::{
    ColumnPatchPlan, ComponentId, ComponentSchema, EntityId, FieldDescriptor, FieldKind,
    LocalTransform, World,
};
use serde::{Deserialize, Serialize};

use crate::error::PluginError;
use crate::wasm_host::{HostColumnBinding, WasmPluginInstance, WasmSandboxLimits};

/// Default number of fixed simulation ticks executed on a forked world during hot-swap validation.
pub const DEFAULT_SMOKE_TEST_TICKS: u32 = 60;
const DEFAULT_SMOKE_DT: f32 = 1.0 / 60.0;
const DEFAULT_IMPULSE_SPEED: f32 = 22.0;
const DEFAULT_COOLDOWN_SEC: f32 = 1.25;

/// Execution backend selected for Tier-2 gameplay plugins (`TDD-004` §3.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PluginRuntimeMode {
    /// Development mode: plugins run inside fuel-, epoch-, and memory-capped `wasmtime` sandboxes.
    #[default]
    WasmSandbox,
    /// Opt-in native dynamic library mode (`libloading` shadow-copied `.dll`/`.so`/`.dylib` + `catch_unwind`).
    NativeDylib,
    /// Shipping mode: plugins are statically compiled Rust types with zero FFI/JIT overhead.
    StaticNative,
}

/// Summary returned when [`PluginManager::hot_swap_wasm`] validates and promotes a WASM plugin.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotSwapReport {
    pub plugin_name: String,
    pub wasm_hash: [u8; 32],
    pub replaced_existing: bool,
    pub smoke_test_ticks: u32,
    pub max_fuel_used: u64,
    pub avg_fuel_used: u64,
    pub entities_tested: usize,
}

/// Telemetry emitted per plugin on every [`PluginManager::tick_all`] execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginTickReport {
    pub plugin_name: String,
    pub mode: PluginRuntimeMode,
    pub rows_processed: usize,
    pub dirty_rows: u32,
    pub fuel_used: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trapped: Option<String>,
}

type StaticExecFn = fn(usize, &mut SagSystemCtx<'_>, &mut [RawColBorrow]);

struct StaticV2PluginEntry {
    manifest: PluginManifestDto,
    exec_fn: StaticExecFn,
}

struct DylibPluginEntry {
    manifest: PluginManifestDto,
    vtable: SagDylibVtable,
    shadow_path: PathBuf,
    library: Option<libloading::Library>,
}

impl Drop for DylibPluginEntry {
    fn drop(&mut self) {
        // Unmap the loaded DLL handle FIRST so Windows releases its file lock, then unlink the shadow copy.
        drop(self.library.take());
        let _ = std::fs::remove_file(&self.shadow_path);
    }
}

/// Hybrid Tier-2 plugin registry managing `WasmSandbox`, `NativeDylib`, and `StaticNative` plugins.
pub struct PluginManager {
    mode: PluginRuntimeMode,
    limits: WasmSandboxLimits,
    smoke_test_ticks: u32,
    aot_cache_dir: Option<PathBuf>,
    wasm_plugins: BTreeMap<String, WasmPluginInstance>,
    dylib_plugins: BTreeMap<String, DylibPluginEntry>,
    static_v2_plugins: BTreeMap<String, StaticV2PluginEntry>,
    native_plugins: BTreeMap<String, Box<dyn SagBatchPlugin>>,
}

impl Default for PluginManager {
    fn default() -> Self {
        Self::new(PluginRuntimeMode::WasmSandbox)
    }
}

impl PluginManager {
    pub fn new(mode: PluginRuntimeMode) -> Self {
        Self::with_limits(mode, WasmSandboxLimits::default())
    }

    pub fn with_limits(mode: PluginRuntimeMode, limits: WasmSandboxLimits) -> Self {
        Self {
            mode,
            limits,
            smoke_test_ticks: DEFAULT_SMOKE_TEST_TICKS,
            aot_cache_dir: None,
            wasm_plugins: BTreeMap::new(),
            dylib_plugins: BTreeMap::new(),
            static_v2_plugins: BTreeMap::new(),
            native_plugins: BTreeMap::new(),
        }
    }

    /// Configures an on-disk `.cwasm` AOT precompilation cache directory (e.g. `.sag_cache/aot`).
    pub fn set_aot_cache_dir(&mut self, dir: impl Into<PathBuf>) {
        self.aot_cache_dir = Some(dir.into());
    }

    pub fn mode(&self) -> PluginRuntimeMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: PluginRuntimeMode) {
        self.mode = mode;
    }

    pub fn limits(&self) -> WasmSandboxLimits {
        self.limits
    }

    pub fn set_limits(&mut self, limits: WasmSandboxLimits) {
        self.limits = limits;
    }

    pub fn smoke_test_ticks(&self) -> u32 {
        self.smoke_test_ticks
    }

    pub fn set_smoke_test_ticks(&mut self, ticks: u32) {
        self.smoke_test_ticks = ticks.max(1);
    }

    /// Registers a stateless v2.0 [`SagPlugin`] for zero-overhead `StaticNative` execution!
    pub fn register_sag_plugin<P: SagPlugin>(&mut self, world: &mut World) {
        let manifest = P::manifest();
        sync_manifest_into_world(world, &manifest);
        self.static_v2_plugins.insert(
            manifest.plugin_name.clone(),
            StaticV2PluginEntry {
                manifest,
                exec_fn: P::exec_system,
            },
        );
    }

    /// Loads a native `cdylib` exporting `sag_dylib_entry_v2` via shadow-copy so Windows `link.exe`
    /// never hits `LNK1104` file locks during hot-reloads!
    pub fn hot_swap_dylib(
        &mut self,
        name: &str,
        dylib_path: &Path,
        world: &mut World,
    ) -> Result<PluginManifestDto, PluginError> {
        static SHADOW_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SHADOW_SEQ.fetch_add(1, Ordering::Relaxed);
        let ext = dylib_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("dll");
        let shadow_dir = std::env::temp_dir().join("sag_dylib_shadows");
        std::fs::create_dir_all(&shadow_dir)?;
        let shadow_path = shadow_dir.join(format!(
            "{name}_{}_{seq}.{ext}",
            std::process::id()
        ));
        std::fs::copy(dylib_path, &shadow_path)?;

        // SAFETY: Loading user/project Tier-2 `cdylib` built against `sag_sdk::SAG_ABI_VERSION`.
        let lib = unsafe {
            libloading::Library::new(&shadow_path)
                .map_err(|e| PluginError::Compile(format!("failed to load dylib: {e}")))?
        };
        let vtable = unsafe {
            let sym: libloading::Symbol<'_, unsafe extern "C" fn() -> SagDylibVtable> = lib
                .get(b"sag_dylib_entry_v2\0")
                .map_err(|_| PluginError::MissingExport("sag_dylib_entry_v2"))?;
            sym()
        };
        if vtable.abi_version != SAG_ABI_VERSION {
            return Err(PluginError::Compile(format!(
                "dylib ABI version mismatch: expected {SAG_ABI_VERSION}, got {}",
                vtable.abi_version
            )));
        }

        let mut json_len = 0usize;
        let json_ptr = (vtable.manifest_json_fn)(&mut json_len as *mut usize);
        if json_ptr.is_null() || json_len == 0 {
            return Err(PluginError::Compile("dylib returned empty manifest".into()));
        }
        let manifest_bytes = unsafe { std::slice::from_raw_parts(json_ptr, json_len) };
        let manifest: PluginManifestDto = serde_json::from_slice(manifest_bytes)
            .map_err(|e| PluginError::Compile(format!("invalid dylib manifest JSON: {e}")))?;

        sync_manifest_into_world(world, &manifest);
        self.dylib_plugins.insert(
            name.to_string(),
            DylibPluginEntry {
                manifest: manifest.clone(),
                vtable,
                shadow_path,
                library: Some(lib),
            },
        );
        Ok(manifest)
    }

    /// Registers a legacy statically linked native [`SagBatchPlugin`].
    pub fn register_native(&mut self, plugin: Box<dyn SagBatchPlugin>) {
        let name = plugin.name().to_string();
        self.native_plugins.insert(name, plugin);
    }

    pub fn register_native_plugin<P: SagBatchPlugin + 'static>(&mut self, plugin: P) {
        self.register_native(Box::new(plugin));
    }

    pub fn remove_native(&mut self, name: &str) -> bool {
        let a = self.native_plugins.remove(name).is_some();
        let b = self.static_v2_plugins.remove(name).is_some();
        a || b
    }

    pub fn remove_wasm(&mut self, name: &str) -> bool {
        self.wasm_plugins.remove(name).is_some()
    }

    pub fn wasm_plugin(&self, name: &str) -> Option<&WasmPluginInstance> {
        self.wasm_plugins.get(name)
    }

    pub fn wasm_plugin_names(&self) -> Vec<String> {
        self.wasm_plugins.keys().cloned().collect()
    }

    pub fn native_plugin_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .native_plugins
            .keys()
            .chain(self.static_v2_plugins.keys())
            .cloned()
            .collect();
        names.sort();
        names.dedup();
        names
    }

    pub fn active_plugin_names(&self) -> Vec<String> {
        match self.mode {
            PluginRuntimeMode::WasmSandbox => self.wasm_plugin_names(),
            PluginRuntimeMode::NativeDylib => self.dylib_plugins.keys().cloned().collect(),
            PluginRuntimeMode::StaticNative => self.native_plugin_names(),
        }
    }

    /// Synchronizes all custom components & live binary `ColumnPatchPlan` migrations for a loaded
    /// v2 WASM plugin into `world`.
    pub fn sync_wasm_schemas_into_world(&self, name: &str, world: &mut World) {
        if let Some(inst) = self.wasm_plugins.get(name) {
            if let Some(manifest) = inst.manifest() {
                sync_manifest_into_world(world, manifest);
            }
        }
    }

    /// Safely validates and atomically hot-swaps a WASM plugin (supporting both v2 `SagColumnView`
    /// and v1 `EntityBatchRow` ABIs, compiling the WASM module **once** via `WasmHostEngine` cache!).
    pub fn hot_swap_wasm(
        &mut self,
        name: &str,
        wasm_bytes: &[u8],
        world: &World,
        configs: &ConfigStore,
    ) -> Result<HotSwapReport, PluginError> {
        let aot_dir = self.aot_cache_dir.as_deref();
        let mut candidate =
            WasmPluginInstance::from_bytes_with_aot(name, wasm_bytes, self.limits, aot_dir)?;
        let wasm_hash = candidate.wasm_hash();

        let mut forked_world = world.fork_snapshot();
        let ticks = self.smoke_test_ticks.max(1);
        let mut max_fuel_used = 0u64;
        let mut total_fuel_used = 0u64;
        let mut entities_tested = 0usize;

        if candidate.is_v2_column_abi() {
            let manifest = candidate.manifest().cloned().unwrap();
            sync_manifest_into_world(&mut forked_world, &manifest);

            // Ensure at least 1 canary entity matches each system so traps/infinite-loops are caught even on empty worlds!
            for sys in &manifest.systems {
                let req_ids = resolve_component_names(&forked_world, &sys.reads, &sys.writes);
                let has_match = forked_world
                    .archetypes()
                    .iter()
                    .any(|a| a.has_all_components(&req_ids) && a.entity_count() > 0);
                if !has_match && !req_ids.is_empty() {
                    forked_world.spawn_batch_with_signature(1, &req_ids);
                }
            }

            for tick_idx in 0..ticks {
                let action_bits = if tick_idx == 0 { ACTION_DASH } else { 0 };
                let move_dir = if tick_idx == 0 {
                    [0.0, 0.0, 1.0]
                } else {
                    [0.0; 3]
                };
                match execute_v2_wasm_systems(
                    &mut candidate,
                    &manifest,
                    &mut forked_world,
                    configs,
                    action_bits,
                    move_dir,
                    DEFAULT_SMOKE_DT,
                ) {
                    Ok((rows, _dirty, fuel)) => {
                        entities_tested = entities_tested.max(rows);
                        max_fuel_used = max_fuel_used.max(fuel);
                        total_fuel_used = total_fuel_used.saturating_add(fuel);
                    }
                    Err(err) => {
                        tracing::warn!(
                            plugin = %name,
                            smoke_tick = tick_idx,
                            error = %err,
                            "v2 WASM hot-swap smoke test failed; preserving previous live plugin"
                        );
                        return Err(err);
                    }
                }
                forked_world.advance_tick();
            }
        } else {
            for tick_idx in 0..ticks {
                let (action_bits, move_dir) = if tick_idx == 0 {
                    (ACTION_DASH, [0.0, 0.0, 1.0])
                } else {
                    (0, [0.0, 0.0, 0.0])
                };

                let mut rows = pack_batch_rows(
                    &forked_world,
                    configs,
                    action_bits,
                    move_dir,
                    DEFAULT_SMOKE_DT,
                );
                let using_canary = rows.is_empty();
                if using_canary {
                    let (impulse_speed, cooldown_sec) = read_dash_config(configs);
                    rows.push(EntityBatchRow {
                        entity_id: 0,
                        move_dir,
                        action_bits,
                        impulse_speed,
                        cooldown_sec,
                        dt: DEFAULT_SMOKE_DT,
                        ..Default::default()
                    });
                }
                entities_tested = entities_tested.max(rows.len());

                match candidate.tick_batch(&mut rows) {
                    Ok(_dirty) => {
                        let used = candidate.last_fuel_used();
                        max_fuel_used = max_fuel_used.max(used);
                        total_fuel_used = total_fuel_used.saturating_add(used);
                    }
                    Err(err) => {
                        tracing::warn!(
                            plugin = %name,
                            smoke_tick = tick_idx,
                            error = %err,
                            "hot-swap smoke test failed; preserving previous live plugin"
                        );
                        return Err(err);
                    }
                }

                if !using_canary {
                    commit_dirty_rows(&mut forked_world, &rows);
                    forked_world.integrate_velocities(DEFAULT_SMOKE_DT);
                }
                forked_world.advance_tick();
            }
        }

        // Reuses precompiled `Module` from `WasmHostEngine` in O(1) — zero duplicate Cranelift compile!
        let live_instance =
            WasmPluginInstance::from_bytes_with_aot(name, wasm_bytes, self.limits, aot_dir)?;
        let replaced_existing = self
            .wasm_plugins
            .insert(name.to_string(), live_instance)
            .is_some();

        let avg_fuel_used = total_fuel_used / u64::from(ticks);
        Ok(HotSwapReport {
            plugin_name: name.to_string(),
            wasm_hash,
            replaced_existing,
            smoke_test_ticks: ticks,
            max_fuel_used,
            avg_fuel_used,
            entities_tested,
        })
    }

    /// Executes all active plugins for the configured [`PluginRuntimeMode`] against `world`.
    pub fn tick_all(
        &mut self,
        world: &mut World,
        configs: &ConfigStore,
        action_bits: u32,
        move_dir: [f32; 3],
        dt: f32,
    ) -> Vec<PluginTickReport> {
        let mut reports = Vec::new();

        match self.mode {
            PluginRuntimeMode::WasmSandbox => {
                for (name, instance) in &mut self.wasm_plugins {
                    if instance.is_v2_column_abi() {
                        let manifest = instance.manifest().cloned().unwrap();
                        sync_manifest_into_world(world, &manifest);
                        let cow_checkpoint = world.fork_snapshot();
                        match execute_v2_wasm_systems(
                            instance,
                            &manifest,
                            world,
                            configs,
                            action_bits,
                            move_dir,
                            dt,
                        ) {
                            Ok((rows_processed, dirty_rows, fuel_used)) => {
                                reports.push(PluginTickReport {
                                    plugin_name: name.clone(),
                                    mode: PluginRuntimeMode::WasmSandbox,
                                    rows_processed,
                                    dirty_rows,
                                    fuel_used,
                                    trapped: None,
                                });
                            }
                            Err(err) => {
                                // Roll back any partial chunk mutations from earlier chunks before the trap!
                                *world = cow_checkpoint;
                                reports.push(PluginTickReport {
                                    plugin_name: name.clone(),
                                    mode: PluginRuntimeMode::WasmSandbox,
                                    rows_processed: 0,
                                    dirty_rows: 0,
                                    fuel_used: instance.last_fuel_used(),
                                    trapped: Some(err.to_string()),
                                });
                            }
                        }
                    } else {
                        let mut rows = pack_batch_rows(world, configs, action_bits, move_dir, dt);
                        let rows_processed = rows.len();

                        match instance.tick_batch(&mut rows) {
                            Ok(dirty_reported) => {
                                let committed = commit_dirty_rows(world, &rows);
                                let dirty_rows = dirty_reported.max(committed);
                                reports.push(PluginTickReport {
                                    plugin_name: name.clone(),
                                    mode: PluginRuntimeMode::WasmSandbox,
                                    rows_processed,
                                    dirty_rows,
                                    fuel_used: instance.last_fuel_used(),
                                    trapped: None,
                                });
                            }
                            Err(err) => {
                                reports.push(PluginTickReport {
                                    plugin_name: name.clone(),
                                    mode: PluginRuntimeMode::WasmSandbox,
                                    rows_processed,
                                    dirty_rows: 0,
                                    fuel_used: instance.last_fuel_used(),
                                    trapped: Some(err.to_string()),
                                });
                            }
                        }
                    }
                }
            }
            PluginRuntimeMode::NativeDylib => {
                for (name, entry) in &mut self.dylib_plugins {
                    sync_manifest_into_world(world, &entry.manifest);
                    let cow_checkpoint = world.fork_snapshot();
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        execute_v2_host_direct(
                            &entry.manifest,
                            world,
                            configs,
                            action_bits,
                            move_dir,
                            dt,
                            |sys_idx, row_count, fixed_dt, tick, seed, cfg_entries, cfg_bytes, borrows| {
                                let mut cmds = vec![RawPluginCommand::default(); 256];
                                let n = unsafe {
                                    (entry.vtable.exec_system_fn)(
                                        sys_idx,
                                        row_count,
                                        fixed_dt,
                                        tick,
                                        seed,
                                        cfg_entries.as_ptr(),
                                        cfg_entries.len(),
                                        cfg_bytes.as_ptr(),
                                        cfg_bytes.len(),
                                        borrows.as_mut_ptr(),
                                        borrows.len(),
                                        cmds.as_mut_ptr(),
                                        cmds.len(),
                                    )
                                };
                                if n == usize::MAX {
                                    panic!("guest cdylib trapped inside dylib_exec_system");
                                }
                                cmds.truncate(n);
                                cmds
                            },
                        )
                    }));
                    match res {
                        Ok((rows_processed, dirty_rows)) => {
                            reports.push(PluginTickReport {
                                plugin_name: name.clone(),
                                mode: PluginRuntimeMode::NativeDylib,
                                rows_processed,
                                dirty_rows,
                                fuel_used: 0,
                                trapped: None,
                            });
                        }
                        Err(_) => {
                            // Restore CoW snapshot so partial in-place mutations prior to guest panic are rolled back!
                            *world = cow_checkpoint;
                            reports.push(PluginTickReport {
                                plugin_name: name.clone(),
                                mode: PluginRuntimeMode::NativeDylib,
                                rows_processed: 0,
                                dirty_rows: 0,
                                fuel_used: 0,
                                trapped: Some("native dylib panicked (caught by catch_unwind)".into()),
                            });
                        }
                    }
                }
            }
            PluginRuntimeMode::StaticNative => {
                for (name, entry) in &self.static_v2_plugins {
                    sync_manifest_into_world(world, &entry.manifest);
                    let exec_fn = entry.exec_fn;
                    let (rows_processed, dirty_rows) = execute_v2_host_direct(
                        &entry.manifest,
                        world,
                        configs,
                        action_bits,
                        move_dir,
                        dt,
                        |sys_idx, row_count, fixed_dt, tick, seed, cfg_entries, cfg_bytes, borrows| {
                            let mut ctx = SagSystemCtx::new(
                                row_count,
                                fixed_dt,
                                tick,
                                seed,
                                cfg_entries,
                                cfg_bytes,
                            );
                            exec_fn(sys_idx, &mut ctx, borrows);
                            ctx.take_commands()
                        },
                    );
                    reports.push(PluginTickReport {
                        plugin_name: name.clone(),
                        mode: PluginRuntimeMode::StaticNative,
                        rows_processed,
                        dirty_rows,
                        fuel_used: 0,
                        trapped: None,
                    });
                }

                for (name, plugin) in &mut self.native_plugins {
                    let mut rows = pack_batch_rows(world, configs, action_bits, move_dir, dt);
                    let rows_processed = rows.len();

                    plugin.tick_batch(&mut rows);
                    let dirty_rows = commit_dirty_rows(world, &rows);

                    reports.push(PluginTickReport {
                        plugin_name: name.clone(),
                        mode: PluginRuntimeMode::StaticNative,
                        rows_processed,
                        dirty_rows,
                        fuel_used: 0,
                        trapped: None,
                    });
                }
            }
        }

        reports
    }
}

// =============================================================================
// v2.0 `SagColumnView` Schema Sync, Live Binary Migration & Chunk Execution
// =============================================================================

fn map_sdk_field_ty(ty: &str) -> FieldKind {
    match ty.trim() {
        "bool" => FieldKind::Bool,
        "i32" => FieldKind::I32,
        "u32" => FieldKind::U32,
        "u64" => FieldKind::U64,
        "f32" | "f64" => FieldKind::F32,
        "Vec2" | "Vec3" | "Vec4" | "[f32; 3]" => FieldKind::Vec3,
        "Quat" | "[f32; 4]" => FieldKind::Quat,
        other => FieldKind::Custom(other.into()),
    }
}

fn component_decl_to_schema(decl: &PluginComponentDecl) -> ComponentSchema {
    let fields = decl
        .fields
        .iter()
        .map(|f| {
            let mut fd = FieldDescriptor::new(
                f.name.clone(),
                map_sdk_field_ty(&f.ty),
                serde_json::Value::Null,
            )
            .with_binary_layout(f.byte_offset, f.byte_size, Vec::new());
            if let Some(ref old_name) = f.renamed_from {
                fd = fd.with_renamed_from(old_name.clone());
            }
            fd
        })
        .collect();
    ComponentSchema::new(decl.name.clone(), decl.version, fields)
}

/// Registers any custom plugin `Pod` components in `World` and runs `ColumnPatchPlan` binary
/// live migration automatically whenever a plugin component's schema changes on hot-swap!
pub fn sync_manifest_into_world(world: &mut World, manifest: &PluginManifestDto) {
    for decl in &manifest.components {
        let new_schema = component_decl_to_schema(decl);
        let new_size = decl.byte_size as usize;
        let new_align = (decl.byte_align as usize).max(1);
        let f32_offs = sag_world::extract_f32_byte_offsets(
            decl.fields
                .iter()
                .map(|f| (f.ty.as_str(), f.byte_offset, f.byte_size)),
        );

        let cid = if let Some(cid) = world.component_registry().id_by_name(&decl.name) {
            if cid.0 >= sag_world::FIRST_DYNAMIC_COMPONENT_ID {
                let old_size = world
                    .component_registry()
                    .get(cid)
                    .map(|i| i.elem_size)
                    .unwrap_or(new_size);
                if let Some(old_schema) = world.schemas().get(&decl.name).cloned() {
                    if old_schema.schema_hash() != new_schema.schema_hash() || old_size != new_size
                    {
                        let plan =
                            ColumnPatchPlan::compile(&old_schema, &new_schema, old_size, new_size);
                        let zeros = vec![0u8; new_size];
                        world.migrate_component_column(cid, new_align, &zeros, &plan);
                    }
                }
            }
            cid
        } else {
            let zeros = vec![0u8; new_size];
            world.register_raw_pod_component(&decl.name, new_size, new_align, Some(&zeros))
        };

        world.set_component_f32_byte_offsets(cid, &f32_offs);
        world.schemas_mut().register(new_schema);
    }
}

fn canonical_component_name(raw: &str) -> &str {
    match raw {
        "InputState" => "PawnInputState",
        "Transform" => "LocalTransform",
        other => other,
    }
}

fn resolve_component_id(world: &World, name: &str) -> Option<ComponentId> {
    world
        .component_registry()
        .id_by_name(canonical_component_name(name))
        .or_else(|| world.component_registry().id_by_name(name))
}

fn resolve_component_names(
    world: &World,
    reads: &[String],
    writes: &[String],
) -> Vec<ComponentId> {
    let mut ids = Vec::new();
    for r in reads {
        // Skip config names listed in legacy `reads = [DashConfig, ...]`
        if let Some(cid) = resolve_component_id(world, r) {
            ids.push(cid);
        }
    }
    for w in writes {
        if let Some(cid) = resolve_component_id(world, w) {
            ids.push(cid);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Packs live `ConfigStore` values for `manifest.configs` into the binary directory + payload slab
/// expected by `SagSystemCtx::config::<C>()`.
fn build_config_slab_from_store(
    configs: &ConfigStore,
    decls: &[PluginConfigDecl],
) -> (Vec<ConfigSlabEntry>, Vec<u8>, Vec<u8>) {
    if decls.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let mut entries = Vec::with_capacity(decls.len());
    let mut payload = Vec::new();

    for decl in decls {
        let file_part = decl
            .path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(&decl.path);
        let stripped = file_part.strip_suffix(".ron").unwrap_or(file_part);
        let stem = if stripped.is_empty() {
            decl.name.as_str()
        } else {
            stripped
        };

        let baked_span = configs
            .baked()
            .handle_of(stem)
            .or_else(|| configs.baked().handle_of(&decl.name))
            .and_then(|h| configs.baked().slab_span(h))
            .filter(|&(_, len)| len == decl.byte_size);

        let doc_opt = configs.get_doc(stem).or_else(|| configs.get_doc(&decl.name));
        if baked_span.is_none() && doc_opt.is_none() {
            continue;
        }

        let aligned_off = (payload.len() + 15) & !15;
        payload.resize(aligned_off + (decl.byte_size as usize), 0);
        let struct_buf = &mut payload[aligned_off..aligned_off + (decl.byte_size as usize)];

        // 1. Seed from `ConfigStore::baked()` binary slab if registered!
        if let Some((b_off, b_len)) = baked_span {
            let raw_slab = configs.baked().as_wasm_slab();
            if let Some(src) = raw_slab.get(b_off as usize..(b_off + b_len) as usize) {
                struct_buf.copy_from_slice(src);
            }
        }

        // 2. Overlay live `ConfigDocument` fields (including `renamed_from` and canonical `dash.ron` aliases!)
        if let Some(doc) = doc_opt {
            for f in &decl.fields {
                let off = f.byte_offset as usize;
                let sz = f.byte_size as usize;
                if off + sz > struct_buf.len() {
                    continue;
                }
                let direct_def = doc.fields.get(&f.name).or_else(|| {
                    f.renamed_from
                        .as_deref()
                        .and_then(|old| doc.fields.get(old))
                });
                if let Some(def) = direct_def {
                    match (&def.value, f.ty.trim(), sz) {
                        (ConfigValue::Float(v), "f32", 4) => {
                            struct_buf[off..off + 4].copy_from_slice(&(*v as f32).to_le_bytes());
                        }
                        (ConfigValue::Int(v), "f32", 4) => {
                            struct_buf[off..off + 4].copy_from_slice(&(*v as f32).to_le_bytes());
                        }
                        (ConfigValue::Float(v), "f64", 8) => {
                            struct_buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
                        }
                        (ConfigValue::Int(v), "i32", 4) => {
                            struct_buf[off..off + 4].copy_from_slice(&(*v as i32).to_le_bytes());
                        }
                        (ConfigValue::Int(v), "u32", 4) => {
                            struct_buf[off..off + 4].copy_from_slice(&(*v as u32).to_le_bytes());
                        }
                        (ConfigValue::Bool(b), "bool", 1) => {
                            struct_buf[off] = u8::from(*b);
                        }
                        _ => {}
                    }
                } else if f.ty.trim() == "f32" && sz == 4 {
                    // Canonical `configs/dash.ron` (`dash_distance`, `dash_duration`, `dash_cooldown`) compatibility
                    let derived_f32 = match f.name.as_str() {
                        "impulse_speed" => resolve_impulse_from_doc(configs, &doc.name),
                        "cooldown_sec" => resolve_cooldown_from_doc(configs, &doc.name),
                        "active_duration_sec" => configs.get_f32(&doc.name, "dash_duration"),
                        _ => None,
                    };
                    if let Some(val) = derived_f32 {
                        struct_buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }

        entries.push(ConfigSlabEntry {
            name_hash: sag_sdk::fnv1a_u32(stem),
            offset: aligned_off as u32,
            byte_len: decl.byte_size,
        });
    }

    if entries.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let mut window_blob = Vec::with_capacity(
        4 + entries.len() * std::mem::size_of::<ConfigSlabEntry>() + payload.len(),
    );
    window_blob.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    window_blob.extend_from_slice(bytemuck::cast_slice(&entries));
    window_blob.extend_from_slice(&payload);

    (entries, payload, window_blob)
}

fn inject_pawn_input_if_requested(
    world: &mut World,
    sys_reads: &[String],
    action_bits: u32,
    move_dir: [f32; 3],
) {
    let needs_input = sys_reads
        .iter()
        .any(|r| r == "PawnInputState" || r == "InputState");
    if !needs_input {
        return;
    }
    let Some(inp_cid) = world.component_registry().id_by_name("PawnInputState") else {
        return;
    };

    // Auto-attach `PawnInputState` to any `PlayerControlled` pawn loaded from level manifests
    // (such as `arena_01.ron`) that does not yet carry a `PawnInputState` column!
    let mut missing_pawn_input = Vec::new();
    for arch in world.archetypes() {
        if arch.has_component(sag_world::COMP_ID_PLAYER_CONTROLLED) && !arch.has_component(inp_cid)
        {
            for chunk in arch.chunks() {
                missing_pawn_input.extend_from_slice(&chunk.entities);
            }
        }
    }
    for eid in missing_pawn_input {
        let _ = world.set_pawn_input(eid, sag_sdk::PawnInputState::default());
    }

    let tick = world.tick();
    for arch in world.archetypes_mut() {
        if !arch.has_component(inp_cid) {
            continue;
        }
        let Some(&col) = arch.column_layout_by_id(inp_cid) else {
            continue;
        };
        for chunk in arch.chunks_mut() {
            if chunk.is_empty() {
                continue;
            }
            let slice = chunk.column_slice_mut::<sag_sdk::PawnInputState>(&col, tick);
            for inp in slice {
                inp.prev_action_bits = inp.action_bits;
                inp.action_bits = action_bits;
                inp.move_axis = move_dir;
            }
        }
    }
}

fn apply_plugin_commands(world: &mut World, commands: &[RawPluginCommand]) {
    for cmd in commands {
        match cmd.kind {
            RawPluginCommand::KIND_DESPAWN => {
                world.despawn(EntityId(cmd.entity_raw));
            }
            RawPluginCommand::KIND_SPAWN_AT => {
                let e = world.spawn();
                let _ = world.set_local_transform(
                    e,
                    LocalTransform::from_position(sag_sdk::glam::Vec3::from_array(cmd.vec_xyz)),
                );
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_v2_wasm_systems(
    instance: &mut WasmPluginInstance,
    manifest: &PluginManifestDto,
    world: &mut World,
    configs: &ConfigStore,
    action_bits: u32,
    move_dir: [f32; 3],
    dt: f32,
) -> Result<(usize, u32, u64), PluginError> {
    let (_entries, _payload, cfg_window_blob) =
        build_config_slab_from_store(configs, &manifest.configs);
    let tick = world.tick();
    let mut total_rows = 0usize;
    let mut total_dirty_rows = 0u32;
    let mut total_fuel = 0u64;
    let mut deferred_cmds = Vec::new();

    for (sys_idx, sys) in manifest.systems.iter().enumerate() {
        inject_pawn_input_if_requested(world, &sys.reads, action_bits, move_dir);

        // Build ordered column bindings: reads (excluding @cfg types) followed by writes!
        let mut sys_cols: Vec<(ComponentId, bool, u32)> = Vec::new();
        for r in &sys.reads {
            if let Some(cid) = resolve_component_id(world, r) {
                let nh = world
                    .component_registry()
                    .get(cid)
                    .map(|i| i.name_hash_u32)
                    .unwrap_or(0);
                sys_cols.push((cid, false, nh));
            }
        }
        for w in &sys.writes {
            if let Some(cid) = resolve_component_id(world, w) {
                let nh = world
                    .component_registry()
                    .get(cid)
                    .map(|i| i.name_hash_u32)
                    .unwrap_or(0);
                sys_cols.push((cid, true, nh));
            }
        }
        let excluded: Vec<ComponentId> = sys
            .without
            .iter()
            .filter_map(|n| resolve_component_id(world, n))
            .collect();
        let required: Vec<ComponentId> = sys_cols.iter().map(|&(c, _, _)| c).collect();

        for arch in world.archetypes_mut() {
            if !arch.has_all_components(&required) || arch.has_any_component(&excluded) {
                continue;
            }
            let col_layouts: Vec<_> = sys_cols
                .iter()
                .map(|&(cid, writable, nh)| {
                    (*arch.column_layout_by_id(cid).unwrap(), writable, nh)
                })
                .collect();

            let col_overhead = sag_sdk::SAG_WINDOW_HEADER_BYTES
                + col_layouts.len() * 64
                + cfg_window_blob.len()
                + 16
                + 512;
            let avail_col_bytes = sag_sdk::SAG_WINDOW_BYTES
                .saturating_sub(col_overhead)
                .max(64);
            let row_stride: usize = col_layouts.iter().map(|(l, _, _)| l.elem_size).sum();

            for chunk in arch.chunks_mut() {
                let row_count = chunk.len as usize;
                if row_count == 0 {
                    continue;
                }
                let max_rows_per_window = avail_col_bytes
                    .checked_div(row_stride)
                    .map_or(row_count, |r| r.max(1));

                let mut row_start = 0usize;
                while row_start < row_count {
                    let sub_rows = (row_count - row_start).min(max_rows_per_window);
                    let mut buffers: Vec<Vec<u8>> = col_layouts
                        .iter()
                        .map(|(layout, _, _)| {
                            let b0 = row_start * layout.elem_size;
                            let b1 = (row_start + sub_rows) * layout.elem_size;
                            chunk.column_raw_bytes(layout)[b0..b1].to_vec()
                        })
                        .collect();

                    let mut bindings: Vec<HostColumnBinding<'_>> = col_layouts
                        .iter()
                        .zip(buffers.iter_mut())
                        .map(|(&(layout, writable, name_hash), buf)| HostColumnBinding {
                            component_id: layout.component_id.0,
                            writable,
                            elem_size: layout.elem_size,
                            name_hash,
                            data: buf.as_mut_slice(),
                        })
                        .collect();

                    let (written_cols, cmds) = instance.exec_column_window(
                        sys_idx as u32,
                        sub_rows,
                        dt,
                        tick,
                        0x5A61_77A2_u64,
                        &cfg_window_blob,
                        &mut bindings,
                    )?;
                    total_fuel = total_fuel.saturating_add(instance.last_fuel_used());
                    total_rows += sub_rows;
                    if written_cols > 0 {
                        total_dirty_rows += sub_rows as u32;
                    }

                    // Selective writeback: ONLY columns mutated by the guest touch `column_raw_bytes_mut`!
                    for ((layout, writable, _), buf) in col_layouts.iter().zip(buffers.iter()) {
                        let b0 = row_start * layout.elem_size;
                        let b1 = (row_start + sub_rows) * layout.elem_size;
                        if *writable && &chunk.column_raw_bytes(layout)[b0..b1] != buf.as_slice() {
                            chunk.column_raw_bytes_mut(layout, tick)[b0..b1]
                                .copy_from_slice(buf);
                        }
                    }

                    deferred_cmds.extend(cmds);
                    row_start += sub_rows;
                }
            }
        }
    }

    if !deferred_cmds.is_empty() {
        apply_plugin_commands(world, &deferred_cmds);
    }

    Ok((total_rows, total_dirty_rows, total_fuel))
}

fn execute_v2_host_direct<F>(
    manifest: &PluginManifestDto,
    world: &mut World,
    configs: &ConfigStore,
    action_bits: u32,
    move_dir: [f32; 3],
    dt: f32,
    mut run_fn: F,
) -> (usize, u32)
where
    F: FnMut(
        usize,
        usize,
        f32,
        u64,
        u64,
        &[ConfigSlabEntry],
        &[u8],
        &mut [RawColBorrow],
    ) -> Vec<RawPluginCommand>,
{
    let (cfg_entries, cfg_payload, _) = build_config_slab_from_store(configs, &manifest.configs);
    let tick = world.tick();
    let mut total_rows = 0usize;
    let mut total_dirty_rows = 0u32;
    let mut deferred_cmds = Vec::new();

    for (sys_idx, sys) in manifest.systems.iter().enumerate() {
        inject_pawn_input_if_requested(world, &sys.reads, action_bits, move_dir);

        let mut sys_cols: Vec<(ComponentId, bool)> = Vec::new();
        for r in &sys.reads {
            if let Some(cid) = resolve_component_id(world, r) {
                sys_cols.push((cid, false));
            }
        }
        for w in &sys.writes {
            if let Some(cid) = resolve_component_id(world, w) {
                sys_cols.push((cid, true));
            }
        }
        let excluded: Vec<ComponentId> = sys
            .without
            .iter()
            .filter_map(|n| resolve_component_id(world, n))
            .collect();
        let required: Vec<ComponentId> = sys_cols.iter().map(|&(c, _)| c).collect();

        for arch in world.archetypes_mut() {
            if !arch.has_all_components(&required) || arch.has_any_component(&excluded) {
                continue;
            }
            let col_layouts: Vec<_> = sys_cols
                .iter()
                .map(|&(cid, writable)| (*arch.column_layout_by_id(cid).unwrap(), writable))
                .collect();

            let any_writable = col_layouts.iter().any(|&(_, w)| w);
            for chunk in arch.chunks_mut() {
                let row_count = chunk.len as usize;
                if row_count == 0 {
                    continue;
                }

                // Zero-copy 64-byte-aligned direct pointers into `ArchetypeChunk::page` (`0` heap copies!):
                // every column inside `SlabPageStorage` starts at `col.byte_offset % 64 == 0`, so 16B/32B/64B
                // SIMD types (`Quat`, `Mat4`, AVX-512 vectors) are always aligned.
                let page_base_ptr: *mut u8 = if any_writable {
                    chunk.page.make_mut_bytes().as_mut_ptr()
                } else {
                    chunk.page.as_bytes().as_ptr() as *mut u8
                };

                let mut borrows: Vec<RawColBorrow> = col_layouts
                    .iter()
                    .map(|&(layout, writable)| RawColBorrow {
                        ptr: unsafe { page_base_ptr.add(layout.byte_offset) },
                        elem_size: layout.elem_size,
                        byte_cap: row_count * layout.elem_size,
                        writable,
                        written: false,
                    })
                    .collect();

                let cmds = run_fn(
                    sys_idx,
                    row_count,
                    dt,
                    tick,
                    0x5A61_77A2_u64,
                    &cfg_entries,
                    &cfg_payload,
                    &mut borrows,
                );

                total_rows += row_count;
                let mut any_written = false;
                for ((layout, _), borrow) in col_layouts.iter().zip(borrows.iter()) {
                    if borrow.written {
                        any_written = true;
                        chunk.mark_column_written(layout, tick);
                    }
                }
                if any_written {
                    total_dirty_rows += row_count as u32;
                }
                deferred_cmds.extend(cmds);
            }
        }
    }

    if !deferred_cmds.is_empty() {
        apply_plugin_commands(world, &deferred_cmds);
    }

    (total_rows, total_dirty_rows)
}

// =============================================================================
// Legacy v1 `EntityBatchRow` Helpers (Preserved for v1 Plugins & Tests)
// =============================================================================

fn resolve_impulse_from_doc(configs: &ConfigStore, doc_name: &str) -> Option<f32> {
    if let Some(speed) = configs.get_f32(doc_name, "impulse_speed") {
        return Some(speed);
    }
    let dist = configs.get_f32(doc_name, "dash_distance")?;
    let dur = configs.get_f32(doc_name, "dash_duration")?;
    if dur > 1e-4 {
        Some(dist / dur)
    } else {
        None
    }
}

fn resolve_cooldown_from_doc(configs: &ConfigStore, doc_name: &str) -> Option<f32> {
    configs
        .get_f32(doc_name, "dash_cooldown")
        .or_else(|| configs.get_f32(doc_name, "cooldown_sec"))
}

fn read_dash_config_for(configs: &ConfigStore, preferred_config: Option<&str>) -> (f32, f32) {
    let mut candidates: Vec<&str> = Vec::with_capacity(3);
    if let Some(pref) = preferred_config {
        candidates.push(pref);
    }
    if !candidates.contains(&"dash") {
        candidates.push("dash");
    }
    if !candidates.contains(&"DashConfig") {
        candidates.push("DashConfig");
    }

    let impulse_speed = candidates
        .iter()
        .find_map(|name| resolve_impulse_from_doc(configs, name))
        .unwrap_or(DEFAULT_IMPULSE_SPEED);
    let cooldown_sec = candidates
        .iter()
        .find_map(|name| resolve_cooldown_from_doc(configs, name))
        .unwrap_or(DEFAULT_COOLDOWN_SEC);
    (impulse_speed, cooldown_sec)
}

fn read_dash_config(configs: &ConfigStore) -> (f32, f32) {
    read_dash_config_for(configs, None)
}

pub(crate) fn pack_batch_rows(
    world: &World,
    configs: &ConfigStore,
    action_bits: u32,
    move_dir: [f32; 3],
    dt: f32,
) -> Vec<EntityBatchRow> {
    let default_dash = read_dash_config(configs);
    let mut rows = Vec::new();

    for entity in world.entities() {
        let Some(dash) = world.get_dash_state(entity) else {
            continue;
        };

        let preferred_cfg = world.get_semantic_meta(entity).and_then(|meta| {
            meta.config_refs
                .iter()
                .find(|r| r.to_ascii_lowercase().contains("dash"))
                .map(String::as_str)
        });
        let (impulse_speed, cooldown_sec) = match preferred_cfg {
            Some(cfg_name) => read_dash_config_for(configs, Some(cfg_name)),
            None => default_dash,
        };

        let pos = world
            .get_local_transform(entity)
            .map(|tf| tf.position.to_array())
            .unwrap_or([0.0; 3]);
        let vel = world
            .get_velocity(entity)
            .map(|v| v.linear.to_array())
            .unwrap_or([0.0; 3]);

        rows.push(EntityBatchRow {
            entity_id: entity.raw(),
            pos,
            vel,
            dash_remaining_cd: dash.remaining_cd,
            dash_active_timer: dash.active_timer,
            move_dir,
            action_bits,
            impulse_speed,
            cooldown_sec,
            dt,
            dirty: 0,
        });
    }

    rows
}

pub(crate) fn commit_dirty_rows(world: &mut World, rows: &[EntityBatchRow]) -> u32 {
    let mut committed = 0u32;

    for row in rows {
        if !row.is_dirty() {
            continue;
        }
        let entity = EntityId(row.entity_id);
        if !world.is_alive(entity) {
            continue;
        }

        if let Some(dash) = world.get_dash_state_mut(entity) {
            dash.remaining_cd = row.dash_remaining_cd;
            dash.active_timer = row.dash_active_timer;
        }
        if let Some(vel) = world.get_velocity_mut(entity) {
            vel.linear = sag_sdk::glam::Vec3::from_array(row.vel);
        }
        if let Some(tf) = world.get_local_transform_mut(entity) {
            tf.position = sag_sdk::glam::Vec3::from_array(row.pos);
        }
        committed += 1;
    }

    committed
}

#[cfg(test)]
mod tests {
    use super::*;
    use sag_config::{ConfigDocument, ConfigFieldDef, ConfigValue};
    use sag_world::{DashState, SemanticMeta};
    use std::path::PathBuf;

    fn float_field(v: f64) -> ConfigFieldDef {
        ConfigFieldDef {
            value: ConfigValue::Float(v),
            default_value: ConfigValue::Float(v),
            min: None,
            max: None,
            unit: None,
            description: String::new(),
            human_tuned: false,
        }
    }

    #[test]
    fn read_dash_config_picks_up_dash_cooldown_and_distance_over_duration() {
        let mut store = ConfigStore::new(PathBuf::new());
        let mut fields = BTreeMap::new();
        fields.insert("dash_cooldown".to_string(), float_field(1.1));
        fields.insert("dash_distance".to_string(), float_field(5.5));
        fields.insert("dash_duration".to_string(), float_field(0.2));
        store.register_default(ConfigDocument {
            name: "dash".to_string(),
            schema_version: 1,
            fields,
        });

        let (speed, cd) = read_dash_config(&store);
        assert!(
            (speed - 27.5).abs() < 1e-4,
            "expected 5.5/0.2 = 27.5, got {speed}"
        );
        assert!((cd - 1.1).abs() < 1e-4, "expected 1.1, got {cd}");
    }

    #[test]
    fn read_dash_config_supports_legacy_keys_and_prefers_dash_cooldown() {
        let mut store = ConfigStore::new(PathBuf::new());
        let mut fields = BTreeMap::new();
        fields.insert("impulse_speed".to_string(), float_field(30.0));
        fields.insert("cooldown_sec".to_string(), float_field(2.0));
        store.register_default(ConfigDocument {
            name: "dash".to_string(),
            schema_version: 1,
            fields,
        });

        let (speed, cd) = read_dash_config(&store);
        assert!((speed - 30.0).abs() < 1e-4);
        assert!((cd - 2.0).abs() < 1e-4);

        let mut store2 = ConfigStore::new(PathBuf::new());
        let mut fields2 = BTreeMap::new();
        fields2.insert("dash_cooldown".to_string(), float_field(0.75));
        fields2.insert("cooldown_sec".to_string(), float_field(2.0));
        fields2.insert("dash_distance".to_string(), float_field(6.0));
        fields2.insert("dash_duration".to_string(), float_field(0.25));
        store2.register_default(ConfigDocument {
            name: "dash".to_string(),
            schema_version: 1,
            fields: fields2,
        });

        let (speed2, cd2) = read_dash_config(&store2);
        assert!((speed2 - 24.0).abs() < 1e-4);
        assert!((cd2 - 0.75).abs() < 1e-4);
    }

    #[test]
    fn pack_batch_rows_uses_entity_semantic_meta_dash_config_ref() {
        let mut store = ConfigStore::new(PathBuf::new());
        let mut default_fields = BTreeMap::new();
        default_fields.insert("dash_cooldown".to_string(), float_field(1.5));
        default_fields.insert("dash_distance".to_string(), float_field(5.0));
        default_fields.insert("dash_duration".to_string(), float_field(0.25));
        store.register_default(ConfigDocument {
            name: "dash".to_string(),
            schema_version: 1,
            fields: default_fields,
        });

        let mut custom_fields = BTreeMap::new();
        custom_fields.insert("dash_cooldown".to_string(), float_field(0.5));
        custom_fields.insert("dash_distance".to_string(), float_field(8.0));
        custom_fields.insert("dash_duration".to_string(), float_field(0.2));
        store.register_default(ConfigDocument {
            name: "super_dash".to_string(),
            schema_version: 1,
            fields: custom_fields,
        });

        let mut world = World::new();
        let e = world.spawn();
        world.set_dash_state(e, DashState::default()).unwrap();
        world
            .set_semantic_meta(
                e,
                SemanticMeta {
                    name: "Player".into(),
                    role: "player".into(),
                    slot_id: "slot://char/player".into(),
                    volume_id: None,
                    blueprint_id: None,
                    config_refs: vec!["movement".into(), "super_dash".into()],
                },
            )
            .unwrap();

        let rows = pack_batch_rows(&world, &store, 0, [0.0, 0.0, 0.0], 1.0 / 60.0);
        assert_eq!(rows.len(), 1);
        assert!((rows[0].impulse_speed - 40.0).abs() < 1e-4);
        assert!((rows[0].cooldown_sec - 0.5).abs() < 1e-4);
    }
}
