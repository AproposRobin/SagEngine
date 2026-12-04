//! Hybrid plugin manager supporting sandboxed WASM hot-reload (dev) and static native
//! `SagBatchPlugin` execution (shipping).

use std::collections::BTreeMap;

use sag_config::ConfigStore;
use sag_sdk::{EntityBatchRow, SagBatchPlugin, ACTION_DASH};
use sag_world::{EntityId, World};
use serde::{Deserialize, Serialize};

use crate::error::PluginError;
use crate::wasm_host::{WasmPluginInstance, WasmSandboxLimits};

/// Default number of fixed simulation ticks executed on a forked world during hot-swap validation.
pub const DEFAULT_SMOKE_TEST_TICKS: u32 = 60;
const DEFAULT_SMOKE_DT: f32 = 1.0 / 60.0;
const DEFAULT_IMPULSE_SPEED: f32 = 22.0;
const DEFAULT_COOLDOWN_SEC: f32 = 1.25;

/// Execution backend selected for Tier-2 gameplay plugins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PluginRuntimeMode {
    /// Development mode: plugins run inside fuel- and memory-capped `wasmtime` sandboxes.
    #[default]
    WasmSandbox,
    /// Shipping mode: plugins are statically compiled Rust types with zero FFI/JIT overhead.
    StaticNative,
}

/// Summary returned when [`PluginManager::hot_swap_wasm`] validates and promotes a WASM plugin.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotSwapReport {
    /// Plugin identifier swapped into the live registry.
    pub plugin_name: String,
    /// Deterministic BLAKE3 digest of the promoted `.wasm` module.
    pub wasm_hash: [u8; 32],
    /// `true` if a previously active WASM plugin with the same name was replaced.
    pub replaced_existing: bool,
    /// Number of smoke-test ticks passed on the forked CoW world snapshot.
    pub smoke_test_ticks: u32,
    /// Peak fuel used on any single smoke-test tick.
    pub max_fuel_used: u64,
    /// Mean fuel used across all smoke-test ticks.
    pub avg_fuel_used: u64,
    /// Number of entity batch rows tested per smoke-test tick.
    pub entities_tested: usize,
}

/// Telemetry emitted per plugin on every [`PluginManager::tick_all`] execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginTickReport {
    /// Plugin identifier.
    pub plugin_name: String,
    /// Runtime backend used for this tick.
    pub mode: PluginRuntimeMode,
    /// Number of [`EntityBatchRow`]s dispatched to this plugin.
    pub rows_processed: usize,
    /// Number of dirty rows committed back to the ECS world.
    pub dirty_rows: u32,
    /// WASM fuel consumed on this tick (`0` for [`PluginRuntimeMode::StaticNative`]).
    pub fuel_used: u64,
    /// Non-`None` if the plugin trapped or ran out of fuel (host survived and skipped commit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trapped: Option<String>,
}

/// Hybrid Tier-2 plugin registry managing both sandboxed WASM instances and static native plugins.
///
/// Uses [`BTreeMap`] exclusively so plugin execution order is 100% deterministic.
pub struct PluginManager {
    mode: PluginRuntimeMode,
    limits: WasmSandboxLimits,
    smoke_test_ticks: u32,
    wasm_plugins: BTreeMap<String, WasmPluginInstance>,
    native_plugins: BTreeMap<String, Box<dyn SagBatchPlugin>>,
}

impl Default for PluginManager {
    fn default() -> Self {
        Self::new(PluginRuntimeMode::WasmSandbox)
    }
}

impl PluginManager {
    /// Creates a new [`PluginManager`] using the requested [`PluginRuntimeMode`] and default sandbox limits.
    pub fn new(mode: PluginRuntimeMode) -> Self {
        Self::with_limits(mode, WasmSandboxLimits::default())
    }

    /// Creates a new [`PluginManager`] with explicit [`WasmSandboxLimits`].
    pub fn with_limits(mode: PluginRuntimeMode, limits: WasmSandboxLimits) -> Self {
        Self {
            mode,
            limits,
            smoke_test_ticks: DEFAULT_SMOKE_TEST_TICKS,
            wasm_plugins: BTreeMap::new(),
            native_plugins: BTreeMap::new(),
        }
    }

    /// Returns the active runtime execution mode.
    pub fn mode(&self) -> PluginRuntimeMode {
        self.mode
    }

    /// Switches between [`PluginRuntimeMode::WasmSandbox`] and [`PluginRuntimeMode::StaticNative`].
    pub fn set_mode(&mut self, mode: PluginRuntimeMode) {
        self.mode = mode;
    }

    /// Returns the sandbox limits applied to newly instantiated WASM plugins.
    pub fn limits(&self) -> WasmSandboxLimits {
        self.limits
    }

    /// Updates the sandbox limits for future WASM plugin instantiations.
    pub fn set_limits(&mut self, limits: WasmSandboxLimits) {
        self.limits = limits;
    }

    /// Returns the number of smoke-test ticks performed during [`Self::hot_swap_wasm`].
    pub fn smoke_test_ticks(&self) -> u32 {
        self.smoke_test_ticks
    }

    /// Overrides the number of smoke-test ticks (clamped to at least 1).
    pub fn set_smoke_test_ticks(&mut self, ticks: u32) {
        self.smoke_test_ticks = ticks.max(1);
    }

    /// Registers a statically linked native [`SagBatchPlugin`] (for shipping builds or native profiling).
    pub fn register_native(&mut self, plugin: Box<dyn SagBatchPlugin>) {
        let name = plugin.name().to_string();
        tracing::debug!(plugin = %name, "registered static native plugin");
        self.native_plugins.insert(name, plugin);
    }

    /// Convenience helper to box and register a concrete native [`SagBatchPlugin`].
    pub fn register_native_plugin<P: SagBatchPlugin + 'static>(&mut self, plugin: P) {
        self.register_native(Box::new(plugin));
    }

    /// Unregisters a native plugin by name, returning `true` if one was present.
    pub fn remove_native(&mut self, name: &str) -> bool {
        self.native_plugins.remove(name).is_some()
    }

    /// Unregisters a WASM plugin by name, returning `true` if one was present.
    pub fn remove_wasm(&mut self, name: &str) -> bool {
        self.wasm_plugins.remove(name).is_some()
    }

    /// Returns a read-only reference to a loaded WASM plugin instance.
    pub fn wasm_plugin(&self, name: &str) -> Option<&WasmPluginInstance> {
        self.wasm_plugins.get(name)
    }

    /// Returns deterministic sorted names of all loaded WASM plugins.
    pub fn wasm_plugin_names(&self) -> Vec<String> {
        self.wasm_plugins.keys().cloned().collect()
    }

    /// Returns deterministic sorted names of all registered native plugins.
    pub fn native_plugin_names(&self) -> Vec<String> {
        self.native_plugins.keys().cloned().collect()
    }

    /// Returns deterministic sorted names of plugins active under the current [`PluginRuntimeMode`].
    pub fn active_plugin_names(&self) -> Vec<String> {
        match self.mode {
            PluginRuntimeMode::WasmSandbox => self.wasm_plugin_names(),
            PluginRuntimeMode::StaticNative => self.native_plugin_names(),
        }
    }

    /// Safely validates and atomically hot-swaps a WASM plugin.
    ///
    /// 1. Compiles and instantiates `wasm_bytes` inside a fuel- and memory-capped sandbox.
    /// 2. Forks a Copy-on-Write [`World`] snapshot (`world.fork_snapshot()`) and executes a
    ///    60-tick smoke test against the candidate. If any tick exhausts fuel or traps, the swap
    ///    aborts and any previously live plugin with `name` remains completely untouched.
    /// 3. Promotes a fresh sandbox instance atomically on pass and returns a [`HotSwapReport`].
    pub fn hot_swap_wasm(
        &mut self,
        name: &str,
        wasm_bytes: &[u8],
        world: &World,
        configs: &ConfigStore,
    ) -> Result<HotSwapReport, PluginError> {
        // 1. Instantiate candidate in sandbox
        let mut candidate = WasmPluginInstance::from_bytes(name, wasm_bytes, self.limits)?;
        let wasm_hash = candidate.wasm_hash();

        // 2. Fork CoW snapshot and run smoke test
        let mut forked_world = world.fork_snapshot();
        let ticks = self.smoke_test_ticks.max(1);
        let mut max_fuel_used = 0u64;
        let mut total_fuel_used = 0u64;
        let mut entities_tested = 0usize;

        for tick_idx in 0..ticks {
            // Exercise active input path on tick 0, then steady-state ticks 1..N.
            let (action_bits, move_dir) = if tick_idx == 0 {
                (ACTION_DASH, [0.0, 0.0, 1.0])
            } else {
                (0, [0.0, 0.0, 0.0])
            };

            let mut rows =
                pack_batch_rows(&forked_world, configs, action_bits, move_dir, DEFAULT_SMOKE_DT);
            let using_canary = rows.is_empty();
            if using_canary {
                // Ensure the candidate's `sag_plugin_tick` is always exercised even on an empty world.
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

        // 3. Promote a fresh clean instance so live state is uncontaminated by smoke-test ticks.
        let live_instance = WasmPluginInstance::from_bytes(name, wasm_bytes, self.limits)?;
        let replaced_existing = self
            .wasm_plugins
            .insert(name.to_string(), live_instance)
            .is_some();

        let avg_fuel_used = total_fuel_used / u64::from(ticks);
        tracing::info!(
            plugin = %name,
            replaced_existing,
            smoke_test_ticks = ticks,
            max_fuel_used,
            avg_fuel_used,
            "hot-swapped WASM plugin after passing smoke test"
        );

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

    /// Packs matching entities from `world` into [`EntityBatchRow`]s, executes all active plugins
    /// for the configured [`PluginRuntimeMode`], and writes dirty rows back to `world`.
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
                            tracing::error!(
                                plugin = %name,
                                fuel_used = instance.last_fuel_used(),
                                error = %err,
                                "WASM plugin trapped during tick_all; host survived and skipped writeback"
                            );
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
            PluginRuntimeMode::StaticNative => {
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

/// Packs all entities carrying `DashState` (alongside their `LocalTransform` and `Velocity`)
/// in deterministic sorted `EntityId` order.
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

/// Commits all dirty [`EntityBatchRow`]s back into `world`, returning the number of rows written.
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
        assert!((speed - 27.5).abs() < 1e-4, "expected 5.5/0.2 = 27.5, got {speed}");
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

        // When both dash_cooldown and cooldown_sec exist, dash_cooldown wins.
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
