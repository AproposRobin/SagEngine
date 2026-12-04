//! Unified deterministic simulation runner for Sagittarius Engine (`sag-app`).
//!
//! Executes the canonical 8-stage Tick DAG (`BusIngest` -> `FixedSimPre` ->
//! `FixedSimBlueprints` -> `FixedSimPlugins` -> `FixedSimPhysics` -> `HierarchySync` ->
//! `ReplicationAndObs` -> `RenderExtract`) cleanly across:
//! - Development builds (`feature = "dev"`): shared `Arc<RwLock<ProjectRuntime>>` with
//!   `BusDaemon`, `ConfigWatcher`, `AssetOverrideWatcher`, and `wasmtime` `PluginManager`.
//! - Stripped shipping builds (`--no-default-features --features shipping-static`):
//!   standalone runtime with statically linked native plugins (`player_dash`) and zero
//!   `sag-director`, `sag-bus`, or `wasmtime` dependencies.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::{Quat, Vec3};
use sag_assets::AssetOverrideWatcher;
#[cfg(any(not(feature = "bus"), feature = "render"))]
use sag_assets::AssetRegistry;
use sag_blueprints::BlueprintVm;
use sag_config::{ConfigStore, ConfigWatcher};
#[cfg(not(feature = "bus"))]
use sag_kernel::FixedClock;
use sag_kernel::{
    ExecutionStage, FrameArena, FramePerfDigest, SystemAccess, SystemDescriptor, SystemTiming,
    TickDag, TickGroup,
};
use sag_sdk::{ACTION_DASH, ACTION_FIRE, ACTION_JUMP};
#[cfg(not(feature = "bus"))]
use sag_world::PhysicsWorld;
use sag_world::{BodyKind, EntityId, LocalTransform, Velocity, World};
use thiserror::Error;

#[cfg(feature = "bus")]
use std::net::SocketAddr;
#[cfg(feature = "bus")]
use std::sync::Arc;
#[cfg(feature = "bus")]
use parking_lot::RwLock;
#[cfg(feature = "bus")]
use sag_bus::{BusDaemon, CustomRpcHandler, ProjectRuntime};

#[cfg(feature = "wasm-plugins")]
use parking_lot::Mutex;
#[cfg(feature = "wasm-plugins")]
use sag_plugins::{IncrementalWasmBuilder, PluginManager, PluginRuntimeMode};

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
use sag_sdk::{EntityBatchRow, SagBatchPlugin};

#[cfg(feature = "render")]
use sag_assets::AssetKind;
#[cfg(feature = "render")]
use sag_render::{
    CameraUniformData, DirectionalLightInput, MeshInstanceInput, PointLightInput, RenderFrameInput,
    VolumeOverlayBox,
};

const FRAME_ARENA_CAPACITY: usize = 64 * 1024;
const DEFAULT_GRAVITY: f32 = 22.0;
const DEFAULT_MOVE_SPEED: f32 = 7.5;
const DEFAULT_JUMP_HEIGHT: f32 = 1.6;
const DEFAULT_GROUND_ACCEL: f32 = 55.0;
const DEFAULT_GROUND_FRICTION: f32 = 12.0;
const DEFAULT_AIR_CONTROL: f32 = 0.45;
const DEFAULT_DASH_COOLDOWN: f32 = 1.1;
const DEFAULT_DASH_DISTANCE: f32 = 5.5;
const DEFAULT_DASH_DURATION: f32 = 0.18;
const DEFAULT_DASH_END_MOMENTUM: f32 = 0.55;

/// Errors returned while loading or running the Sagittarius application.
#[derive(Debug, Error)]
pub enum AppError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("project path not found: {0}")]
    ProjectNotFound(PathBuf),

    #[cfg(feature = "bus")]
    #[error("bus error: {0}")]
    Bus(#[from] sag_bus::BusError),

    #[error("world error: {0}")]
    World(#[from] sag_world::WorldError),

    #[error("config error: {0}")]
    Config(#[from] sag_config::ConfigError),

    #[error("asset error: {0}")]
    Asset(#[from] sag_assets::AssetError),

    #[error("blueprint error: {0}")]
    Blueprint(#[from] sag_blueprints::BlueprintError),

    #[cfg(feature = "render")]
    #[error("render error: {0}")]
    Render(#[from] sag_render::RenderError),

    #[error("{0}")]
    Message(String),
}

/// Per-tick player input snapshot consumed during `FixedSimPre` and `FixedSimPlugins`.
#[derive(Copy, Clone, Debug, Default)]
pub struct InputFrame {
    /// Desired world-space horizontal movement direction (XZ plane, length <= 1).
    pub move_dir: Vec3,
    /// Player jump trigger (Space).
    pub jump_pressed: bool,
    /// Player dash trigger (Left/Right Shift).
    pub dash_pressed: bool,
    /// Primary fire trigger (optional).
    pub fire_pressed: bool,
}

/// Summary emitted after each fixed simulation tick.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct TickReport {
    pub tick: u64,
    pub state_hash: [u8; 32],
    pub perf: FramePerfDigest,
    pub entity_count: usize,
    pub blueprint_events: usize,
    pub reloaded_configs: Vec<String>,
    pub reloaded_assets: Vec<String>,
}

/// Formats a 32-byte BLAKE3 hash as lowercase hexadecimal.
pub fn format_hash_hex(hash: [u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in hash {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Resolves `--project <path>` against the current working directory, falling back to the
/// workspace root if launched from inside `crates/sag-app`.
pub fn resolve_project_path(requested: &Path) -> Result<PathBuf, AppError> {
    if requested.is_dir() {
        return Ok(requested.to_path_buf());
    }
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent);
    if let Some(root) = workspace_root {
        let candidate = root.join(requested);
        if candidate.is_dir() {
            return Ok(candidate);
        }
    }
    Err(AppError::ProjectNotFound(requested.to_path_buf()))
}

/// Stripped standalone project runtime compiled when `feature = "bus"` is disabled
/// (e.g. `--no-default-features --features shipping-static`).
#[cfg(not(feature = "bus"))]
#[derive(serde::Deserialize)]
struct StandaloneProjectManifest {
    #[serde(default)]
    name: String,
    #[serde(default = "default_start_level")]
    start_level: String,
    #[serde(default)]
    enabled_plugins: Vec<String>,
}

#[cfg(not(feature = "bus"))]
fn default_start_level() -> String {
    "world/levels/arena_01.ron".to_string()
}

/// Stripped standalone project state with zero `sag-bus` / `sag-director` overhead.
#[cfg(not(feature = "bus"))]
pub struct StandaloneRuntime {
    pub project_root: PathBuf,
    pub project_name: String,
    pub start_level: String,
    pub enabled_plugins: Vec<String>,
    pub world: World,
    pub physics: PhysicsWorld,
    pub configs: ConfigStore,
    pub assets: AssetRegistry,
    pub blueprints: BlueprintVm,
    pub clock: FixedClock,
    pub last_perf: FramePerfDigest,
}

#[cfg(not(feature = "bus"))]
impl StandaloneRuntime {
    pub fn load_project(root: &Path) -> Result<Self, AppError> {
        let manifest_path = root.join("project.sag.ron");
        let manifest: StandaloneProjectManifest = if manifest_path.is_file() {
            let raw = std::fs::read_to_string(&manifest_path)?;
            ron::de::from_str(&raw)
                .map_err(|e| AppError::Message(format!("project.sag.ron parse error: {e}")))?
        } else {
            StandaloneProjectManifest {
                name: root
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sagittarius_project")
                    .to_string(),
                start_level: default_start_level(),
                enabled_plugins: Vec::new(),
            }
        };

        let mut configs = ConfigStore::new(root.join("configs"));
        let _ = configs.load_dir()?;

        let mut assets = AssetRegistry::new(root);
        if assets.slots_path().is_file() {
            assets.load_all()?;
        }

        let mut blueprints = BlueprintVm::new();
        let _ = blueprints.load_dir(root.join("blueprints"))?;

        let level_path = root.join(&manifest.start_level);
        let mut world = if level_path.is_file() {
            sag_world::load_level_ron(&level_path)?
        } else {
            World::new()
        };

        world.sync_hierarchy();
        let mut physics = PhysicsWorld::new();
        physics.rebuild_from_world(&world);

        for eid in world.entities() {
            if let Some(meta) = world.get_semantic_meta(eid) {
                if let Some(ref bp_id) = meta.blueprint_id {
                    if blueprints.blueprint(bp_id).is_some() {
                        let _ = blueprints.attach(eid, bp_id);
                    }
                }
            }
        }

        world.commit_snapshot();

        let project_name = if manifest.name.is_empty() {
            root.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("sagittarius_project")
                .to_string()
        } else {
            manifest.name
        };

        let tick = world.tick();
        Ok(Self {
            project_root: root.to_path_buf(),
            project_name,
            start_level: manifest.start_level,
            enabled_plugins: manifest.enabled_plugins,
            world,
            physics,
            configs,
            assets,
            blueprints,
            clock: FixedClock::new(),
            last_perf: FramePerfDigest {
                tick,
                total_us: 0,
                arena_high_water_bytes: 0,
                systems: Vec::new(),
            },
        })
    }
}

/// Core Sagittarius simulation host coordinating ECS, physics, blueprints, plugins,
/// hot-reload watchers, perf digests, and optional `sag-bus` IPC daemon.
pub struct EngineRunner {
    #[cfg(feature = "bus")]
    runtime: Arc<RwLock<ProjectRuntime>>,
    #[cfg(not(feature = "bus"))]
    runtime: StandaloneRuntime,

    #[cfg(feature = "wasm-plugins")]
    plugin_manager: Arc<Mutex<PluginManager>>,
    #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
    static_plugins: Vec<Box<dyn SagBatchPlugin>>,

    config_watcher: Option<ConfigWatcher>,
    asset_watcher: Option<AssetOverrideWatcher>,

    #[cfg(feature = "bus")]
    daemon: Option<BusDaemon>,

    frame_arena: FrameArena,
    system_p99: BTreeMap<String, u64>,
    tick_dag: Vec<ExecutionStage>,
}

impl EngineRunner {
    /// Loads a Sagittarius project directory and initializes all active runtime subsystems.
    pub fn load(project_root: &Path, start_watchers: bool) -> Result<Self, AppError> {
        let project_root = resolve_project_path(project_root)?;

        #[cfg(feature = "bus")]
        let runtime = Arc::new(RwLock::new(ProjectRuntime::load_project(&project_root)?));
        #[cfg(not(feature = "bus"))]
        let runtime = StandaloneRuntime::load_project(&project_root)?;

        let (config_watcher, asset_watcher) = if start_watchers {
            let cfg_dir = project_root.join("configs");
            let cw = if cfg_dir.is_dir() {
                match ConfigWatcher::new(&cfg_dir) {
                    Ok(w) => Some(w),
                    Err(err) => {
                        tracing::warn!(error = %err, "Failed to start ConfigWatcher");
                        None
                    }
                }
            } else {
                None
            };

            let ovr_dir = project_root.join("assets").join("overrides");
            let aw = if ovr_dir.is_dir() {
                match AssetOverrideWatcher::new(&ovr_dir) {
                    Ok(w) => Some(w),
                    Err(err) => {
                        tracing::warn!(error = %err, "Failed to start AssetOverrideWatcher");
                        None
                    }
                }
            } else {
                None
            };
            (cw, aw)
        } else {
            (None, None)
        };

        // Compile canonical 8-stage TickDag for structured scheduling metadata.
        let tick_dag = compile_canonical_tick_dag();

        #[cfg(feature = "wasm-plugins")]
        let plugin_manager = {
            let mut mgr = PluginManager::new(PluginRuntimeMode::WasmSandbox);
            #[cfg(feature = "shipping-static")]
            {
                mgr.register_native(player_dash::create_plugin());
            }

            // Auto-load any prebuilt `.wasm` modules for enabled_plugins in dev mode.
            #[cfg(feature = "bus")]
            let (enabled_plugins, world_clone, configs_clone) = {
                let rt = runtime.read();
                (
                    rt.enabled_plugins.clone(),
                    rt.world.fork_snapshot(),
                    rt.configs.clone(),
                )
            };
            #[cfg(not(feature = "bus"))]
            let (enabled_plugins, world_clone, configs_clone) = (
                runtime.enabled_plugins.clone(),
                runtime.world.fork_snapshot(),
                runtime.configs.clone(),
            );

            for plugin_name in &enabled_plugins {
                if let Some(wasm_path) = locate_prebuilt_wasm(&project_root, plugin_name) {
                    match std::fs::read(&wasm_path) {
                        Ok(bytes) => {
                            match mgr.hot_swap_wasm(plugin_name, &bytes, &world_clone, &configs_clone) {
                                Ok(report) => {
                                    tracing::info!(
                                        plugin = %report.plugin_name,
                                        path = %wasm_path.display(),
                                        max_fuel = report.max_fuel_used,
                                        "Loaded prebuilt WASM plugin"
                                    );
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        plugin = %plugin_name,
                                        path = %wasm_path.display(),
                                        error = %err,
                                        "Prebuilt WASM plugin failed smoke test"
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                plugin = %plugin_name,
                                path = %wasm_path.display(),
                                error = %err,
                                "Failed to read prebuilt WASM plugin"
                            );
                        }
                    }
                }
            }
            Arc::new(Mutex::new(mgr))
        };

        #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
        let static_plugins: Vec<Box<dyn SagBatchPlugin>> = {
            let plugin = player_dash::create_plugin();
            tracing::info!(
                plugin = %plugin.name(),
                "Registered statically linked native plugin (shipping-static)"
            );
            vec![plugin]
        };

        Ok(Self {
            runtime,
            #[cfg(feature = "wasm-plugins")]
            plugin_manager,
            #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
            static_plugins,
            config_watcher,
            asset_watcher,
            #[cfg(feature = "bus")]
            daemon: None,
            frame_arena: FrameArena::with_capacity(FRAME_ARENA_CAPACITY),
            system_p99: BTreeMap::new(),
            tick_dag,
        })
    }

    /// Returns the compiled canonical 8-stage execution schedule.
    #[allow(dead_code)]
    pub fn tick_dag(&self) -> &[ExecutionStage] {
        &self.tick_dag
    }

    /// Starts the loopback `BusDaemon` (`127.0.0.1:0`) with host custom RPC handlers
    /// (`plugin.build`, `capture`) when `feature = "bus"` is enabled.
    #[cfg(feature = "bus")]
    pub fn start_bus_daemon(&mut self) -> Result<SocketAddr, AppError> {
        if let Some(ref daemon) = self.daemon {
            return Ok(daemon.addr());
        }

        let handler = self.build_custom_rpc_handler();
        let daemon = BusDaemon::start_with_handler(Arc::clone(&self.runtime), Some(handler))?;
        let addr = daemon.addr();
        self.daemon = Some(daemon);
        Ok(addr)
    }

    /// Stops the background `BusDaemon` cleanly if running.
    #[cfg(feature = "bus")]
    pub fn stop_bus_daemon(&mut self) {
        if let Some(mut daemon) = self.daemon.take() {
            daemon.stop();
        }
    }

    /// Returns the active `BusDaemon` loopback address, if running.
    #[cfg(feature = "bus")]
    #[allow(dead_code)]
    pub fn daemon_addr(&self) -> Option<SocketAddr> {
        self.daemon.as_ref().map(BusDaemon::addr)
    }

    /// Exposes the shared `ProjectRuntime` lock for `sag-director` UI & actions.
    #[cfg(feature = "bus")]
    #[allow(dead_code)]
    pub fn shared_runtime(&self) -> Arc<RwLock<ProjectRuntime>> {
        Arc::clone(&self.runtime)
    }

    /// Executes one deterministic fixed simulation step (`dt` seconds, typically `1/60`).
    pub fn step_fixed(&mut self, input: &InputFrame, dt: f32, commit_snapshot: bool) -> TickReport {
        let tick_start = Instant::now();
        self.frame_arena.reset();

        // Reserve a small scratch marker in the frame arena to exercise per-tick arena usage.
        let _ = self.frame_arena.try_alloc_bytes(256, 64);

        let mut systems = Vec::with_capacity(7);

        // Stage 1: BusIngest (hot-reload configs & asset overrides, sync physics gravity)
        let t0 = Instant::now();
        let mut reloaded_configs = Vec::new();
        let mut reloaded_assets = Vec::new();
        let bp_events_count: usize;
        let current_tick: u64;
        let entity_count: usize;
        let state_hash: [u8; 32];

        {
            #[cfg(feature = "bus")]
            let mut rt_guard = self.runtime.write();
            #[cfg(feature = "bus")]
            let rt = &mut *rt_guard;
            #[cfg(not(feature = "bus"))]
            let rt = &mut self.runtime;

            if let Some(ref cw) = self.config_watcher {
                reloaded_configs = cw.drain_reloads(&mut rt.configs);
            }
            if let Some(ref aw) = self.asset_watcher {
                reloaded_assets = aw.drain_changes(&mut rt.assets);
            }

            let gravity = rt
                .configs
                .get_f32("movement", "gravity")
                .unwrap_or(DEFAULT_GRAVITY)
                .abs();
            rt.physics.gravity = Vec3::new(0.0, -gravity, 0.0);

            let ingest_us = t0.elapsed().as_micros() as u64;
            systems.push(record_timing(
                &mut self.system_p99,
                "bus_ingest",
                TickGroup::BusIngest,
                ingest_us,
                300,
            ));

            // Stage 2: FixedSimPre (advance tick + apply player locomotion input)
            let t1 = Instant::now();
            current_tick = rt.world.advance_tick();
            rt.clock.tick = current_tick;
            apply_player_input(&mut rt.world, &rt.configs, input, dt);
            let pre_us = t1.elapsed().as_micros() as u64;
            systems.push(record_timing(
                &mut self.system_p99,
                "fixed_sim_pre",
                TickGroup::FixedSimPre,
                pre_us,
                500,
            ));

            // Stage 3: FixedSimBlueprints (auto-attach + deterministic BlueprintVm tick)
            let t2 = Instant::now();
            sync_blueprint_attachments(&rt.world, &mut rt.blueprints);
            let bp_events = rt
                .blueprints
                .tick_all(&mut rt.world, &rt.physics, &rt.configs, dt);
            bp_events_count = bp_events.len();
            let bp_us = t2.elapsed().as_micros() as u64;
            systems.push(record_timing(
                &mut self.system_p99,
                "fixed_sim_blueprints",
                TickGroup::FixedSimBlueprints,
                bp_us,
                2_000,
            ));

            // Stage 4: FixedSimPlugins (WASM sandbox in dev, static native in shipping-static)
            let t3 = Instant::now();
            let mut action_bits = 0u32;
            if input.dash_pressed {
                action_bits |= ACTION_DASH;
            }
            if input.jump_pressed {
                action_bits |= ACTION_JUMP;
            }
            if input.fire_pressed {
                action_bits |= ACTION_FIRE;
            }

            #[cfg(feature = "wasm-plugins")]
            {
                let ran_plugins = {
                    let mut mgr = self.plugin_manager.lock();
                    if mgr.active_plugin_names().is_empty() {
                        false
                    } else {
                        let _reports = mgr.tick_all(
                            &mut rt.world,
                            &rt.configs,
                            action_bits,
                            input.move_dir.to_array(),
                            dt,
                        );
                        true
                    }
                };
                if !ran_plugins {
                    apply_builtin_dash(&mut rt.world, &rt.configs, input, dt);
                }
            }
            #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
            {
                if self.static_plugins.is_empty() {
                    apply_builtin_dash(&mut rt.world, &rt.configs, input, dt);
                } else {
                    run_static_plugins(
                        &mut self.static_plugins,
                        &mut rt.world,
                        &rt.configs,
                        action_bits,
                        input.move_dir.to_array(),
                        dt,
                    );
                }
            }
            #[cfg(all(not(feature = "wasm-plugins"), not(feature = "shipping-static")))]
            {
                let _ = action_bits;
                apply_builtin_dash(&mut rt.world, &rt.configs, input, dt);
            }
            let plugin_us = t3.elapsed().as_micros() as u64;
            systems.push(record_timing(
                &mut self.system_p99,
                "fixed_sim_plugins",
                TickGroup::FixedSimPlugins,
                plugin_us,
                2_000,
            ));

            // Stage 5: FixedSimPhysics (Rapier3D step + kinematic non-body velocity integration)
            let t4 = Instant::now();
            rt.physics.step(&mut rt.world, dt);
            keep_player_capsules_upright(&mut rt.world);
            integrate_non_physics_velocities(&mut rt.world, dt);
            let phys_us = t4.elapsed().as_micros() as u64;
            systems.push(record_timing(
                &mut self.system_p99,
                "fixed_sim_physics",
                TickGroup::FixedSimPhysics,
                phys_us,
                2_500,
            ));

            // Stage 6: HierarchySync (depth-bucketed LocalTransform -> GlobalTransform)
            let t5 = Instant::now();
            rt.world.sync_hierarchy();
            let hier_us = t5.elapsed().as_micros() as u64;
            systems.push(record_timing(
                &mut self.system_p99,
                "hierarchy_sync",
                TickGroup::HierarchySync,
                hier_us,
                1_500,
            ));

            // Stage 7: ReplicationAndObs (CoW snapshot commit + perf digest)
            let t6 = Instant::now();
            if commit_snapshot {
                rt.world.commit_snapshot();
            }
            entity_count = rt.world.entity_count();
            state_hash = rt.world.state_hash();
            let obs_us = t6.elapsed().as_micros() as u64;
            systems.push(record_timing(
                &mut self.system_p99,
                "replication_and_obs",
                TickGroup::ReplicationAndObs,
                obs_us,
                500,
            ));

            let total_us = tick_start.elapsed().as_micros() as u64;
            rt.last_perf = FramePerfDigest {
                tick: current_tick,
                total_us,
                arena_high_water_bytes: self.frame_arena.high_water_mark(),
                systems: systems.clone(),
            };
        }

        let total_us = tick_start.elapsed().as_micros() as u64;
        TickReport {
            tick: current_tick,
            state_hash,
            perf: FramePerfDigest {
                tick: current_tick,
                total_us,
                arena_high_water_bytes: self.frame_arena.high_water_mark(),
                systems,
            },
            entity_count,
            blueprint_events: bp_events_count,
            reloaded_configs,
            reloaded_assets,
        }
    }

    /// Returns the loaded project name.
    pub fn project_name(&self) -> String {
        #[cfg(feature = "bus")]
        {
            self.runtime.read().project_name.clone()
        }
        #[cfg(not(feature = "bus"))]
        {
            self.runtime.project_name.clone()
        }
    }

    /// Returns the loaded start level relative path.
    pub fn start_level(&self) -> String {
        #[cfg(feature = "bus")]
        {
            self.runtime.read().start_level.clone()
        }
        #[cfg(not(feature = "bus"))]
        {
            self.runtime.start_level.clone()
        }
    }

    /// Returns the project root path on disk.
    #[allow(dead_code)]
    pub fn project_root(&self) -> PathBuf {
        #[cfg(feature = "bus")]
        {
            self.runtime.read().project_root.clone()
        }
        #[cfg(not(feature = "bus"))]
        {
            self.runtime.project_root.clone()
        }
    }

    /// Current simulation tick.
    pub fn tick(&self) -> u64 {
        #[cfg(feature = "bus")]
        {
            self.runtime.read().world.tick()
        }
        #[cfg(not(feature = "bus"))]
        {
            self.runtime.world.tick()
        }
    }

    /// Current alive entity count.
    pub fn entity_count(&self) -> usize {
        #[cfg(feature = "bus")]
        {
            self.runtime.read().world.entity_count()
        }
        #[cfg(not(feature = "bus"))]
        {
            self.runtime.world.entity_count()
        }
    }

    /// Current physics body count.
    pub fn physics_body_count(&self) -> usize {
        #[cfg(feature = "bus")]
        {
            self.runtime.read().physics.body_count()
        }
        #[cfg(not(feature = "bus"))]
        {
            self.runtime.physics.body_count()
        }
    }

    /// Deterministic BLAKE3 world state hash.
    pub fn state_hash(&self) -> [u8; 32] {
        #[cfg(feature = "bus")]
        {
            self.runtime.read().world.state_hash()
        }
        #[cfg(not(feature = "bus"))]
        {
            self.runtime.world.state_hash()
        }
    }

    /// Last recorded `FramePerfDigest`.
    pub fn last_perf(&self) -> FramePerfDigest {
        #[cfg(feature = "bus")]
        {
            self.runtime.read().last_perf.clone()
        }
        #[cfg(not(feature = "bus"))]
        {
            self.runtime.last_perf.clone()
        }
    }

    /// Number of active loaded gameplay plugins (WASM or static native).
    pub fn active_plugin_names(&self) -> Vec<String> {
        #[cfg(feature = "wasm-plugins")]
        {
            self.plugin_manager.lock().active_plugin_names()
        }
        #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
        {
            self.static_plugins
                .iter()
                .map(|p| p.name().to_string())
                .collect()
        }
        #[cfg(all(not(feature = "wasm-plugins"), not(feature = "shipping-static")))]
        {
            Vec::new()
        }
    }

    /// Returns `(remaining_cd, configured_cooldown)` for the primary `PlayerControlled` entity,
    /// enabling a live Playtest HUD dash readiness / cooldown indicator.
    #[allow(dead_code)]
    pub fn player_dash_cooldown_status(&self) -> Option<(f32, f32)> {
        #[cfg(feature = "bus")]
        let rt_guard = self.runtime.read();
        #[cfg(feature = "bus")]
        let (world, configs) = (&rt_guard.world, &rt_guard.configs);
        #[cfg(not(feature = "bus"))]
        let (world, configs) = (&self.runtime.world, &self.runtime.configs);

        for eid in world.entities() {
            if world.get_player_controlled(eid).is_some() {
                if let Some(dash) = world.get_dash_state(eid) {
                    let params = resolve_entity_dash_config(world, eid, configs);
                    return Some((dash.remaining_cd.max(0.0), params.cooldown));
                }
            }
        }
        None
    }

    /// Returns the primary `PlayerControlled` entity's world position and facing yaw (radians).
    #[cfg(feature = "render")]
    pub fn player_pose(&self) -> Option<(Vec3, f32)> {
        #[cfg(feature = "bus")]
        let rt_guard = self.runtime.read();
        #[cfg(feature = "bus")]
        let world = &rt_guard.world;
        #[cfg(not(feature = "bus"))]
        let world = &self.runtime.world;

        for eid in world.entities() {
            if world.get_player_controlled(eid).is_some() {
                if let Some(tf) = world.get_local_transform(eid) {
                    let (yaw, _, _) = tf.rotation.to_euler(glam::EulerRot::YXZ);
                    return Some((tf.position, yaw));
                }
            }
        }
        None
    }

    /// Extracts a `RenderFrameInput` from either the live world or a CoW scrubbed tick snapshot,
    /// ensuring all referenced asset slots are resolved in `AssetRegistry`.
    #[cfg(feature = "render")]
    pub fn extract_render_frame(
        &mut self,
        camera: CameraUniformData,
        show_wireframes: bool,
        volumes: Vec<VolumeOverlayBox>,
        scrub_tick: Option<u64>,
        highlight_fn: impl Fn(EntityId) -> u32,
    ) -> RenderFrameInput {
        #[cfg(feature = "bus")]
        let mut rt_guard = self.runtime.write();
        #[cfg(feature = "bus")]
        let rt = &mut *rt_guard;
        #[cfg(not(feature = "bus"))]
        let rt = &mut self.runtime;

        let scrubbed = scrub_tick.and_then(|t| rt.world.fork_from_tick(t).ok());
        let world_ref: &World = scrubbed.as_ref().unwrap_or(&rt.world);

        build_render_frame_from_world(
            world_ref,
            &mut rt.assets,
            camera,
            show_wireframes,
            volumes,
            highlight_fn,
        )
    }

    /// Borrows the live `AssetRegistry` inside a closure for rendering.
    #[cfg(feature = "render")]
    pub fn with_assets<R>(&self, f: impl FnOnce(&AssetRegistry) -> R) -> R {
        #[cfg(feature = "bus")]
        {
            let rt = self.runtime.read();
            f(&rt.assets)
        }
        #[cfg(not(feature = "bus"))]
        {
            f(&self.runtime.assets)
        }
    }

    /// Builds the `CustomRpcHandler` wired into `BusDaemon` for `"plugin.build"` and `"capture"`.
    #[cfg(feature = "bus")]
    fn build_custom_rpc_handler(&self) -> CustomRpcHandler {
        #[cfg(feature = "wasm-plugins")]
        let plugin_mgr = Arc::clone(&self.plugin_manager);

        Arc::new(move |method, params, runtime| match method {
            #[cfg(feature = "wasm-plugins")]
            "plugin.build" => {
                let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
                    return Some(Err(sag_bus::StructuredDiagnostic::error(
                        "SAG_E040_PLUGIN_PARAMS",
                        sag_bus::DiagnosticTarget::Protocol("plugin.build".to_string()),
                        "missing string 'name' parameter for plugin.build",
                    )));
                };
                let plugin_dir = runtime.project_root.join("plugins").join(name);
                let cache_dir = runtime.project_root.join(".sag_cache").join("plugin_build");
                let builder = IncrementalWasmBuilder::new(&cache_dir);
                match builder.build_plugin(&plugin_dir) {
                    Ok(output) => {
                        let mut mgr = plugin_mgr.lock();
                        match mgr.hot_swap_wasm(
                            name,
                            &output.wasm_bytes,
                            &runtime.world,
                            &runtime.configs,
                        ) {
                            Ok(report) => Some(Ok(serde_json::json!({
                                "hot_swap": report,
                                "elapsed_ms": output.elapsed_ms,
                                "wasm_path": output.wasm_path.display().to_string(),
                            }))),
                            Err(err) => Some(Err(sag_bus::StructuredDiagnostic::error(
                                "SAG_E041_PLUGIN_HOTSWAP",
                                sag_bus::DiagnosticTarget::Protocol(format!("plugin:{name}")),
                                format!("WASM smoke test / hot-swap failed: {err}"),
                            ))),
                        }
                    }
                    Err(err) => Some(Err(sag_bus::StructuredDiagnostic::error(
                        "SAG_E042_PLUGIN_BUILD",
                        sag_bus::DiagnosticTarget::Protocol(format!("plugin:{name}")),
                        format!("WASM plugin build failed: {err}"),
                    ))),
                }
            }

            #[cfg(feature = "render")]
            "capture" => {
                use sag_render::{RenderBackend, VisionCaptureRequest, VisionPassKind, WgpuRenderer};
                let width = params
                    .get("width")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(640) as u32;
                let height = params
                    .get("height")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(360) as u32;
                let req = VisionCaptureRequest {
                    width: width.clamp(64, 2048),
                    height: height.clamp(64, 2048),
                    passes: vec![
                        VisionPassKind::Rgb,
                        VisionPassKind::Depth,
                        VisionPassKind::SemanticId,
                        VisionPassKind::NavmeshWireframe,
                    ],
                };
                let out_dir = runtime
                    .project_root
                    .join(".sag_cache")
                    .join("captures")
                    .join(format!("tick_{}", runtime.world.tick()));
                let frame = build_render_frame_from_world(
                    &runtime.world,
                    &mut runtime.assets,
                    CameraUniformData::default(),
                    false,
                    Vec::new(),
                    |_| sag_render::HIGHLIGHT_NONE,
                );
                match WgpuRenderer::new_headless(req.width, req.height).and_then(|mut r| {
                    r.capture_vision_passes(&req, &frame, &runtime.assets, &out_dir)
                }) {
                    Ok(res) => Some(Ok(serde_json::to_value(res).unwrap_or_default())),
                    Err(err) => Some(Err(sag_bus::StructuredDiagnostic::error(
                        "SAG_E050_CAPTURE_FAILED",
                        sag_bus::DiagnosticTarget::Protocol("capture".to_string()),
                        format!("Vision capture failed: {err}"),
                    ))),
                }
            }

            _ => {
                let _ = (&params, &runtime);
                None
            }
        })
    }
}

/// Builds the canonical 8-stage `TickDag` describing the Sagittarius simulation loop.
fn compile_canonical_tick_dag() -> Vec<ExecutionStage> {
    let descriptors = vec![
        SystemDescriptor {
            id: "bus_ingest".to_string(),
            group: TickGroup::BusIngest,
            access: SystemAccess::new().write::<ConfigStore>(),
        },
        SystemDescriptor {
            id: "fixed_sim_pre".to_string(),
            group: TickGroup::FixedSimPre,
            access: SystemAccess::new().write::<Velocity>(),
        },
        SystemDescriptor {
            id: "fixed_sim_blueprints".to_string(),
            group: TickGroup::FixedSimBlueprints,
            access: SystemAccess::new().write::<World>(),
        },
        SystemDescriptor {
            id: "fixed_sim_plugins".to_string(),
            group: TickGroup::FixedSimPlugins,
            access: SystemAccess::new().write::<Velocity>(),
        },
        SystemDescriptor {
            id: "fixed_sim_physics".to_string(),
            group: TickGroup::FixedSimPhysics,
            access: SystemAccess::new().write::<LocalTransform>(),
        },
        SystemDescriptor {
            id: "hierarchy_sync".to_string(),
            group: TickGroup::HierarchySync,
            access: SystemAccess::new().write::<sag_world::GlobalTransform>(),
        },
        SystemDescriptor {
            id: "replication_and_obs".to_string(),
            group: TickGroup::ReplicationAndObs,
            access: SystemAccess::new().read::<World>(),
        },
        SystemDescriptor {
            id: "render_extract".to_string(),
            group: TickGroup::RenderExtract,
            access: SystemAccess::new().read::<World>(),
        },
    ];
    TickDag::compile(&descriptors)
}

fn record_timing(
    p99_map: &mut BTreeMap<String, u64>,
    system_id: &str,
    group: TickGroup,
    last_us: u64,
    budget_us: u64,
) -> SystemTiming {
    let entry = p99_map.entry(system_id.to_string()).or_insert(0);
    if last_us > *entry {
        *entry = last_us;
    }
    SystemTiming::new(system_id, group, last_us, *entry, budget_us)
}

/// Applies WASD horizontal steering and Space jump to `PlayerControlled` entities.
fn apply_player_input(world: &mut World, configs: &ConfigStore, input: &InputFrame, dt: f32) {
    let move_speed = configs
        .get_f32("movement", "move_speed")
        .unwrap_or(DEFAULT_MOVE_SPEED);
    let jump_height = configs
        .get_f32("movement", "jump_height")
        .unwrap_or(DEFAULT_JUMP_HEIGHT);
    let gravity = configs
        .get_f32("movement", "gravity")
        .unwrap_or(DEFAULT_GRAVITY)
        .abs();
    let ground_accel = configs
        .get_f32("movement", "ground_accel")
        .unwrap_or(DEFAULT_GROUND_ACCEL);
    let ground_friction = configs
        .get_f32("movement", "ground_friction")
        .unwrap_or(DEFAULT_GROUND_FRICTION);
    let air_control = configs
        .get_f32("movement", "air_control")
        .unwrap_or(DEFAULT_AIR_CONTROL);

    let horizontal_input = Vec3::new(input.move_dir.x, 0.0, input.move_dir.z);
    let has_move = horizontal_input.length_squared() > 1e-4;
    let wish_dir = if has_move {
        horizontal_input.normalize()
    } else {
        Vec3::ZERO
    };

    for eid in world.entities() {
        let Some(&pc) = world.get_player_controlled(eid) else {
            continue;
        };
        let dash_active = world
            .get_dash_state(eid)
            .map(|d| d.active_timer > 0.0)
            .unwrap_or(false);

        if let Some(vel) = world.get_velocity_mut(eid) {
            if !dash_active {
                let mut horiz = Vec3::new(vel.linear.x, 0.0, vel.linear.z);
                if has_move {
                    let target = wish_dir * move_speed;
                    let accel = if pc.grounded {
                        ground_accel
                    } else {
                        ground_accel * air_control
                    };
                    let delta = target - horiz;
                    let max_step = accel * dt;
                    if delta.length_squared() <= max_step * max_step {
                        horiz = target;
                    } else {
                        horiz += delta.normalize() * max_step;
                    }
                } else if pc.grounded {
                    let damping = (1.0 - ground_friction * dt).clamp(0.0, 1.0);
                    horiz *= damping;
                    if horiz.length_squared() < 1e-4 {
                        horiz = Vec3::ZERO;
                    }
                }
                vel.linear.x = horiz.x;
                vel.linear.z = horiz.z;
            }

            if input.jump_pressed && pc.grounded {
                vel.linear.y = (2.0 * gravity * jump_height.max(0.1)).sqrt();
            }
            vel.angular = Vec3::ZERO;
        }

        if has_move {
            if let Some(tf) = world.get_local_transform_mut(eid) {
                let yaw = wish_dir.x.atan2(wish_dir.z);
                tf.rotation = Quat::from_rotation_y(yaw);
            }
        }
    }
}

/// Prevents dynamic player capsules from tipping over after Rapier contact responses.
fn keep_player_capsules_upright(world: &mut World) {
    for eid in world.entities() {
        if world.get_player_controlled(eid).is_none() {
            continue;
        }
        if let Some(tf) = world.get_local_transform_mut(eid) {
            let (yaw, _, _) = tf.rotation.to_euler(glam::EulerRot::YXZ);
            tf.rotation = Quat::from_rotation_y(yaw);
        }
        if let Some(vel) = world.get_velocity_mut(eid) {
            vel.angular = Vec3::ZERO;
        }
    }
}

/// Integrates velocities for kinematic/projectile entities that do not carry a dynamic `PhysicsBody`.
fn integrate_non_physics_velocities(world: &mut World, dt: f32) {
    let mut updates = Vec::new();
    for eid in world.entities() {
        let is_dynamic = world
            .get_physics_body(eid)
            .map(|b| b.kind == BodyKind::Dynamic)
            .unwrap_or(false);
        if is_dynamic {
            continue;
        }
        if let (Some(tf), Some(vel)) = (world.get_local_transform(eid), world.get_velocity(eid)) {
            if vel.linear.length_squared() > 1e-10 {
                updates.push((eid, tf.position + vel.linear * dt));
            }
        }
    }
    for (eid, new_pos) in updates {
        if let Some(tf) = world.get_local_transform_mut(eid) {
            tf.position = new_pos;
        }
    }
}

/// Ensures any entity whose `SemanticMeta` declares a known `blueprint_id` is attached to `BlueprintVm`.
fn sync_blueprint_attachments(world: &World, blueprints: &mut BlueprintVm) {
    for eid in world.entities() {
        if blueprints.runtime(eid).is_some() {
            continue;
        }
        if let Some(meta) = world.get_semantic_meta(eid) {
            if let Some(ref bp_id) = meta.blueprint_id {
                if blueprints.blueprint(bp_id).is_some() {
                    let _ = blueprints.attach(eid, bp_id);
                }
            }
        }
    }
}

/// Resolved live dash tuning parameters read from `configs/dash.ron` (or entity `config_refs`).
#[derive(Copy, Clone, Debug)]
struct DashParams {
    cooldown: f32,
    duration: f32,
    impulse_speed: f32,
    end_momentum: f32,
    preserve_vertical: bool,
}

fn resolve_entity_dash_config(
    world: &World,
    eid: EntityId,
    configs: &ConfigStore,
) -> DashParams {
    let mut candidates: Vec<&str> = Vec::with_capacity(3);
    if let Some(meta) = world.get_semantic_meta(eid) {
        if let Some(pref) = meta
            .config_refs
            .iter()
            .find(|r| r.to_ascii_lowercase().contains("dash"))
        {
            candidates.push(pref.as_str());
        }
    }
    if !candidates.contains(&"dash") {
        candidates.push("dash");
    }
    if !candidates.contains(&"DashConfig") {
        candidates.push("DashConfig");
    }

    let cooldown = candidates
        .iter()
        .find_map(|doc| {
            configs
                .get_f32(doc, "dash_cooldown")
                .or_else(|| configs.get_f32(doc, "cooldown_sec"))
        })
        .unwrap_or(DEFAULT_DASH_COOLDOWN)
        .max(0.05);

    let duration = candidates
        .iter()
        .find_map(|doc| {
            configs
                .get_f32(doc, "dash_duration")
                .or_else(|| configs.get_f32(doc, "active_duration_sec"))
        })
        .unwrap_or(DEFAULT_DASH_DURATION)
        .max(0.02);

    let distance = candidates
        .iter()
        .find_map(|doc| configs.get_f32(doc, "dash_distance"))
        .unwrap_or(DEFAULT_DASH_DISTANCE)
        .max(0.1);

    let impulse_speed = candidates
        .iter()
        .find_map(|doc| {
            if let Some(speed) = configs.get_f32(doc, "impulse_speed") {
                return Some(speed);
            }
            let dist = configs.get_f32(doc, "dash_distance")?;
            let dur = configs.get_f32(doc, "dash_duration").unwrap_or(duration);
            (dur > 1e-4).then_some(dist / dur)
        })
        .unwrap_or(distance / duration)
        .max(0.1);

    let end_momentum = candidates
        .iter()
        .find_map(|doc| configs.get_f32(doc, "dash_end_momentum"))
        .unwrap_or(DEFAULT_DASH_END_MOMENTUM)
        .clamp(0.0, 2.0);

    let preserve_vertical = candidates
        .iter()
        .find_map(|doc| configs.get_bool(doc, "preserve_vertical"))
        .unwrap_or(false);

    DashParams {
        cooldown,
        duration,
        impulse_speed,
        end_momentum,
        preserve_vertical,
    }
}

/// Built-in fallback dash execution reading live `configs/dash.ron` values whenever no WASM
/// or static native dash plugin is loaded (e.g. fresh scaffolded projects or standalone runs).
fn apply_builtin_dash(world: &mut World, configs: &ConfigStore, input: &InputFrame, dt: f32) {
    let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
    let move_horiz = Vec3::new(input.move_dir.x, 0.0, input.move_dir.z);
    let has_move_dir = move_horiz.is_finite() && move_horiz.length_squared() > 1e-4;
    let wish_dir = if has_move_dir {
        move_horiz.normalize()
    } else {
        Vec3::ZERO
    };

    for eid in world.entities() {
        if world.get_dash_state(eid).is_none() {
            continue;
        }
        let params = resolve_entity_dash_config(world, eid, configs);

        let (prev_active, new_remaining_cd, new_active) = {
            let Some(dash) = world.get_dash_state_mut(eid) else {
                continue;
            };
            let prev_active = dash.active_timer;
            dash.remaining_cd = (dash.remaining_cd - safe_dt).max(0.0);
            dash.active_timer = (dash.active_timer - safe_dt).max(0.0);
            (prev_active, dash.remaining_cd, dash.active_timer)
        };

        // When a dash burst finishes on this tick, scale residual horizontal speed by dash_end_momentum.
        if prev_active > 0.0 && new_active <= 0.0 {
            if let Some(vel) = world.get_velocity_mut(eid) {
                vel.linear.x *= params.end_momentum;
                vel.linear.z *= params.end_momentum;
            }
        }

        if input.dash_pressed && new_remaining_cd <= 0.0 {
            let dash_dir = if has_move_dir {
                wish_dir
            } else if let Some(tf) = world.get_local_transform(eid) {
                let fwd = tf.rotation * Vec3::Z;
                let fwd_horiz = Vec3::new(fwd.x, 0.0, fwd.z);
                if fwd_horiz.length_squared() > 1e-4 {
                    fwd_horiz.normalize()
                } else {
                    Vec3::Z
                }
            } else {
                Vec3::Z
            };

            if let Some(vel) = world.get_velocity_mut(eid) {
                vel.linear.x = dash_dir.x * params.impulse_speed;
                vel.linear.z = dash_dir.z * params.impulse_speed;
                if !params.preserve_vertical {
                    vel.linear.y = 0.0;
                }
            }

            if let Some(dash) = world.get_dash_state_mut(eid) {
                dash.remaining_cd = params.cooldown;
                dash.active_timer = params.duration;
            }
        }
    }
}

/// Executes statically linked `SagBatchPlugin`s directly with zero `wasmtime` dependency.
#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
fn run_static_plugins(
    plugins: &mut [Box<dyn SagBatchPlugin>],
    world: &mut World,
    configs: &ConfigStore,
    action_bits: u32,
    move_dir: [f32; 3],
    dt: f32,
) {
    if plugins.is_empty() {
        return;
    }

    for plugin in plugins.iter_mut() {
        let mut rows = Vec::new();
        for eid in world.entities() {
            let Some(dash) = world.get_dash_state(eid) else {
                continue;
            };
            let params = resolve_entity_dash_config(world, eid, configs);
            let pos = world
                .get_local_transform(eid)
                .map(|tf| tf.position.to_array())
                .unwrap_or([0.0; 3]);
            let vel = world
                .get_velocity(eid)
                .map(|v| v.linear.to_array())
                .unwrap_or([0.0; 3]);
            rows.push(EntityBatchRow {
                entity_id: eid.raw(),
                pos,
                vel,
                dash_remaining_cd: dash.remaining_cd,
                dash_active_timer: dash.active_timer,
                move_dir,
                action_bits,
                impulse_speed: params.impulse_speed,
                cooldown_sec: params.cooldown,
                dt,
                dirty: 0,
            });
        }

        if rows.is_empty() {
            continue;
        }

        plugin.tick_batch(&mut rows);

        for row in &rows {
            if !row.is_dirty() {
                continue;
            }
            let eid = EntityId(row.entity_id);
            if !world.is_alive(eid) {
                continue;
            }
            if let Some(vel) = world.get_velocity_mut(eid) {
                vel.linear = Vec3::from_array(row.vel);
            }
            if let Some(dash) = world.get_dash_state_mut(eid) {
                dash.remaining_cd = row.dash_remaining_cd;
                dash.active_timer = row.dash_active_timer;
            }
        }
    }
}

/// Locates a prebuilt `.wasm` artifact for `plugin_name` in standard cache/target paths.
#[cfg(feature = "wasm-plugins")]
fn locate_prebuilt_wasm(project_root: &Path, plugin_name: &str) -> Option<PathBuf> {
    let wasm_file = format!("{plugin_name}.wasm");
    let mut candidates = vec![project_root.join(".sag_cache").join("plugins").join(&wasm_file)];

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates.push(
                exe_dir
                    .join("samples")
                    .join("arena_proving_ground")
                    .join(".sag_cache")
                    .join("plugins")
                    .join(&wasm_file),
            );
        }
    }

    candidates.push(
        project_root
            .join("plugins")
            .join(plugin_name)
            .join("target")
            .join("wasm32-unknown-unknown")
            .join("release")
            .join(&wasm_file),
    );

    if let Some(workspace_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        candidates.push(
            workspace_root
                .join("target")
                .join("wasm32-unknown-unknown")
                .join("release")
                .join(&wasm_file),
        );
    }

    candidates.into_iter().find(|p| p.is_file())
}

/// Extracts a complete `RenderFrameInput` from `world` + `assets`.
#[cfg(feature = "render")]
pub fn build_render_frame_from_world(
    world: &World,
    assets: &mut AssetRegistry,
    camera: CameraUniformData,
    show_wireframes: bool,
    volumes: Vec<VolumeOverlayBox>,
    highlight_fn: impl Fn(EntityId) -> u32,
) -> RenderFrameInput {
    let mut instances = Vec::new();
    let mut point_lights = Vec::new();

    for eid in world.entities() {
        let Some(meta) = world.get_semantic_meta(eid) else {
            continue;
        };
        if meta.slot_id.is_empty() {
            continue;
        }

        // Skip non-3D slots (e.g. Audio SFX slots).
        if let Some(slot) = assets.get_slot(&meta.slot_id) {
            if slot.kind != AssetKind::Mesh3D {
                continue;
            }
            if assets.get_mesh(&meta.slot_id).is_none() {
                let _ = assets.resolve_slot(&meta.slot_id);
            }
        } else {
            continue;
        }

        let model = if let Some(gt) = world.get_global_transform(eid) {
            gt.matrix
        } else if let Some(lt) = world.get_local_transform(eid) {
            lt.to_matrix()
        } else {
            continue;
        };

        let pos = model.w_axis.truncate();
        // Add subtle atmospheric accent point lights for hazard & interactive landmarks.
        if point_lights.len() < sag_render::MAX_POINT_LIGHTS {
            if meta.role.eq_ignore_ascii_case("hazard") {
                point_lights.push(PointLightInput {
                    position: [pos.x, pos.y + 1.2, pos.z],
                    radius: 9.0,
                    color: [1.0, 0.48, 0.14],
                    intensity: 4.5,
                });
            } else if meta.role.eq_ignore_ascii_case("interactive") {
                point_lights.push(PointLightInput {
                    position: [pos.x, pos.y + 2.2, pos.z],
                    radius: 10.0,
                    color: [0.22, 0.85, 1.0],
                    intensity: 3.5,
                });
            }
        }

        instances.push(MeshInstanceInput {
            entity_id: eid.raw(),
            slot_id: meta.slot_id.clone(),
            model,
            highlight_mode: highlight_fn(eid),
        });
    }

    RenderFrameInput {
        camera,
        sun: DirectionalLightInput::default(),
        point_lights,
        instances,
        sprites_2d: Vec::new(),
        volumes,
        show_wireframes,
        fog_color: [0.14, 0.19, 0.26],
        fog_density: 0.007,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sag_config::{ConfigDocument, ConfigFieldDef, ConfigValue};
    use sag_world::{DashState, PlayerControlled, SemanticMeta};

    fn make_dash_config(
        cooldown: f64,
        distance: f64,
        duration: f64,
        end_momentum: f64,
        preserve_vertical: bool,
    ) -> ConfigStore {
        let mut store = ConfigStore::new("configs");
        let mut fields = BTreeMap::new();
        for (name, val, min, max) in [
            ("dash_cooldown", cooldown, 0.1, 10.0),
            ("dash_distance", distance, 1.0, 20.0),
            ("dash_duration", duration, 0.05, 1.0),
            ("dash_end_momentum", end_momentum, 0.0, 1.5),
        ] {
            fields.insert(
                name.to_string(),
                ConfigFieldDef {
                    value: ConfigValue::Float(val),
                    default_value: ConfigValue::Float(val),
                    min: Some(min),
                    max: Some(max),
                    unit: None,
                    description: String::new(),
                    human_tuned: false,
                },
            );
        }
        fields.insert(
            "preserve_vertical".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Bool(preserve_vertical),
                default_value: ConfigValue::Bool(preserve_vertical),
                min: None,
                max: None,
                unit: None,
                description: String::new(),
                human_tuned: false,
            },
        );
        store.register_default(ConfigDocument {
            name: "dash".to_string(),
            schema_version: 1,
            fields,
        });
        store
    }

    #[test]
    fn builtin_dash_reflects_live_dash_ron_fields() {
        let mut world = World::new();
        let eid = world.spawn();
        world
            .set_local_transform(eid, LocalTransform::default())
            .unwrap();
        world
            .set_velocity(
                eid,
                Velocity {
                    linear: Vec3::new(0.0, 4.0, 0.0),
                    angular: Vec3::ZERO,
                },
            )
            .unwrap();
        world.set_dash_state(eid, DashState::default()).unwrap();
        world
            .set_player_controlled(eid, PlayerControlled::default())
            .unwrap();
        world
            .set_semantic_meta(
                eid,
                SemanticMeta {
                    name: "Player".to_string(),
                    role: "player".to_string(),
                    slot_id: "slot://char/player_avatar".to_string(),
                    volume_id: None,
                    blueprint_id: None,
                    config_refs: vec!["movement".to_string(), "dash".to_string()],
                },
            )
            .unwrap();

        let mut configs = make_dash_config(0.75, 10.0, 0.25, 0.5, false);
        let dash_input = InputFrame {
            move_dir: Vec3::new(1.0, 0.0, 0.0),
            dash_pressed: true,
            ..InputFrame::default()
        };

        apply_builtin_dash(&mut world, &configs, &dash_input, 1.0 / 60.0);

        let vel = world.get_velocity(eid).unwrap();
        // 10.0 / 0.25 = 40.0 m/s along +X; vertical zeroed because preserve_vertical == false.
        assert!((vel.linear.x - 40.0).abs() < 1e-3, "vx={}", vel.linear.x);
        assert!(vel.linear.y.abs() < 1e-4, "vy={}", vel.linear.y);
        let ds = world.get_dash_state(eid).unwrap();
        assert!((ds.remaining_cd - 0.75).abs() < 1e-4);
        assert!((ds.active_timer - 0.25).abs() < 1e-4);

        // Advance past dash_duration -> end_momentum (0.5) scales horizontal velocity to 20.0.
        apply_builtin_dash(&mut world, &configs, &InputFrame::default(), 0.30);
        let vel_after = world.get_velocity(eid).unwrap();
        assert!((vel_after.linear.x - 20.0).abs() < 1e-3);

        // Wait out remaining cooldown, edit dash.ron live (cooldown=2.0, preserve_vertical=true).
        apply_builtin_dash(&mut world, &configs, &InputFrame::default(), 0.60);
        configs
            .set_human("dash", "dash_cooldown", ConfigValue::Float(2.0))
            .unwrap();
        configs
            .set_human("dash", "preserve_vertical", ConfigValue::Bool(true))
            .unwrap();
        world.get_velocity_mut(eid).unwrap().linear.y = 3.5;

        apply_builtin_dash(&mut world, &configs, &dash_input, 1.0 / 60.0);
        assert!((world.get_dash_state(eid).unwrap().remaining_cd - 2.0).abs() < 1e-4);
        assert!((world.get_velocity(eid).unwrap().linear.y - 3.5).abs() < 1e-4);
    }
}
