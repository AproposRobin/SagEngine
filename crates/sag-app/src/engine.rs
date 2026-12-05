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
use sag_anim::{
    AnimGraphDef, AnimGraphInstance, AnimGraphParams, AnimParamSlot, AuthoringGraphDefinition,
    GpuBoneMat3x4, PoseBufferPool, PoseTaskQueue, ProceduralGaitKind, RuntimeStateMotion,
    SkeletonAsset, TransitionCmpOp,
};
use sag_assets::AssetOverrideWatcher;
#[cfg(any(not(feature = "bus"), feature = "render"))]
use sag_assets::AssetRegistry;
use sag_audio::{
    AudioBackend, KiraAudioBackend, MultiPieAudioFocusRouter, NullAudioBackend, SpatialVoiceParams,
    SynthPreset,
};
use sag_blueprints::{BlueprintVm, BpEvent};
use sag_config::{ConfigStore, ConfigWatcher};
#[cfg(not(feature = "bus"))]
use sag_kernel::FixedClock;
use sag_kernel::{
    ExecutionStage, FramePerfDigest, JobPool, PagedFrameArena, RollingProfiler, SystemAccess,
    SystemDescriptor, TickDag, TickGroup,
};
use sag_sdk::{ACTION_DASH, ACTION_FIRE, ACTION_JUMP};
use sag_terrain::TerrainWorld;
use sag_ui::{build_hud_primitives, HudLayoutManifest, HudTelemetryState, UiPrimitiveGpu};
use sag_vfx::{VfxEmitterSpec, VfxPreset, VfxSystem};
use sag_world::{
    ArchetypeChunk, AsyncWorldCellLoader, BodyKind, DashState, EntityId, GlobalTransform,
    LocalTransform, Pawn, PhysicsBody, PhysicsWorld, PieLaunchConfig, PieStartReport,
    PlayerControlled, Velocity, World, WorldCellStreamer, WorldInstanceId, WorldManager, WorldPos,
    COMP_BIT_ARCHETYPE_INSTANCE, COMP_BIT_DASH_STATE, COMP_BIT_GLOBAL_TRANSFORM,
    COMP_BIT_LOCAL_TRANSFORM, COMP_BIT_PAWN, COMP_BIT_PHYSICS_BODY, COMP_BIT_PLAYER_CONTROLLED,
    COMP_BIT_VELOCITY, COMP_BIT_WORLD_POS, COMP_ID_ARCHETYPE_INSTANCE, COMP_ID_DASH_STATE,
    COMP_ID_LOCAL_TRANSFORM, COMP_ID_PAWN, COMP_ID_PHYSICS_BODY, COMP_ID_PLAYER_CONTROLLED,
    COMP_ID_SEMANTIC_META, COMP_ID_VELOCITY,
};
use thiserror::Error;

#[cfg(feature = "bus")]
use std::net::SocketAddr;
#[cfg(feature = "bus")]
use std::sync::Arc;
#[cfg(feature = "bus")]
use parking_lot::RwLock;
#[cfg(feature = "bus")]
use sag_bus::{BusDaemon, CustomRpcHandler, ProjectRuntime, PublishedWorldView};

#[cfg(feature = "wasm-plugins")]
use parking_lot::Mutex;
#[cfg(feature = "wasm-plugins")]
use sag_plugins::{IncrementalWasmBuilder, PluginManager, PluginRuntimeMode};

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
use sag_sdk::{
    ConfigSlabEntry, EntityBatchRow, PluginConfigDecl, PluginManifestDto, RawColBorrow,
    RawPluginCommand, SagBatchPlugin, SagPlugin, SagSystemCtx,
};
#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
use sag_world::{ColumnPatchPlan, ComponentId, ComponentSchema, FieldDescriptor, FieldKind};

#[cfg(feature = "render")]
use sag_assets::AssetKind;
#[cfg(feature = "render")]
use sag_render::{
    CameraMode, CameraUniformData, ClusteredPhase3Engine, DirectionalLightInput,
    HorizonVistaCellInput, MeshInstanceInput, Phase3SceneInput, PointLightInput, RenderBackend,
    RenderFrameInput, SharedGpuContext, VisionCaptureRequest, VisionCaptureResult, VisionPassKind,
    VolumeOverlayBox,
};

/// Project-tunable Phase 3 sky, fog, bloom, exposure, and wind settings (`configs/atmosphere.ron`).
#[derive(Copy, Clone, Debug)]
pub struct SceneAtmosphereParams {
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub bloom_intensity: f32,
    pub exposure: f32,
    pub wind_dir_xz: [f32; 2],
    pub wind_speed: f32,
}

impl Default for SceneAtmosphereParams {
    fn default() -> Self {
        Self {
            sun_dir: [-0.45, -0.78, -0.42],
            sun_color: [1.0, 0.94, 0.84],
            sun_intensity: 3.6,
            fog_color: [0.34, 0.44, 0.56],
            fog_density: 0.0018,
            bloom_intensity: 0.18,
            exposure: 1.05,
            wind_dir_xz: [0.85, 0.52],
            wind_speed: 1.0,
        }
    }
}

pub fn read_atmosphere_params(configs: &ConfigStore) -> SceneAtmosphereParams {
    let d = SceneAtmosphereParams::default();
    let get = |k: &str, fb: f32| configs.get_f32("atmosphere", k).unwrap_or(fb);
    let raw_dir = Vec3::new(
        get("sun_dir_x", d.sun_dir[0]),
        get("sun_dir_y", d.sun_dir[1]),
        get("sun_dir_z", d.sun_dir[2]),
    )
    .normalize_or_zero();
    let sun_dir = if raw_dir.length_squared() > 0.25 {
        raw_dir.to_array()
    } else {
        d.sun_dir
    };
    SceneAtmosphereParams {
        sun_dir,
        sun_color: [
            get("sun_color_r", d.sun_color[0]),
            get("sun_color_g", d.sun_color[1]),
            get("sun_color_b", d.sun_color[2]),
        ],
        sun_intensity: get("sun_intensity", d.sun_intensity).clamp(0.05, 24.0),
        fog_color: [
            get("fog_color_r", d.fog_color[0]),
            get("fog_color_g", d.fog_color[1]),
            get("fog_color_b", d.fog_color[2]),
        ],
        fog_density: get("fog_density", d.fog_density).clamp(0.0, 0.15),
        bloom_intensity: get("bloom_intensity", d.bloom_intensity).clamp(0.0, 1.5),
        exposure: get("exposure", d.exposure).clamp(0.15, 4.0),
        wind_dir_xz: [
            get("wind_dir_x", d.wind_dir_xz[0]),
            get("wind_dir_z", d.wind_dir_xz[1]),
        ],
        wind_speed: get("wind_speed", d.wind_speed).clamp(0.0, 12.0),
    }
}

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
    pub terrain: TerrainWorld,
    pub configs: ConfigStore,
    pub assets: AssetRegistry,
    pub pak_archive: Option<sag_assets::SagPakArchive>,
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
        let sagcfg_path = root.join("configs.sagcfg");
        if sagcfg_path.is_file() {
            if let Ok(bytes) = std::fs::read(&sagcfg_path) {
                if let Ok(baked) = sag_config::BakedConfigTable::from_rodata_bytes(&bytes) {
                    *configs.baked_mut() = baked;
                }
            }
        }

        let mut assets = AssetRegistry::new(root);
        if assets.slots_path().is_file() || root.join("objects").is_dir() {
            assets.load_all()?;
        }
        let mut pak_archive = None;
        if let Ok(entries) = std::fs::read_dir(root) {
            let mut paks: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|ext| ext == "sagpak"))
                .collect();
            paks.sort();
            if let Some(first_pak) = paks.first() {
                pak_archive = sag_assets::SagPakArchive::open(first_pak).ok();
            }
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
        let terrain = TerrainWorld::load_from_project_dir(root, &mut physics);

        sync_blueprint_attachments(&world, &mut blueprints);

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
            terrain,
            configs,
            assets,
            pak_archive,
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

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
type StaticV2ExecFn = fn(usize, &mut SagSystemCtx<'_>, &mut [RawColBorrow]);

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
struct StaticV2PluginEntry {
    manifest: PluginManifestDto,
    exec_fn: StaticV2ExecFn,
}

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
struct ShippingDylibPluginEntry {
    manifest: PluginManifestDto,
    vtable: sag_sdk::SagDylibVtable,
    _library: libloading::Library,
}

/// Core Sagittarius simulation host coordinating ECS, physics, blueprints, plugins,
/// hot-reload watchers, 256-tick rolling perf digests, work-stealing `JobPool`, and optional `sag-bus` IPC daemon.
pub struct EngineRunner {
    #[cfg(feature = "bus")]
    runtime: Arc<RwLock<ProjectRuntime>>,
    #[cfg(not(feature = "bus"))]
    runtime: StandaloneRuntime,

    #[cfg(feature = "wasm-plugins")]
    plugin_manager: Arc<Mutex<PluginManager>>,
    #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
    static_v2_plugins: Vec<StaticV2PluginEntry>,
    #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
    shipping_dylib_plugins: Vec<ShippingDylibPluginEntry>,
    #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
    static_plugins: Vec<Box<dyn SagBatchPlugin>>,

    config_watcher: Option<ConfigWatcher>,
    asset_watcher: Option<AssetOverrideWatcher>,
    landscape_mtime: Option<std::time::SystemTime>,
    hud_mtime: Option<std::time::SystemTime>,

    #[cfg(feature = "bus")]
    daemon: Option<BusDaemon>,

    pie_manager: Option<WorldManager>,
    pie_config: Option<PieLaunchConfig>,
    #[cfg(feature = "net")]
    pie_net_cluster: Option<crate::pie_net::PieNetClusterRuntime>,
    pie_runtimes: BTreeMap<WorldInstanceId, (PhysicsWorld, BlueprintVm)>,
    focused_pie_instance: WorldInstanceId,
    focused_aim_yaw_pitch: (f32, f32),
    audio_router: MultiPieAudioFocusRouter,

    job_pool: &'static JobPool,
    frame_arena: PagedFrameArena,
    profiler: RollingProfiler,
    tick_dag: Vec<ExecutionStage>,

    // Phase 3 (`TDD-007`) Runtime Subsystems (compiled in both `dev` & `shipping-static`!)
    cell_streamer: WorldCellStreamer,
    cell_loader: AsyncWorldCellLoader,
    pawn_skeleton: SkeletonAsset,
    pawn_anim_graph: AnimGraphDef,
    pawn_anim_inst: AnimGraphInstance,
    pawn_skin_palette: Vec<GpuBoneMat3x4>,
    anim_task_queue: PoseTaskQueue,
    anim_pose_pool: PoseBufferPool,
    vfx_system: VfxSystem,
    hud_manifest: HudLayoutManifest,
    hud_state: HudTelemetryState,
    has_combat_weapon: bool,
    crossbow_fire_cd: f32,
    crossbow_reload_cd: f32,
    crossbow_mag: u32,
    crossbow_reserve: u32,
}

impl EngineRunner {
    /// Loads a Sagittarius project directory and initializes all active runtime subsystems.
    pub fn load(project_root: &Path, start_watchers: bool) -> Result<Self, AppError> {
        let project_root = resolve_project_path(project_root)?;

        #[cfg(feature = "bus")]
        let runtime = Arc::new(RwLock::new(ProjectRuntime::load_project(&project_root)?));
        #[cfg(not(feature = "bus"))]
        let mut runtime = StandaloneRuntime::load_project(&project_root)?;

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
            let obj_dir = project_root.join("objects");
            let aw = if ovr_dir.is_dir() || obj_dir.is_dir() {
                let watch_res = {
                    #[cfg(feature = "bus")]
                    {
                        let rt = runtime.read();
                        AssetOverrideWatcher::watch_registry_async(
                            &rt.assets,
                            std::time::Duration::from_millis(100),
                        )
                    }
                    #[cfg(not(feature = "bus"))]
                    {
                        AssetOverrideWatcher::watch_registry_async(
                            &runtime.assets,
                            std::time::Duration::from_millis(100),
                        )
                    }
                };
                match watch_res {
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
                let wasm_bytes_opt = if let Some(wasm_path) =
                    locate_prebuilt_wasm(&project_root, plugin_name)
                {
                    std::fs::read(&wasm_path).ok()
                } else if plugin_name != "player_dash" {
                    let plugin_dir = project_root.join("plugins").join(plugin_name);
                    if plugin_dir.join("Cargo.toml").is_file() {
                        let cache_dir = project_root.join(".sag_cache").join("plugin_build");
                        IncrementalWasmBuilder::new(&cache_dir)
                            .build_plugin(&plugin_dir)
                            .ok()
                            .map(|out| out.wasm_bytes)
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(bytes) = wasm_bytes_opt {
                    match mgr.hot_swap_wasm(plugin_name, &bytes, &world_clone, &configs_clone) {
                        Ok(report) => {
                            #[cfg(feature = "bus")]
                            mgr.sync_wasm_schemas_into_world(
                                plugin_name,
                                &mut runtime.write().world,
                            );
                            #[cfg(not(feature = "bus"))]
                            mgr.sync_wasm_schemas_into_world(plugin_name, &mut runtime.world);
                            tracing::info!(
                                plugin = %report.plugin_name,
                                max_fuel = report.max_fuel_used,
                                "Loaded Tier-2 WASM plugin"
                            );
                        }
                        Err(err) => {
                            tracing::warn!(
                                plugin = %plugin_name,
                                error = %err,
                                "Tier-2 WASM plugin failed smoke test"
                            );
                        }
                    }
                }
            }
            Arc::new(Mutex::new(mgr))
        };

        #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
        let static_v2_plugins: Vec<StaticV2PluginEntry> = Vec::new();
        #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
        let shipping_dylib_plugins: Vec<ShippingDylibPluginEntry> = {
            #[cfg(feature = "bus")]
            let enabled = runtime.read().enabled_plugins.clone();
            #[cfg(not(feature = "bus"))]
            let enabled = runtime.enabled_plugins.clone();
            let mut loaded = Vec::new();
            for plugin_name in &enabled {
                #[cfg(feature = "bus")]
                let res = load_shipping_dylib_plugin(
                    &project_root,
                    plugin_name,
                    &mut runtime.write().world,
                );
                #[cfg(not(feature = "bus"))]
                let res =
                    load_shipping_dylib_plugin(&project_root, plugin_name, &mut runtime.world);
                if let Some(entry) = res {
                    loaded.push(entry);
                }
            }
            loaded
        };
        #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
        let static_plugins: Vec<Box<dyn SagBatchPlugin>> = Vec::new();

        let mut audio_router = MultiPieAudioFocusRouter::new("default");
        let audio_backend: Box<dyn AudioBackend> = if start_watchers {
            Box::new(KiraAudioBackend::new_or_fallback())
        } else {
            Box::new(NullAudioBackend::new())
        };
        audio_router.register_instance("default", audio_backend);
        if start_watchers {
            #[cfg(feature = "bus")]
            let (has_forest_wind, shrine_pos_opt) = {
                let rt = runtime.read();
                (rt.terrain.tile_count() > 0, find_shrine_audio_pos(&rt.world))
            };
            #[cfg(not(feature = "bus"))]
            let (has_forest_wind, shrine_pos_opt) = (
                runtime.terrain.tile_count() > 0,
                find_shrine_audio_pos(&runtime.world),
            );
            if let Some(b) = audio_router.backend_mut("default") {
                if has_forest_wind {
                    let _ = b.play_spatial(
                        None,
                        None,
                        SynthPreset::AmbientWind,
                        SpatialVoiceParams {
                            position: Vec3::new(0.0, 6.0, 0.0),
                            gain_db: -14.0,
                            max_distance_m: 250.0,
                            looping: true,
                            ..SpatialVoiceParams::default()
                        },
                    );
                }
                if let Some(spos) = shrine_pos_opt {
                    let _ = b.play_spatial(
                        None,
                        None,
                        SynthPreset::PortalHum,
                        SpatialVoiceParams {
                            position: spos + Vec3::new(0.0, 2.2, 0.0),
                            gain_db: -12.5,
                            max_distance_m: 44.0,
                            looping: true,
                            ..SpatialVoiceParams::default()
                        },
                    );
                }
            }
        }

        let pawn_skeleton = SkeletonAsset::preset_biped_humanoid();
        let pawn_anim_graph = {
            let mut st = BTreeMap::new();
            st.insert(
                "Idle".into(),
                RuntimeStateMotion::ProceduralGait {
                    kind: ProceduralGaitKind::BipedHumanoid,
                    cycle_freq_hz: 0.85,
                },
            );
            st.insert(
                "Move".into(),
                RuntimeStateMotion::ProceduralGait {
                    kind: ProceduralGaitKind::BipedHumanoid,
                    cycle_freq_hz: 1.95,
                },
            );
            AuthoringGraphDefinition {
                id: "anim/default_pawn".into(),
                initial_state: "Idle".into(),
                states: st,
                transitions: vec![
                    (
                        "Idle".into(),
                        "Move".into(),
                        AnimParamSlot::SpeedNorm,
                        TransitionCmpOp::Greater,
                        0.08,
                        0.16,
                    ),
                    (
                        "Move".into(),
                        "Idle".into(),
                        AnimParamSlot::SpeedNorm,
                        TransitionCmpOp::LessEq,
                        0.05,
                        0.18,
                    ),
                ],
            }
            .compile_to_runtime()
            .expect("compile default pawn AnimGraphDef")
        };
        let pawn_anim_inst = AnimGraphInstance::new(pawn_anim_graph.initial_state);
        let anim_pose_pool = PoseBufferPool::with_capacity(6, &pawn_skeleton);
        let hud_manifest = discover_project_hud_manifest(&project_root);
        let landscape_mtime = file_mtime(&project_root.join("world").join("terrain").join("landscape.ron"));
        let hud_mtime = discover_project_hud_mtime(&project_root);
        let mut vfx_system = VfxSystem::default();
        let mut hud_state = HudTelemetryState::default();
        let has_combat_weapon = {
            #[cfg(feature = "bus")]
            let rt_ref = runtime.read();
            #[cfg(feature = "bus")]
            let (w_ref, t_ref, c_ref) = (&rt_ref.world, &rt_ref.terrain, &rt_ref.configs);
            #[cfg(not(feature = "bus"))]
            let (w_ref, t_ref, c_ref) = (&runtime.world, &runtime.terrain, &runtime.configs);

            seed_world_vfx_emitters(w_ref, t_ref, c_ref, &mut vfx_system);
            let active_pawn = first_player_controlled_entity(w_ref);
            let dash_cd = c_ref
                .get_f32("dash", "cooldown")
                .unwrap_or(DEFAULT_DASH_COOLDOWN);
            let has_weapon = c_ref.get_doc("combat").is_some()
                || !w_ref.sparse().entities_with_tag("weapon").is_empty();
            sync_hud_state_extended(
                &mut hud_state,
                w_ref,
                c_ref,
                active_pawn,
                dash_cd,
                has_weapon.then_some((12, 72)),
            );
            has_weapon
        };
        let mut pawn_skin_palette = vec![GpuBoneMat3x4::IDENTITY];
        {
            #[cfg(feature = "bus")]
            let rt_ref = runtime.read();
            #[cfg(not(feature = "bus"))]
            let rt_ref = &runtime;
            append_wildlife_and_creature_skin_palettes(
                &rt_ref.world,
                0.0,
                &mut pawn_skin_palette,
            );
        }

        Ok(Self {
            runtime,
            #[cfg(feature = "wasm-plugins")]
            plugin_manager,
            #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
            static_v2_plugins,
            #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
            shipping_dylib_plugins,
            #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
            static_plugins,
            config_watcher,
            asset_watcher,
            landscape_mtime,
            hud_mtime,
            #[cfg(feature = "bus")]
            daemon: None,
            pie_manager: None,
            pie_config: None,
            #[cfg(feature = "net")]
            pie_net_cluster: None,
            pie_runtimes: BTreeMap::new(),
            focused_pie_instance: WorldInstanceId::EditorAuthored,
            focused_aim_yaw_pitch: (0.0, 0.0),
            audio_router,
            job_pool: JobPool::global(),
            frame_arena: PagedFrameArena::default(),
            profiler: RollingProfiler::new(),
            tick_dag,
            cell_streamer: WorldCellStreamer::new(),
            cell_loader: AsyncWorldCellLoader::new(),
            pawn_skeleton,
            pawn_anim_graph,
            pawn_anim_inst,
            pawn_skin_palette,
            anim_task_queue: PoseTaskQueue::default(),
            anim_pose_pool,
            vfx_system,
            hud_manifest,
            hud_state,
            has_combat_weapon,
            crossbow_fire_cd: 0.0,
            crossbow_reload_cd: 0.0,
            crossbow_mag: 12,
            crossbow_reserve: 72,
        })
    }

    /// Registers a stateless v2.0 [`SagPlugin`] (`SagColumnView` zero-copy `StaticNative` execution)
    /// for stripped `shipping-static` builds.
    #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
    pub fn register_static_sag_plugin<P: SagPlugin>(&mut self) {
        let manifest = P::manifest();
        #[cfg(feature = "bus")]
        sync_static_manifest_into_world(&mut self.runtime.write().world, &manifest);
        #[cfg(not(feature = "bus"))]
        sync_static_manifest_into_world(&mut self.runtime.world, &manifest);

        self.static_v2_plugins.retain(|e| e.manifest.plugin_name != manifest.plugin_name);
        self.static_v2_plugins.push(StaticV2PluginEntry {
            manifest,
            exec_fn: P::exec_system,
        });
    }

    /// Registers a legacy v1 [`SagBatchPlugin`] for stripped `shipping-static` builds.
    #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
    pub fn register_static_batch_plugin(&mut self, plugin: Box<dyn SagBatchPlugin>) {
        self.static_plugins.push(plugin);
    }

    /// Returns the shared work-stealing [`JobPool`].
    #[inline]
    pub fn job_pool(&self) -> &JobPool {
        self.job_pool
    }

    /// Returns the 256-tick [`RollingProfiler`].
    #[inline]
    pub fn profiler(&self) -> &RollingProfiler {
        &self.profiler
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

    /// Returns the ephemeral Open-for-Connect session token when `BusDaemon` is active.
    #[cfg(feature = "bus")]
    #[allow(dead_code)]
    pub fn daemon_session_token(&self) -> Option<String> {
        self.daemon.as_ref().map(|d| d.session_token().to_string())
    }

    /// Returns the primary connected CLI coding agent (`90s` renewable lease) when `BusDaemon` is active.
    #[cfg(feature = "bus")]
    #[allow(dead_code)]
    pub fn daemon_primary_agent(&self) -> Option<String> {
        self.daemon
            .as_ref()
            .and_then(|d| d.leases().primary_agent())
    }

    /// Publishes the latest `editor` [`PublishedWorldView`] to `BusDaemon`'s wait-free `InstanceRouter`.
    #[cfg(feature = "bus")]
    #[allow(dead_code)]
    pub fn sync_daemon_editor_view(&self) {
        if let Some(ref daemon) = self.daemon {
            let rt = self.runtime.read();
            daemon.sync_published_editor(&rt);
        }
    }

    /// Returns `true` when one or more CoW Play-In-Editor world forks are active.
    #[inline]
    pub fn is_pie_active(&self) -> bool {
        self.pie_manager
            .as_ref()
            .is_some_and(WorldManager::is_pie_active)
    }

    /// Forks `EditorAuthored` into isolated CoW `Pie*` world instance(s) (`< 5 ms` @ `500k` entities),
    /// spawns/possesses `PlayerController -> Pawn` per `GameModeRules`, and routes physics & audio
    /// to the focused PIE fork while leaving `EditorAuthored` untouched (`TDD-004` §2).
    pub fn launch_pie(&mut self, cfg: &PieLaunchConfig) -> Result<PieStartReport, AppError> {
        let (editor_snapshot, game_mode, forked_phys_proto, bp_proto, editor_body_count) = {
            #[cfg(feature = "bus")]
            let rt = self.runtime.read();
            #[cfg(not(feature = "bus"))]
            let rt = &self.runtime;
            (
                rt.world.fork_snapshot(),
                rt.world.game_mode_rules().cloned().unwrap_or_default(),
                rt.physics.fork_for_pie(),
                rt.blueprints.clone(),
                rt.physics.body_count(),
            )
        };
        let mut wm = WorldManager::new(editor_snapshot);
        wm.set_game_mode(game_mode);
        let report = wm.start_pie(cfg.clone())?;

        let primary = report
            .instances_spawned
            .iter()
            .copied()
            .find(|id| matches!(id, WorldInstanceId::PieStandalone | WorldInstanceId::PieClient(0)))
            .or_else(|| report.instances_spawned.first().copied())
            .unwrap_or(WorldInstanceId::PieStandalone);
        self.focused_pie_instance = primary;

        self.pie_runtimes.clear();
        for &inst_id in &report.instances_spawned {
            let pie_audio: Box<dyn AudioBackend> =
                if self.config_watcher.is_some() && inst_id == primary {
                    Box::new(KiraAudioBackend::new_or_fallback())
                } else {
                    Box::new(NullAudioBackend::new())
                };
            self.audio_router
                .register_instance(inst_id.as_cli_slug(), pie_audio);
            if let Some(pw) = wm.instance(inst_id) {
                let mut pie_phys = forked_phys_proto.fork_for_pie();
                if editor_body_count <= 50_000 {
                    pie_phys.rebuild_from_world(pw);
                }
                let mut pie_bp = bp_proto.clone();
                pie_bp.sync_from_world(pw);

                #[cfg(feature = "bus")]
                if let Some(ref daemon) = self.daemon {
                    if let Ok(editor_view) = daemon.router().load(Some("editor")) {
                        let slug = inst_id.as_cli_slug();
                        let view = PublishedWorldView::from_world_instance(
                            slug.clone(),
                            pw,
                            &pie_phys,
                            &editor_view,
                        );
                        daemon.router().publish_instance(&slug, view);
                    }
                }
                self.pie_runtimes.insert(inst_id, (pie_phys, pie_bp));
            }
        }
        self.audio_router
            .set_focused_instance(primary.as_cli_slug());

        #[cfg(feature = "net")]
        {
            let schema_hash = sag_world::SchemaRegistry::with_core_schemas().registry_hash();
            let configs_clone = {
                #[cfg(feature = "bus")]
                {
                    self.runtime.read().configs.clone()
                }
                #[cfg(not(feature = "bus"))]
                {
                    self.runtime.configs.clone()
                }
            };
            let config_hash = configs_clone.canonical_bake_hash();
            let mut net_cluster = crate::pie_net::PieNetClusterRuntime::from_launch_config(
                cfg,
                schema_hash,
                config_hash,
            );
            if let Some(ref mut cluster) = net_cluster {
                cluster.seed_from_world_manager(&mut wm);
                // Warm initial 2-RTT loopback handshakes when running instant local emulation
                if cfg.net_emulation.is_none() {
                    for _ in 0..8 {
                        cluster.step_cluster_tick(
                            &mut wm,
                            &mut self.pie_runtimes,
                            &configs_clone,
                            primary,
                            &InputFrame::default(),
                            0.0,
                            0.0,
                            self.job_pool,
                            1.0 / 60.0,
                            DEFAULT_GRAVITY,
                        );
                    }
                }
            }
            self.pie_net_cluster = net_cluster;
        }

        self.pie_config = Some(cfg.clone());
        self.pie_manager = Some(wm);
        self.crossbow_fire_cd = 0.0;
        self.crossbow_reload_cd = 0.0;
        self.crossbow_mag = 12;
        self.crossbow_reserve = 72;
        Ok(report)
    }

    /// Stops all active CoW PIE forks (`< 3 ms`) without clobbering `EditorAuthored` or concurrent `world.tx` edits.
    pub fn stop_pie(&mut self) {
        if let Some(mut wm) = self.pie_manager.take() {
            for inst_id in wm.active_instance_ids() {
                if !inst_id.is_editor() {
                    self.audio_router.remove_instance(&inst_id.as_cli_slug());
                }
            }
            let _ = wm.stop_pie();
        }
        self.pie_runtimes.clear();
        self.pie_config = None;
        #[cfg(feature = "net")]
        {
            self.pie_net_cluster = None;
        }
        self.focused_pie_instance = WorldInstanceId::EditorAuthored;
        self.audio_router.set_focused_instance("default");
        self.crossbow_fire_cd = 0.0;
        self.crossbow_reload_cd = 0.0;
        self.crossbow_mag = 12;
        self.crossbow_reserve = 72;
        #[cfg(feature = "bus")]
        if let Some(ref daemon) = self.daemon {
            daemon.router().clear_pie_instances();
        }
    }

    /// Updates camera aim `(yaw_rad, pitch_rad)` for the currently focused PIE/playtest player.
    #[inline]
    pub fn set_focused_aim_angles(&mut self, yaw_rad: f32, pitch_rad: f32) {
        self.focused_aim_yaw_pitch = (yaw_rad, pitch_rad);
    }

    /// Routes Multi-PIE audio solo focus & viewport camera to Player `player_idx` (`0..=3`).
    pub fn set_pie_audio_focus(&mut self, player_idx: u8) {
        if let Some(ref wm) = self.pie_manager {
            let candidate = if player_idx == 0 {
                if wm.instance(WorldInstanceId::PieClient(0)).is_some() {
                    WorldInstanceId::PieClient(0)
                } else if wm.instance(WorldInstanceId::PieServer).is_some() {
                    WorldInstanceId::PieServer
                } else {
                    WorldInstanceId::PieStandalone
                }
            } else {
                WorldInstanceId::PieClient(player_idx)
            };
            if wm.instance(candidate).is_some() {
                self.focused_pie_instance = candidate;
                self.audio_router
                    .set_focused_instance(candidate.as_cli_slug());
            }
        }
    }

    /// Stage-1-only ingest for paused `ViewportBrowse` (`Tick 0`): drains config/asset hot-reloads
    /// and syncs `GlobalTransform` hierarchy without advancing simulation ticks (`TDD-003` §1 & §3).
    pub fn ingest_only_editor(&mut self) {
        #[cfg(feature = "bus")]
        let mut rt_guard = self.runtime.write();
        #[cfg(feature = "bus")]
        let rt = &mut *rt_guard;
        #[cfg(not(feature = "bus"))]
        let rt = &mut self.runtime;

        if let Some(ref cw) = self.config_watcher {
            let _ = cw.drain_reloads(&mut rt.configs);
            let root = rt.project_root.clone();
            let land_path = root.join("world").join("terrain").join("landscape.ron");
            let cur_land_mt = file_mtime(&land_path);
            if cur_land_mt.is_some() && cur_land_mt != self.landscape_mtime {
                self.landscape_mtime = cur_land_mt;
                let mut reloaded = TerrainWorld::load_from_project_dir(&root, &mut rt.physics);
                let rev_bump = (cur_land_mt
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(1, |d| d.subsec_nanos() as u64 + d.as_secs()))
                    | 1;
                for c in reloaded.tiles().map(|(&c, _)| c).collect::<Vec<_>>() {
                    if let Some(tile) = reloaded.get_tile_mut(c) {
                        tile.revision = tile.revision.wrapping_add(rev_bump);
                    }
                }
                rt.terrain = reloaded;
            }
            let cur_hud_mt = discover_project_hud_mtime(&root);
            if cur_hud_mt.is_some() && cur_hud_mt != self.hud_mtime {
                self.hud_mtime = cur_hud_mt;
                self.hud_manifest = discover_project_hud_manifest(&root);
            }
        }
        if let Some(ref aw) = self.asset_watcher {
            let _ = aw.drain_changes(&mut rt.assets);
        }
        rt.world.sync_hierarchy_with_pool(self.job_pool);
    }

    /// Exposes the shared `ProjectRuntime` lock for `sag-director` UI, actions, and integration tests.
    #[cfg(feature = "bus")]
    #[allow(dead_code)]
    pub fn shared_runtime(&self) -> Arc<RwLock<ProjectRuntime>> {
        Arc::clone(&self.runtime)
    }

    /// Borrows [`World`], [`PhysicsWorld`], and [`TerrainWorld`] mutably across both `dev` (`bus`) and `shipping-*` profiles.
    #[allow(dead_code)]
    pub fn with_world_physics_mut<R>(
        &mut self,
        f: impl FnOnce(&mut World, &mut PhysicsWorld, &mut TerrainWorld) -> R,
    ) -> R {
        #[cfg(feature = "bus")]
        {
            let mut rt = self.runtime.write();
            let rt_ref = &mut *rt;
            f(&mut rt_ref.world, &mut rt_ref.physics, &mut rt_ref.terrain)
        }
        #[cfg(not(feature = "bus"))]
        {
            f(
                &mut self.runtime.world,
                &mut self.runtime.physics,
                &mut self.runtime.terrain,
            )
        }
    }

    /// Executes one deterministic fixed simulation step (`dt` seconds, typically `1/60`).
    pub fn step_fixed(&mut self, input: &InputFrame, dt: f32, commit_snapshot: bool) -> TickReport {
        let tick_start = Instant::now();
        self.frame_arena.reset();
        self.job_pool.reset_worker_arenas();

        // Reserve a small scratch marker in the paged frame arena to exercise per-tick arena usage.
        let _ = self.frame_arena.alloc_bytes(256, 64);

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
            systems.push(self.profiler.record_system(
                "bus_ingest",
                TickGroup::BusIngest,
                ingest_us,
                300,
            ));

            // Select active simulation world & isolated physics/blueprints:
            // - Networked Multi-PIE / LocalMesh (`pie_net_cluster.is_some()`): stepped atomically across
            //   all server/worker/client worlds via `PieNetClusterRuntime::step_cluster_tick` (0 double-stepping!).
            // - Standalone PIE / Editor Playtest: single-world 8-stage pipeline below.
            let focused_pie = self.focused_pie_instance;
            #[cfg(feature = "net")]
            let is_net_cluster_step =
                self.pie_net_cluster.is_some() && self.pie_manager.is_some();
            #[cfg(not(feature = "net"))]
            let is_net_cluster_step = false;

            if is_net_cluster_step {
                #[cfg(not(feature = "net"))]
                {
                    unreachable!();
                }
                #[cfg(feature = "net")]
                {
                    let t_net = Instant::now();
                    let (aim_yaw, aim_pitch) = self.focused_aim_yaw_pitch;
                    if let (Some(ref mut cluster), Some(ref mut wm)) =
                        (&mut self.pie_net_cluster, &mut self.pie_manager)
                    {
                        cluster.step_cluster_tick(
                            wm,
                            &mut self.pie_runtimes,
                            &rt.configs,
                            focused_pie,
                            input,
                            aim_yaw,
                            aim_pitch,
                            self.job_pool,
                            dt,
                            gravity,
                        );
                    }
                    let net_sim_us = t_net.elapsed().as_micros() as u64;
                    systems.push(self.profiler.record_system(
                        "pie_net_cluster",
                        TickGroup::ReplicationAndObs,
                        net_sim_us,
                        2_500,
                    ));

                    let anim_params = AnimGraphParams {
                        speed_norm: input.move_dir.length().clamp(0.0, 1.5),
                        move_xy: glam::Vec2::new(input.move_dir.x, -input.move_dir.z),
                        strafe_bank: input.move_dir.x.clamp(-1.0, 1.0),
                        grounded: true,
                        look_at_target_model: None,
                        left_foot_ik_model: None,
                        right_foot_ik_model: None,
                    };
                    if let Ok(pose) = self.pawn_anim_inst.step_and_evaluate(
                        &self.pawn_anim_graph,
                        &self.pawn_skeleton,
                        &[],
                        &[],
                        &anim_params,
                        dt,
                        &mut self.anim_task_queue,
                        &mut self.anim_pose_pool,
                    ) {
                        self.pawn_skin_palette.clear();
                        self.pawn_skin_palette.push(GpuBoneMat3x4::IDENTITY);
                        self.pawn_skin_palette
                            .extend_from_slice(&pose.skin_matrices_3x4);
                        append_wildlife_and_creature_skin_palettes(
                            &rt.world,
                            (rt.world.tick() as f32) * dt,
                            &mut self.pawn_skin_palette,
                        );
                    }

                    bp_events_count = 0;
                    if let Some(ref mut wm) = self.pie_manager {
                        let active_pawn = self
                            .pie_net_cluster
                            .as_ref()
                            .and_then(|c| c.possessed_pawn_for_instance(focused_pie, wm));
                        if let Some(mut pw) = wm.pie_mut(focused_pie) {
                            let fw = pw.world_mut();
                            current_tick = fw.tick();
                            state_hash = if commit_snapshot {
                                fw.commit_snapshot().state_hash
                            } else {
                                fw.state_hash_with_pool(self.job_pool)
                            };
                            entity_count = fw.entity_count();
                            let pawn_eid =
                                active_pawn.or_else(|| first_player_controlled_entity(fw));
                            if input.fire_pressed {
                                let muzzle_pos = pawn_eid
                                    .and_then(|e| fw.get_local_transform(e))
                                    .map(|t| t.position + Vec3::new(0.0, 1.35, -0.5))
                                    .unwrap_or(Vec3::new(0.0, 1.4, -0.5));
                                self.vfx_system.spawn_burst(
                                    &VfxEmitterSpec::from_preset(VfxPreset::WeaponMuzzleFlash),
                                    muzzle_pos,
                                    Vec3::NEG_Z,
                                );
                            }
                            self.vfx_system.step(dt, Vec3::new(0.65, 0.0, 0.25));
                            let dash_cd = rt
                                .configs
                                .get_f32("dash", "cooldown")
                                .unwrap_or(DEFAULT_DASH_COOLDOWN);
                            self.hud_state.sync_from_world(
                                fw,
                                Some(&rt.configs),
                                pawn_eid,
                                dash_cd,
                            );
                        } else {
                            current_tick = rt.world.tick();
                            state_hash = rt.world.state_hash();
                            entity_count = rt.world.entity_count();
                        }

                        #[cfg(feature = "bus")]
                        if let Some(ref daemon) = self.daemon {
                            if let Ok(editor_view) = daemon.router().load(Some("editor")) {
                                for inst_id in wm.active_instance_ids() {
                                    if inst_id.is_editor() {
                                        continue;
                                    }
                                    if let (Some(iw), Some((iphys, _))) =
                                        (wm.instance(inst_id), self.pie_runtimes.get(&inst_id))
                                    {
                                        let slug = inst_id.as_cli_slug();
                                        let view = PublishedWorldView::from_world_instance(
                                            slug.clone(),
                                            iw,
                                            iphys,
                                            &editor_view,
                                        );
                                        daemon.router().publish_instance(&slug, view);
                                    }
                                }
                            }
                        }
                    } else {
                        current_tick = rt.world.tick();
                        state_hash = rt.world.state_hash();
                        entity_count = rt.world.entity_count();
                    }
                }
            } else {
            let mut pie_guard = self
                .pie_manager
                .as_mut()
                .and_then(|wm| wm.pie_mut(focused_pie));
            let is_pie_step = pie_guard.is_some();
            if is_pie_step && !self.pie_runtimes.contains_key(&focused_pie) {
                let mut p = rt.physics.fork_for_pie();
                let mut bp = rt.blueprints.clone();
                if let Some(ref mut pw) = pie_guard {
                    if rt.physics.body_count() <= 50_000 {
                        p.rebuild_from_world(pw.world_mut());
                    }
                    bp.sync_from_world(pw.world_mut());
                }
                self.pie_runtimes.insert(focused_pie, (p, bp));
            }
            let (sim_world, sim_phys, sim_bp): (&mut World, &mut PhysicsWorld, &mut BlueprintVm) =
                match pie_guard {
                    Some(ref mut pw) => {
                        let (p, bp) = self
                            .pie_runtimes
                            .get_mut(&focused_pie)
                            .expect("inserted above");
                        p.gravity = Vec3::new(0.0, -gravity, 0.0);
                        (pw.world_mut(), p, bp)
                    }
                    None => (&mut rt.world, &mut rt.physics, &mut rt.blueprints),
                };

            // Stage 2: FixedSimPre (advance tick + controller->pawn input routing + KCC + locomotion)
            let t1 = Instant::now();
            current_tick = sim_world.advance_tick();
            if !is_pie_step {
                rt.clock.tick = current_tick;
            }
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
            let sdk_inp = sag_sdk::InputFrame {
                tick: current_tick as u32,
                action_bits,
                move_x_i8: (input.move_dir.x.clamp(-1.0, 1.0) * 127.0) as i8,
                move_z_i8: (input.move_dir.z.clamp(-1.0, 1.0) * 127.0) as i8,
                ..sag_sdk::InputFrame::default()
            };
            sim_world.route_controller_inputs(&[(0, sdk_inp)]);
            sim_world.step_kcc_pawns(dt, gravity);
            apply_player_input(sim_world, &rt.configs, input, dt);
            let (aim_yaw, aim_pitch) = self.focused_aim_yaw_pitch;
            if aim_yaw.abs() > 1e-6 || aim_pitch.abs() > 1e-6 {
                orient_pawn_and_viewmodel_to_aim(sim_world, aim_yaw, aim_pitch);
            }
            if self.has_combat_weapon {
                self.crossbow_fire_cd = (self.crossbow_fire_cd - dt).max(0.0);
                if self.crossbow_reload_cd > 0.0 {
                    self.crossbow_reload_cd = (self.crossbow_reload_cd - dt).max(0.0);
                    if self.crossbow_reload_cd <= 0.0 && self.crossbow_mag == 0 && self.crossbow_reserve > 0 {
                        let refill = self.crossbow_reserve.min(12);
                        self.crossbow_mag = refill;
                        self.crossbow_reserve -= refill;
                    }
                }
                if input.fire_pressed
                    && self.crossbow_fire_cd <= 0.0
                    && self.crossbow_reload_cd <= 0.0
                    && self.crossbow_mag > 0
                {
                    let fire_cd = rt
                        .configs
                        .get_f32("combat", "fire_cooldown_sec")
                        .unwrap_or(0.28)
                        .clamp(0.05, 4.0);
                    let bolt_speed = rt
                        .configs
                        .get_f32("combat", "bolt_speed")
                        .unwrap_or(62.0)
                        .clamp(8.0, 200.0);
                    let active_pawn = first_player_controlled_entity(sim_world);
                    let fwd = compute_aim_forward_det(sim_world, active_pawn, aim_yaw, aim_pitch);
                    let muzzle_pos = active_pawn
                        .and_then(|e| sim_world.get_local_transform(e))
                        .map(|t| t.position + Vec3::new(0.0, 1.38, 0.0) + fwd * 0.72)
                        .unwrap_or(Vec3::new(0.0, 1.4, -0.5));
                    spawn_crossbow_bolt_det(sim_world, muzzle_pos, fwd, bolt_speed);
                    self.crossbow_mag -= 1;
                    self.crossbow_fire_cd = fire_cd;
                    if self.crossbow_mag == 0 && self.crossbow_reserve > 0 {
                        self.crossbow_reload_cd = 0.85;
                    }
                }
            }
            let pre_us = t1.elapsed().as_micros() as u64;
            systems.push(self.profiler.record_system(
                "fixed_sim_pre",
                TickGroup::FixedSimPre,
                pre_us,
                500,
            ));

            // Stage 3: FixedSimBlueprints (auto-attach + deterministic BlueprintVm tick)
            let t2 = Instant::now();
            sync_blueprint_attachments(sim_world, sim_bp);
            let bp_events = sim_bp.tick_all(sim_world, sim_phys, &rt.configs, dt);
            bp_events_count = bp_events.len();
            dispatch_blueprint_audio_events(
                &bp_events,
                sim_world,
                &mut self.audio_router,
                if is_pie_step {
                    focused_pie.as_cli_slug()
                } else {
                    "default".to_string()
                },
                dt,
            );
            let bp_us = t2.elapsed().as_micros() as u64;
            systems.push(self.profiler.record_system(
                "fixed_sim_blueprints",
                TickGroup::FixedSimBlueprints,
                bp_us,
                2_000,
            ));

            // Stage 4: FixedSimPlugins (WASM sandbox in dev, static native v2/v1 in shipping-static)
            let t3 = Instant::now();
            #[cfg(feature = "wasm-plugins")]
            {
                let ran_plugins = {
                    let mut mgr = self.plugin_manager.lock();
                    if mgr.active_plugin_names().is_empty() {
                        false
                    } else {
                        let _reports = mgr.tick_all(
                            sim_world,
                            &rt.configs,
                            action_bits,
                            input.move_dir.to_array(),
                            dt,
                        );
                        true
                    }
                };
                if !ran_plugins {
                    apply_builtin_dash(sim_world, &rt.configs, input, dt);
                }
            }
            #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
            {
                if self.static_v2_plugins.is_empty()
                    && self.shipping_dylib_plugins.is_empty()
                    && self.static_plugins.is_empty()
                {
                    apply_builtin_dash(sim_world, &rt.configs, input, dt);
                } else {
                    run_static_v2_plugins(
                        &self.static_v2_plugins,
                        sim_world,
                        &rt.configs,
                        action_bits,
                        input.move_dir.to_array(),
                        dt,
                    );
                    run_shipping_dylib_plugins(
                        &self.shipping_dylib_plugins,
                        sim_world,
                        &rt.configs,
                        action_bits,
                        input.move_dir.to_array(),
                        dt,
                    );
                    run_static_plugins(
                        &mut self.static_plugins,
                        sim_world,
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
                apply_builtin_dash(sim_world, &rt.configs, input, dt);
            }
            let plugin_us = t3.elapsed().as_micros() as u64;
            systems.push(self.profiler.record_system(
                "fixed_sim_plugins",
                TickGroup::FixedSimPlugins,
                plugin_us,
                2_000,
            ));

            // Stage 5: FixedSimPhysics (Rapier3D step + kinematic non-body velocity integration + bolt impacts)
            let t4 = Instant::now();
            sim_phys.step(sim_world, dt);
            keep_player_capsules_upright(sim_world);
            integrate_non_physics_velocities(sim_world, self.job_pool, dt);
            snap_kinematic_creatures_to_terrain(sim_world, &rt.terrain, dt);
            let bolt_impacts = if self.has_combat_weapon {
                let bolt_dmg = rt
                    .configs
                    .get_f32("combat", "bolt_damage")
                    .unwrap_or(50.0)
                    .max(1.0);
                step_ballistic_bolts_and_destructibles(
                    sim_world,
                    sim_phys,
                    &rt.terrain,
                    bolt_dmg,
                    dt,
                )
            } else {
                Vec::new()
            };
            let phys_us = t4.elapsed().as_micros() as u64;
            systems.push(self.profiler.record_system(
                "fixed_sim_physics",
                TickGroup::FixedSimPhysics,
                phys_us,
                2_500,
            ));

            // Stage 6: HierarchySync (parallel depth-bucketed LocalTransform -> GlobalTransform)
            let t5 = Instant::now();
            sim_world.sync_hierarchy_with_pool(self.job_pool);
            let hier_us = t5.elapsed().as_micros() as u64;
            systems.push(self.profiler.record_system(
                "hierarchy_sync",
                TickGroup::HierarchySync,
                hier_us,
                1_500,
            ));

            // Stage 7: ReplicationAndObs (CoW snapshot commit + parallel LtHash state_hash + rolling perf digest)
            let t6 = Instant::now();
            state_hash = if commit_snapshot {
                sim_world.commit_snapshot().state_hash
            } else {
                sim_world.state_hash_with_pool(self.job_pool)
            };
            entity_count = sim_world.entity_count();
            let obs_us = t6.elapsed().as_micros() as u64;
            systems.push(self.profiler.record_system(
                "replication_and_obs",
                TickGroup::ReplicationAndObs,
                obs_us,
                500,
            ));

            // Stage 8 Extract: Step `TDD-007` Esoterica AnimGraph, Deterministic VFX, & Reactive Shipping HUD!
            let anim_params = AnimGraphParams {
                speed_norm: input.move_dir.length().clamp(0.0, 1.5),
                move_xy: glam::Vec2::new(input.move_dir.x, -input.move_dir.z),
                strafe_bank: input.move_dir.x.clamp(-1.0, 1.0),
                grounded: true,
                look_at_target_model: None,
                left_foot_ik_model: None,
                right_foot_ik_model: None,
            };
            if let Ok(pose) = self.pawn_anim_inst.step_and_evaluate(
                &self.pawn_anim_graph,
                &self.pawn_skeleton,
                &[],
                &[],
                &anim_params,
                dt,
                &mut self.anim_task_queue,
                &mut self.anim_pose_pool,
            ) {
                self.pawn_skin_palette.clear();
                self.pawn_skin_palette.push(GpuBoneMat3x4::IDENTITY);
                self.pawn_skin_palette.extend_from_slice(&pose.skin_matrices_3x4);
                append_wildlife_and_creature_skin_palettes(
                    sim_world,
                    (current_tick as f32) * dt,
                    &mut self.pawn_skin_palette,
                );
            }
            let active_pawn = first_player_controlled_entity(sim_world);
            self.hud_state.hitmarker_alpha = (self.hud_state.hitmarker_alpha - dt * 3.0).max(0.0);
            if self.hud_state.hitmarker_alpha <= 0.01 {
                self.hud_state.hitmarker_critical = false;
            }
            let audio_key = if is_pie_step {
                focused_pie.as_cli_slug()
            } else {
                "default".to_string()
            };
            if input.fire_pressed {
                let (aim_yaw, aim_pitch) = self.focused_aim_yaw_pitch;
                let fwd = compute_aim_forward_det(sim_world, active_pawn, aim_yaw, aim_pitch);
                let muzzle_pos = active_pawn
                    .and_then(|e| sim_world.get_local_transform(e))
                    .map(|t| t.position + Vec3::new(0.0, 1.38, 0.0) + fwd * 0.65)
                    .unwrap_or(Vec3::new(0.0, 1.4, -0.5));
                self.vfx_system.spawn_burst(
                    &VfxEmitterSpec::from_preset(VfxPreset::WeaponMuzzleFlash),
                    muzzle_pos,
                    fwd,
                );
                self.vfx_system.spawn_burst(
                    &VfxEmitterSpec::from_preset(VfxPreset::WeaponTracerRibbon),
                    muzzle_pos + fwd * 0.4,
                    fwd,
                );
                if !self.has_combat_weapon {
                    if let Some(hit) = sim_phys.raycast(muzzle_pos + fwd * 0.8, fwd, 120.0) {
                        self.vfx_system.spawn_burst(
                            &VfxEmitterSpec::from_preset(VfxPreset::WeaponImpactSparks),
                            hit.point,
                            hit.normal,
                        );
                        self.hud_state.hitmarker_alpha = 0.90;
                    }
                }
                let eff_key = if self.audio_router.backend_mut(&audio_key).is_some() {
                    audio_key.as_str()
                } else {
                    "default"
                };
                if let Some(b) = self.audio_router.backend_mut(eff_key) {
                    let _ = b.play_spatial(
                        None,
                        None,
                        SynthPreset::LaserZap,
                        SpatialVoiceParams {
                            position: muzzle_pos,
                            gain_db: -4.0,
                            pitch: 1.15,
                            max_distance_m: 45.0,
                            ..SpatialVoiceParams::default()
                        },
                    );
                }
            }
            for imp in &bolt_impacts {
                self.vfx_system.spawn_burst(
                    &VfxEmitterSpec::from_preset(VfxPreset::WeaponImpactSparks),
                    imp.point,
                    imp.normal,
                );
                if imp.hit_actor {
                    self.hud_state.hitmarker_alpha = 0.95;
                    self.hud_state.hitmarker_critical |= imp.defeated;
                    let eff_key = if self.audio_router.backend_mut(&audio_key).is_some() {
                        audio_key.as_str()
                    } else {
                        "default"
                    };
                    if let Some(b) = self.audio_router.backend_mut(eff_key) {
                        let _ = b.play_spatial(
                            None,
                            None,
                            SynthPreset::StoneThud,
                            SpatialVoiceParams {
                                position: imp.point,
                                gain_db: -3.0,
                                pitch: if imp.defeated { 0.88 } else { 1.18 },
                                max_distance_m: 50.0,
                                ..SpatialVoiceParams::default()
                            },
                        );
                    }
                }
            }
            let atmo = read_atmosphere_params(&rt.configs);
            self.vfx_system.step(
                dt,
                Vec3::new(
                    atmo.wind_dir_xz[0] * atmo.wind_speed * 0.5,
                    0.0,
                    atmo.wind_dir_xz[1] * atmo.wind_speed * 0.5,
                ),
            );
            let dash_cd = rt
                .configs
                .get_f32("dash", "cooldown")
                .unwrap_or(DEFAULT_DASH_COOLDOWN);
            sync_hud_state_extended(
                &mut self.hud_state,
                sim_world,
                &rt.configs,
                active_pawn,
                dash_cd,
                self.has_combat_weapon
                    .then_some((self.crossbow_mag, self.crossbow_reserve)),
            );

            #[cfg(feature = "bus")]
            if let Some(ref daemon) = self.daemon {
                if is_pie_step {
                    if let Ok(editor_view) = daemon.router().load(Some("editor")) {
                        let slug = focused_pie.as_cli_slug();
                        let view = PublishedWorldView::from_world_instance(
                            slug.clone(),
                            sim_world,
                            sim_phys,
                            &editor_view,
                        );
                        daemon.router().publish_instance(&slug, view);
                    }
                } else {
                    daemon.sync_published_editor(rt);
                }
            }
            }

            let arena_hwm = self
                .frame_arena
                .high_water_mark()
                .saturating_add(self.job_pool.worker_arena_high_water_bytes());
            let total_us = tick_start.elapsed().as_micros() as u64;
            rt.last_perf = FramePerfDigest {
                tick: current_tick,
                total_us,
                arena_high_water_bytes: arena_hwm,
                systems: systems.clone(),
            };
        }

        let arena_hwm = self
            .frame_arena
            .high_water_mark()
            .saturating_add(self.job_pool.worker_arena_high_water_bytes());
        let total_us = tick_start.elapsed().as_micros() as u64;
        TickReport {
            tick: current_tick,
            state_hash,
            perf: FramePerfDigest {
                tick: current_tick,
                total_us,
                arena_high_water_bytes: arena_hwm,
                systems,
            },
            entity_count,
            blueprint_events: bp_events_count,
            reloaded_configs,
            reloaded_assets,
        }
    }

    /// Exposes the latest evaluated pawn GPU bone skinning palette (`3x4` row-major matrices).
    #[allow(dead_code)]
    pub fn pawn_skin_palette(&self) -> &[GpuBoneMat3x4] {
        &self.pawn_skin_palette
    }

    /// Computes a lightweight O(tiles) revision signature over `TerrainWorld` (`0` heap allocs)
    /// so `ClusteredPhase3Engine` re-uploads clipmap heights & scattered Voxel-Nanite foliage only on change!
    #[allow(dead_code)]
    pub fn terrain_revision_signature(&self) -> u64 {
        let hash_tiles = |t: &TerrainWorld| -> u64 {
            let mut sig = (t.tile_count() as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((t.scatter_rules.len() as u64) << 24)
                ^ ((t.horizon_vista_cells.len() as u64) << 40);
            for (&[cx, cz], tile) in t.tiles() {
                let k = ((cx as i64 as u64) << 32) ^ (cz as u32 as u64);
                sig = sig.rotate_left(13) ^ k.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ tile.revision;
            }
            sig
        };
        #[cfg(feature = "bus")]
        {
            hash_tiles(&self.runtime.read().terrain)
        }
        #[cfg(not(feature = "bus"))]
        {
            hash_tiles(&self.runtime.terrain)
        }
    }

    /// Reads project atmosphere tuning (`configs/atmosphere.ron`) or default alpine/forest parameters.
    #[allow(dead_code)]
    pub fn atmosphere_params(&self) -> SceneAtmosphereParams {
        #[cfg(feature = "bus")]
        {
            read_atmosphere_params(&self.runtime.read().configs)
        }
        #[cfg(not(feature = "bus"))]
        {
            read_atmosphere_params(&self.runtime.configs)
        }
    }

    /// Borrows [`TerrainWorld`] mutably (to upload GPU heightgrids & scatter Voxel-Nanite foliage).
    #[allow(dead_code)]
    pub fn with_terrain_mut<R>(&mut self, f: impl FnOnce(&mut TerrainWorld) -> R) -> R {
        #[cfg(feature = "bus")]
        {
            let mut rt = self.runtime.write();
            f(&mut rt.terrain)
        }
        #[cfg(not(feature = "bus"))]
        {
            f(&mut self.runtime.terrain)
        }
    }

    /// Exposes the deterministic [`VfxSystem`] (`TDD-007`).
    #[allow(dead_code)]
    pub fn vfx_system(&self) -> &VfxSystem {
        &self.vfx_system
    }

    #[allow(dead_code)]
    pub fn vfx_system_mut(&mut self) -> &mut VfxSystem {
        &mut self.vfx_system
    }

    /// Exposes `256m` [`WorldCellStreamer`] & [`AsyncWorldCellLoader`] (`TDD-004` / `TDD-005`).
    #[allow(dead_code)]
    pub fn cell_streaming_parts(&mut self) -> (&mut WorldCellStreamer, &mut AsyncWorldCellLoader) {
        (&mut self.cell_streamer, &mut self.cell_loader)
    }

    /// Builds post-tonemap sRGB [`UiPrimitiveGpu`] HUD primitives for the given viewport (`shipping-static` ready!).
    #[allow(dead_code)]
    pub fn build_shipping_hud_primitives(
        &self,
        width_px: f32,
        height_px: f32,
        dpi_scale: f32,
        camera_view_proj: glam::Mat4,
    ) -> Vec<UiPrimitiveGpu> {
        build_hud_primitives(
            &self.hud_manifest,
            &self.hud_state,
            width_px,
            height_px,
            dpi_scale,
            camera_view_proj,
        )
    }

    /// Returns the live runtime [`HudTelemetryState`].
    #[inline]
    pub fn hud_telemetry_state(&self) -> &HudTelemetryState {
        &self.hud_state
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
            let mut names: Vec<String> = self
                .static_v2_plugins
                .iter()
                .map(|p| p.manifest.plugin_name.clone())
                .chain(
                    self.shipping_dylib_plugins
                        .iter()
                        .map(|p| p.manifest.plugin_name.clone()),
                )
                .chain(self.static_plugins.iter().map(|p| p.name().to_string()))
                .collect();
            names.sort();
            names.dedup();
            names
        }
        #[cfg(all(not(feature = "wasm-plugins"), not(feature = "shipping-static")))]
        {
            Vec::new()
        }
    }

    /// Returns `true` when the loaded project's `GameModeRules::mode_id` selects a first-person camera (`*fps*`).
    #[allow(dead_code)]
    pub fn is_first_person_mode(&self) -> bool {
        let check_world = |w: &World| -> bool {
            w.game_mode_rules().is_some_and(|gm| {
                let low = gm.mode_id.to_ascii_lowercase();
                low.contains("fps") || low.contains("first_person")
            })
        };
        #[cfg(feature = "bus")]
        {
            check_world(&self.runtime.read().world)
        }
        #[cfg(not(feature = "bus"))]
        {
            check_world(&self.runtime.world)
        }
    }

    /// Returns the raw `EntityId(u64)` of the primary local possessed `Pawn` / `PlayerControlled` entity.
    #[cfg(feature = "render")]
    pub fn local_player_entity_raw(&self) -> Option<u64> {
        if self.is_pie_active() {
            if let Some(raw) = self.player_entity_raw_for_instance(self.focused_pie_instance) {
                return Some(raw);
            }
        }
        #[cfg(feature = "bus")]
        let rt_guard = self.runtime.read();
        #[cfg(feature = "bus")]
        let fallback_world = &rt_guard.world;
        #[cfg(not(feature = "bus"))]
        let fallback_world = &self.runtime.world;

        let world = self
            .pie_manager
            .as_ref()
            .and_then(|wm| wm.instance(self.focused_pie_instance))
            .unwrap_or(fallback_world);
        first_player_controlled_entity(world).map(EntityId::raw)
    }

    /// Returns the raw `EntityId(u64)` of the player pawn in `inst_id`.
    #[cfg(feature = "render")]
    pub fn player_entity_raw_for_instance(&self, inst_id: WorldInstanceId) -> Option<u64> {
        let wm = self.pie_manager.as_ref()?;
        let world = wm.instance(inst_id)?;
        #[cfg(feature = "net")]
        if let Some(ref cluster) = self.pie_net_cluster {
            if let Some(pawn_eid) = cluster.possessed_pawn_for_instance(inst_id, wm) {
                return Some(pawn_eid.raw());
            }
        }
        let target_idx = match inst_id {
            WorldInstanceId::PieClient(idx) => Some(idx),
            _ => None,
        };
        let mut fallback: Option<EntityId> = None;
        for eid in world.entities_with_component(COMP_ID_PAWN) {
            if let Some(pawn) = world.get_pawn(eid) {
                if !pawn.controller.is_invalid() {
                    if let Some(want_idx) = target_idx {
                        if world
                            .get_player_controller(pawn.controller)
                            .is_some_and(|pc| pc.player_index == want_idx)
                        {
                            return Some(eid.raw());
                        }
                    } else {
                        return Some(eid.raw());
                    }
                }
            }
            if fallback.is_none() {
                fallback = Some(eid);
            }
        }
        fallback
            .or_else(|| first_player_controlled_entity(world))
            .map(EntityId::raw)
    }

    /// Returns `(remaining_cd, configured_cooldown)` for the primary `PlayerControlled` entity,
    /// enabling a live Playtest HUD dash readiness / cooldown indicator.
    #[allow(dead_code)]
    pub fn player_dash_cooldown_status(&self) -> Option<(f32, f32)> {
        #[cfg(feature = "bus")]
        let rt_guard = self.runtime.read();
        #[cfg(feature = "bus")]
        let (fallback_world, configs) = (&rt_guard.world, &rt_guard.configs);
        #[cfg(not(feature = "bus"))]
        let (fallback_world, configs) = (&self.runtime.world, &self.runtime.configs);

        let world = self
            .pie_manager
            .as_ref()
            .and_then(|wm| wm.instance(self.focused_pie_instance))
            .unwrap_or(fallback_world);

        #[cfg(feature = "net")]
        if let (Some(ref cluster), Some(ref wm)) = (&self.pie_net_cluster, &self.pie_manager) {
            if let Some(pawn_eid) = cluster.possessed_pawn_for_instance(self.focused_pie_instance, wm)
            {
                if let Some(ds) = world.get_dash_state(pawn_eid) {
                    let params = resolve_entity_dash_config(world, pawn_eid, configs);
                    return Some((ds.remaining_cd.max(0.0), params.cooldown));
                }
            }
        }

        let mut best: Option<(EntityId, f32)> = None;
        for arch in world.archetypes() {
            if !arch.has_component(COMP_ID_PLAYER_CONTROLLED)
                || !arch.has_component(COMP_ID_DASH_STATE)
            {
                continue;
            }
            let Some(col_dash) = arch.column_layout(COMP_BIT_DASH_STATE) else {
                continue;
            };
            for chunk in arch.chunks() {
                if chunk.is_empty() {
                    continue;
                }
                let dashes = chunk.column_slice::<DashState>(col_dash);
                for (i, &eid) in chunk.entities.iter().enumerate() {
                    if best.is_none_or(|(b_id, _)| eid < b_id) {
                        best = Some((eid, dashes[i].remaining_cd));
                    }
                }
            }
        }
        best.map(|(eid, rem)| {
            let params = resolve_entity_dash_config(world, eid, configs);
            (rem.max(0.0), params.cooldown)
        })
    }

    /// Returns the primary possessed `Pawn` or `PlayerControlled` entity's world position and yaw (radians).
    #[cfg(feature = "render")]
    pub fn player_pose(&self) -> Option<(Vec3, f32)> {
        #[cfg(feature = "bus")]
        let rt_guard = self.runtime.read();
        #[cfg(feature = "bus")]
        let fallback_world = &rt_guard.world;
        #[cfg(not(feature = "bus"))]
        let fallback_world = &self.runtime.world;

        if self.is_pie_active() {
            if let Some(pose) = self.player_pose_for_instance(self.focused_pie_instance) {
                return Some(pose);
            }
        }

        let world = self
            .pie_manager
            .as_ref()
            .and_then(|wm| wm.instance(self.focused_pie_instance))
            .unwrap_or(fallback_world);

        let mut best: Option<(EntityId, LocalTransform)> = None;
        for arch in world.archetypes() {
            let is_pawn_or_pc = arch.has_component(COMP_ID_PAWN)
                || arch.has_component(COMP_ID_PLAYER_CONTROLLED);
            if !is_pawn_or_pc || !arch.has_component(COMP_ID_LOCAL_TRANSFORM) {
                continue;
            }
            let Some(col_lt) = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM) else {
                continue;
            };
            let col_pawn = arch.column_layout(COMP_BIT_PAWN);
            for chunk in arch.chunks() {
                if chunk.is_empty() {
                    continue;
                }
                let lts = chunk.column_slice::<LocalTransform>(col_lt);
                let pawns = col_pawn.map(|c| chunk.column_slice::<Pawn>(c));
                for (i, &eid) in chunk.entities.iter().enumerate() {
                    if let Some(ps) = pawns {
                        if ps[i].controller != EntityId::INVALID {
                            return Some({
                                let [yaw_deg, _, _] =
                                    sag_kernel::math::quat_to_euler_yxz_deg(lts[i].rotation.to_array());
                                (lts[i].position, yaw_deg.to_radians())
                            });
                        }
                    }
                    if best.is_none_or(|(b_id, _)| eid < b_id) {
                        best = Some((eid, lts[i]));
                    }
                }
            }
        }
        best.map(|(_, tf)| {
            let [yaw_deg, _, _] = sag_kernel::math::quat_to_euler_yxz_deg(tf.rotation.to_array());
            (tf.position, yaw_deg.to_radians())
        })
    }

    /// Returns active secondary PIE client world instances (`PieClient(1..N)`).
    pub fn secondary_pie_client_instances(&self) -> Vec<(u8, WorldInstanceId)> {
        let Some(ref wm) = self.pie_manager else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for p in 1..4u8 {
            let id = WorldInstanceId::PieClient(p);
            if wm.instance(id).is_some() {
                out.push((p, id));
            }
        }
        out
    }

    /// Returns the active PIE player count (`1` when PIE is inactive).
    pub fn active_pie_player_count(&self) -> u8 {
        self.pie_config.as_ref().map_or(1, |c| c.player_count.max(1))
    }

    #[cfg(feature = "net")]
    pub fn net_telemetry(&self) -> Option<sag_net::TopologyTelemetry> {
        self.pie_net_cluster.as_ref().map(|c| c.telemetry())
    }

    #[cfg(feature = "net")]
    pub fn mesh_inspector_snapshot(&self) -> Option<sag_net::MeshZoneInspectorSnapshot> {
        self.pie_net_cluster.as_ref().and_then(|c| c.mesh_inspector())
    }

    /// Returns the player pose inside a specific `WorldInstanceId` (used by secondary PIE viewports).
    pub fn player_pose_for_instance(&self, inst_id: WorldInstanceId) -> Option<(Vec3, f32)> {
        let wm = self.pie_manager.as_ref()?;
        let world = wm.instance(inst_id)?;
        #[cfg(feature = "net")]
        if let Some(ref cluster) = self.pie_net_cluster {
            if let Some(pawn_eid) = cluster.possessed_pawn_for_instance(inst_id, wm) {
                if let Some(lt) = world.get_local_transform(pawn_eid).copied() {
                    let [yaw_deg, _, _] =
                        sag_kernel::math::quat_to_euler_yxz_deg(lt.rotation.to_array());
                    return Some((lt.position, yaw_deg.to_radians()));
                }
            }
        }
        let target_idx = match inst_id {
            WorldInstanceId::PieClient(idx) => Some(idx),
            _ => None,
        };
        let mut fallback: Option<LocalTransform> = None;
        for eid in world.entities_with_component(COMP_ID_PAWN) {
            let Some(lt) = world.get_local_transform(eid).copied() else {
                continue;
            };
            if let Some(pawn) = world.get_pawn(eid) {
                if !pawn.controller.is_invalid() {
                    if let Some(want_idx) = target_idx {
                        if world
                            .get_player_controller(pawn.controller)
                            .is_some_and(|pc| pc.player_index == want_idx)
                        {
                            let [yaw_deg, _, _] =
                                sag_kernel::math::quat_to_euler_yxz_deg(lt.rotation.to_array());
                            return Some((lt.position, yaw_deg.to_radians()));
                        }
                    } else {
                        let [yaw_deg, _, _] =
                            sag_kernel::math::quat_to_euler_yxz_deg(lt.rotation.to_array());
                        return Some((lt.position, yaw_deg.to_radians()));
                    }
                }
            }
            if fallback.is_none() {
                fallback = Some(lt);
            }
        }
        fallback.map(|lt| {
            let [yaw_deg, _, _] = sag_kernel::math::quat_to_euler_yxz_deg(lt.rotation.to_array());
            (lt.position, yaw_deg.to_radians())
        })
    }

    /// Returns Player 0's primary PIE `WorldInstanceId` (`PieStandalone`, `PieClient(0)`, or `PieServer` in `ListenServer`).
    pub fn primary_pie_instance(&self) -> Option<WorldInstanceId> {
        let wm = self.pie_manager.as_ref()?;
        [
            WorldInstanceId::PieStandalone,
            WorldInstanceId::PieClient(0),
            WorldInstanceId::PieServer,
        ]
        .into_iter()
        .find(|&cand| wm.instance(cand).is_some())
    }

    /// Extracts a `RenderFrameInput` for a specific PIE `WorldInstanceId` (`SurfaceId(1..N)`).
    #[cfg(feature = "render")]
    pub fn extract_render_frame_for_instance(
        &mut self,
        inst_id: WorldInstanceId,
        camera: CameraUniformData,
    ) -> RenderFrameInput {
        #[cfg(feature = "bus")]
        let mut rt_guard = self.runtime.write();
        #[cfg(feature = "bus")]
        let rt = &mut *rt_guard;
        #[cfg(not(feature = "bus"))]
        let rt = &mut self.runtime;

        let world_ref: &World = self
            .pie_manager
            .as_ref()
            .and_then(|wm| wm.instance(inst_id))
            .unwrap_or(&rt.world);

        build_render_frame_from_world_with_configs(
            world_ref,
            &mut rt.assets,
            Some(&rt.configs),
            camera,
            false,
            Vec::new(),
            |_| sag_render::HIGHLIGHT_NONE,
        )
    }

    /// Extracts a `RenderFrameInput` from the primary PIE world (`SurfaceId(0)`), a CoW scrubbed tick snapshot,
    /// or the live `EditorAuthored` world.
    #[cfg(feature = "render")]
    pub fn extract_render_frame(
        &mut self,
        camera: CameraUniformData,
        show_wireframes: bool,
        volumes: Vec<VolumeOverlayBox>,
        scrub_tick: Option<u64>,
        highlight_fn: impl Fn(EntityId) -> u32,
    ) -> RenderFrameInput {
        let primary_inst = self
            .primary_pie_instance()
            .unwrap_or(self.focused_pie_instance);

        #[cfg(feature = "bus")]
        let mut rt_guard = self.runtime.write();
        #[cfg(feature = "bus")]
        let rt = &mut *rt_guard;
        #[cfg(not(feature = "bus"))]
        let rt = &mut self.runtime;

        let scrubbed = scrub_tick.and_then(|t| rt.world.fork_from_tick(t).ok());
        let world_ref: &World = if let Some(ref s) = scrubbed {
            s
        } else if let Some(pie_w) = self
            .pie_manager
            .as_ref()
            .and_then(|wm| wm.instance(primary_inst))
        {
            pie_w
        } else {
            &rt.world
        };

        build_render_frame_from_world_with_configs(
            world_ref,
            &mut rt.assets,
            Some(&rt.configs),
            camera,
            show_wireframes,
            volumes,
            highlight_fn,
        )
    }

    /// Borrows the live `AssetRegistry` mutably inside a closure for GPU texture/terrain cooking.
    #[cfg(feature = "render")]
    pub fn with_assets_mut<R>(&mut self, f: impl FnOnce(&mut AssetRegistry) -> R) -> R {
        #[cfg(feature = "bus")]
        {
            let mut rt = self.runtime.write();
            f(&mut rt.assets)
        }
        #[cfg(not(feature = "bus"))]
        {
            f(&mut self.runtime.assets)
        }
    }

    /// Renders multi-pass vision captures (`rgb` via full Phase 3 `ClusteredPhase3Engine` + `depth`/`semantic_id`/`navmesh`).
    #[cfg(feature = "render")]
    pub fn capture_phase3_vision_passes(
        &mut self,
        req: &VisionCaptureRequest,
        camera_spec: Option<&str>,
        volume_key: Option<&str>,
        include_hud: bool,
        out_dir: &Path,
    ) -> Result<VisionCaptureResult, AppError> {
        #[cfg(feature = "bus")]
        let mut rt_guard = self.runtime.write();
        #[cfg(feature = "bus")]
        let rt = &mut *rt_guard;
        #[cfg(not(feature = "bus"))]
        let rt = &mut self.runtime;

        let camera = if let Some(spec) = camera_spec.filter(|s| !s.trim().is_empty()) {
            parse_capture_camera_spec(spec).unwrap_or_default()
        } else {
            #[cfg(feature = "bus")]
            {
                if let Some(vk) = volume_key.filter(|s| !s.trim().is_empty()) {
                    let alt_key = format!("vol/{vk}");
                    if let Some(vol) = rt.volumes.get(vk).or_else(|| rt.volumes.get(&alt_key)) {
                        let (mn, mx) = vol.shape.aabb();
                        let center = (mn + mx) * 0.5;
                        let ext = (mx - mn).max(Vec3::splat(2.0));
                        CameraUniformData {
                            position: center
                                + Vec3::new(0.0, ext.y.max(4.0) * 1.1, ext.length().max(8.0) * 1.1),
                            target: center,
                            up: Vec3::Y,
                            ..CameraUniformData::default()
                        }
                    } else {
                        CameraUniformData::default()
                    }
                } else {
                    CameraUniformData::default()
                }
            }
            #[cfg(not(feature = "bus"))]
            {
                let _ = volume_key;
                CameraUniformData::default()
            }
        };

        #[cfg(feature = "bus")]
        let vol_boxes: Vec<VolumeOverlayBox> = rt
            .volumes
            .values()
            .map(|v| {
                let (mn, mx) = v.shape.aabb();
                VolumeOverlayBox {
                    volume_id: v.id.clone(),
                    center: (mn + mx) * 0.5,
                    half_extents: (mx - mn) * 0.5,
                    color: [0.25, 0.80, 1.0, 0.85],
                    selected: false,
                }
            })
            .collect();
        #[cfg(not(feature = "bus"))]
        let vol_boxes: Vec<VolumeOverlayBox> = Vec::new();

        let want_wire = req.passes.contains(&VisionPassKind::NavmeshWireframe);
        let hud_opt = include_hud.then_some((&self.hud_manifest, &self.hud_state));
        capture_phase3_vision_passes_from_parts(
            req,
            &rt.world,
            &mut rt.terrain,
            &mut rt.assets,
            &rt.configs,
            hud_opt,
            Some(self.vfx_system.gpu_particles()),
            Some(&self.pawn_skin_palette),
            camera,
            want_wire,
            vol_boxes,
            out_dir,
        )
        .map_err(|e| AppError::Message(e.to_string()))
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
                use sag_render::{VisionCaptureRequest, VisionPassKind};
                let width = params
                    .get("width")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(640) as u32;
                let height = params
                    .get("height")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(360) as u32;

                let mut passes = Vec::new();
                if let Some(arr) = params.get("passes").and_then(|v| v.as_array()) {
                    for p in arr.iter().filter_map(|x| x.as_str()) {
                        let kind = match p.trim().to_ascii_lowercase().as_str() {
                            "rgb" | "color" => Some(VisionPassKind::Rgb),
                            "depth" => Some(VisionPassKind::Depth),
                            "semantic_id" | "seg" | "segmentation" | "id" => {
                                Some(VisionPassKind::SemanticId)
                            }
                            "navmesh" | "navmesh_wireframe" | "wireframe" => {
                                Some(VisionPassKind::NavmeshWireframe)
                            }
                            _ => None,
                        };
                        if let Some(k) = kind {
                            if !passes.contains(&k) {
                                passes.push(k);
                            }
                        }
                    }
                }
                if passes.is_empty() {
                    passes = vec![
                        VisionPassKind::Rgb,
                        VisionPassKind::Depth,
                        VisionPassKind::SemanticId,
                        VisionPassKind::NavmeshWireframe,
                    ];
                }

                let req = VisionCaptureRequest {
                    width: width.clamp(64, 2048),
                    height: height.clamp(64, 2048),
                    passes,
                };

                let camera = if let Some(cam_str) = params
                    .get("camera")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    parse_capture_camera_spec(cam_str).unwrap_or_default()
                } else if let Some(vol_key) = params
                    .get("volume")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    let alt_key = format!("vol/{vol_key}");
                    if let Some(vol) = runtime
                        .volumes
                        .get(vol_key)
                        .or_else(|| runtime.volumes.get(&alt_key))
                    {
                        let (mn, mx) = vol.shape.aabb();
                        let center = (mn + mx) * 0.5;
                        let ext = (mx - mn).max(Vec3::splat(2.0));
                        CameraUniformData {
                            position: center
                                + Vec3::new(0.0, ext.y.max(4.0) * 1.1, ext.length().max(8.0) * 1.1),
                            target: center,
                            up: Vec3::Y,
                            ..CameraUniformData::default()
                        }
                    } else {
                        CameraUniformData::default()
                    }
                } else {
                    CameraUniformData::default()
                };

                let out_dir = if let Some(dir_str) = params
                    .get("out_dir")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    let p = Path::new(dir_str);
                    if p.is_absolute() {
                        p.to_path_buf()
                    } else {
                        runtime.project_root.join(p)
                    }
                } else {
                    runtime
                        .project_root
                        .join(".sag_cache")
                        .join("captures")
                        .join(format!("tick_{}", runtime.world.tick()))
                };

                let vol_boxes: Vec<VolumeOverlayBox> = runtime
                    .volumes
                    .values()
                    .map(|v| {
                        let (mn, mx) = v.shape.aabb();
                        VolumeOverlayBox {
                            volume_id: v.id.clone(),
                            center: (mn + mx) * 0.5,
                            half_extents: (mx - mn) * 0.5,
                            color: [0.25, 0.80, 1.0, 0.85],
                            selected: false,
                        }
                    })
                    .collect();

                let want_wire = req.passes.contains(&VisionPassKind::NavmeshWireframe);
                let include_hud = params
                    .get("hud")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let hud_manifest_tmp;
                let mut hud_state_tmp = HudTelemetryState::default();
                let hud_opt = if include_hud {
                    hud_manifest_tmp = discover_project_hud_manifest(&runtime.project_root);
                    let active_pawn = first_player_controlled_entity(&runtime.world);
                    let has_weapon = runtime.configs.get_doc("combat").is_some();
                    sync_hud_state_extended(
                        &mut hud_state_tmp,
                        &runtime.world,
                        &runtime.configs,
                        active_pawn,
                        DEFAULT_DASH_COOLDOWN,
                        has_weapon.then_some((12, 72)),
                    );
                    Some((&hud_manifest_tmp, &hud_state_tmp))
                } else {
                    None
                };
                let use_shm = params
                    .get("shm")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                match capture_phase3_vision_passes_from_parts(
                    &req,
                    &runtime.world,
                    &mut runtime.terrain,
                    &mut runtime.assets,
                    &runtime.configs,
                    hud_opt,
                    None,
                    None,
                    camera,
                    want_wire,
                    vol_boxes,
                    &out_dir,
                ) {
                    Ok(res) => {
                        let mut val = serde_json::to_value(&res).unwrap_or_default();
                        if use_shm {
                            let mut shm_map = serde_json::Map::new();
                            for (key, file_path) in &res.files {
                                if let Ok(bytes) = std::fs::read(file_path) {
                                    if let Ok(desc) = runtime.shm.write_payload(&bytes) {
                                        if let Ok(dv) = serde_json::to_value(desc) {
                                            shm_map.insert(key.clone(), dv);
                                        }
                                    }
                                }
                            }
                            if let Some(obj) = val.as_object_mut() {
                                obj.insert(
                                    "shm_descriptors".to_string(),
                                    serde_json::Value::Object(shm_map),
                                );
                            }
                        }
                        Some(Ok(val))
                    }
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

#[inline]
fn normalize_vec3_det(v: Vec3) -> Option<Vec3> {
    sag_kernel::math::vec3_normalize_det(v.to_array()).map(Vec3::from_array)
}

/// Applies WASD horizontal steering and Space jump to `PlayerControlled` entities
/// directly over SoA columns using pure-Rust `sag_kernel::math` (`libm`) transcendentals.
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
    let wish_opt = (horizontal_input.length_squared() > 1e-4)
        .then(|| normalize_vec3_det(horizontal_input))
        .flatten();
    let has_move = wish_opt.is_some();
    let wish_dir = wish_opt.unwrap_or(Vec3::ZERO);
    let wish_rot = if has_move {
        let yaw = sag_kernel::math::atan2_f32(wish_dir.x, wish_dir.z);
        Quat::from_array(sag_kernel::math::quat_from_axis_angle_det(
            [0.0, 1.0, 0.0],
            yaw,
        ))
    } else {
        Quat::IDENTITY
    };
    let jump_vy = sag_kernel::math::sqrt_f32(2.0 * gravity * jump_height.max(0.1));
    let tick = world.tick();

    for arch in world.archetypes_mut() {
        if !arch.has_component(COMP_ID_PLAYER_CONTROLLED) {
            continue;
        }
        let Some(&col_pc) = arch.column_layout(COMP_BIT_PLAYER_CONTROLLED) else {
            continue;
        };
        let col_dash = arch.column_layout(COMP_BIT_DASH_STATE).copied();
        let col_vel = arch.column_layout(COMP_BIT_VELOCITY).copied();
        let col_lt = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM).copied();

        for chunk in arch.chunks_mut() {
            let len = chunk.len as usize;
            if len == 0 {
                continue;
            }
            if let Some(c_vel) = col_vel {
                chunk.mark_column_written(&c_vel, tick);
            }
            if has_move {
                if let Some(c_lt) = col_lt {
                    chunk.mark_column_written(&c_lt, tick);
                }
            }

            if col_vel.is_some() || (has_move && col_lt.is_some()) {
                let bytes = chunk.page.make_mut_bytes();
                unsafe {
                    let pcs = std::slice::from_raw_parts(
                        bytes.as_ptr().add(col_pc.byte_offset) as *const PlayerControlled,
                        len,
                    );
                    let dashes = col_dash.map(|c_d| {
                        std::slice::from_raw_parts(
                            bytes.as_ptr().add(c_d.byte_offset) as *const DashState,
                            len,
                        )
                    });
                    if let Some(c_vel) = col_vel {
                        let vels = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(c_vel.byte_offset) as *mut Velocity,
                            len,
                        );
                        for i in 0..len {
                            let pc = pcs[i];
                            let dash_active =
                                dashes.is_some_and(|ds| ds[i].active_timer > 0.0);
                            if !dash_active {
                                let mut horiz = Vec3::new(vels[i].linear.x, 0.0, vels[i].linear.z);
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
                                    } else if let Some(dir) = normalize_vec3_det(delta) {
                                        horiz += dir * max_step;
                                    }
                                } else if pc.grounded {
                                    let damping = (1.0 - ground_friction * dt).clamp(0.0, 1.0);
                                    horiz *= damping;
                                    if horiz.length_squared() < 1e-4 {
                                        horiz = Vec3::ZERO;
                                    }
                                }
                                vels[i].linear.x = horiz.x;
                                vels[i].linear.z = horiz.z;
                            }
                            if input.jump_pressed && pc.grounded {
                                vels[i].linear.y = jump_vy;
                            }
                            vels[i].angular = Vec3::ZERO;
                        }
                    }

                    if has_move {
                        if let Some(c_lt) = col_lt {
                            let lts = std::slice::from_raw_parts_mut(
                                bytes.as_mut_ptr().add(c_lt.byte_offset) as *mut LocalTransform,
                                len,
                            );
                            for lt in lts {
                                lt.rotation = wish_rot;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Prevents dynamic player capsules from tipping over after Rapier contact responses
/// using deterministic `sag_kernel::math` (`libm`) `EulerRot::YXZ` extraction.
fn keep_player_capsules_upright(world: &mut World) {
    let tick = world.tick();
    for arch in world.archetypes_mut() {
        if !arch.has_component(COMP_ID_PLAYER_CONTROLLED) {
            continue;
        }
        let col_lt = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM).copied();
        let col_vel = arch.column_layout(COMP_BIT_VELOCITY).copied();
        if col_lt.is_none() && col_vel.is_none() {
            continue;
        }
        for chunk in arch.chunks_mut() {
            if chunk.is_empty() {
                continue;
            }
            if let Some(c_lt) = col_lt {
                let lts = chunk.column_slice_mut::<LocalTransform>(&c_lt, tick);
                for tf in lts {
                    let [yaw_deg, _, _] =
                        sag_kernel::math::quat_to_euler_yxz_deg(tf.rotation.to_array());
                    tf.rotation = Quat::from_array(sag_kernel::math::quat_from_euler_yxz_deg([
                        yaw_deg, 0.0, 0.0,
                    ]));
                }
            }
            if let Some(c_vel) = col_vel {
                let vels = chunk.column_slice_mut::<Velocity>(&c_vel, tick);
                for vel in vels {
                    vel.angular = Vec3::ZERO;
                }
            }
        }
    }
}

/// Integrates velocities for kinematic/projectile entities that do not carry a dynamic `PhysicsBody`
/// across contiguous SoA chunks (parallelized via `pool` on multi-chunk archetypes).
fn integrate_non_physics_velocities(world: &mut World, pool: &JobPool, dt: f32) {
    let tick = world.tick();
    for arch in world.archetypes_mut() {
        if !arch.has_component(COMP_ID_LOCAL_TRANSFORM)
            || !arch.has_component(COMP_ID_VELOCITY)
            || arch.has_component(COMP_ID_PAWN)
        {
            continue;
        }
        let Some(&col_lt) = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM) else {
            continue;
        };
        let Some(&col_vel) = arch.column_layout(COMP_BIT_VELOCITY) else {
            continue;
        };
        let col_pb = arch.column_layout(COMP_BIT_PHYSICS_BODY).copied();
        let col_wp = arch.column_layout(COMP_BIT_WORLD_POS).copied();

        pool.par_chunks_mut(
            arch.chunks_mut(),
            8,
            |_worker, _start, sub_chunks: &mut [ArchetypeChunk]| {
                for chunk in sub_chunks {
                    let len = chunk.len as usize;
                    if len == 0 {
                        continue;
                    }
                    let any_moving = {
                        let vels = chunk.column_slice::<Velocity>(&col_vel);
                        if let Some(c_pb) = col_pb {
                            let pbs = chunk.column_slice::<PhysicsBody>(&c_pb);
                            (0..len).any(|i| {
                                pbs[i].kind != BodyKind::Dynamic
                                    && vels[i].linear.length_squared() > 1e-10
                            })
                        } else {
                            vels.iter().any(|v| v.linear.length_squared() > 1e-10)
                        }
                    };
                    if !any_moving {
                        continue;
                    }

                    chunk.mark_column_written(&col_lt, tick);
                    if let Some(c_wp) = col_wp {
                        chunk.mark_column_written(&c_wp, tick);
                    }
                    let bytes = chunk.page.make_mut_bytes();
                    unsafe {
                        let lts = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(col_lt.byte_offset) as *mut LocalTransform,
                            len,
                        );
                        let vels = std::slice::from_raw_parts(
                            bytes.as_ptr().add(col_vel.byte_offset) as *const Velocity,
                            len,
                        );
                        let pbs_opt = col_pb.map(|c_pb| {
                            std::slice::from_raw_parts(
                                bytes.as_ptr().add(c_pb.byte_offset) as *const PhysicsBody,
                                len,
                            )
                        });
                        if let Some(pbs) = pbs_opt {
                            for i in 0..len {
                                if pbs[i].kind != BodyKind::Dynamic
                                    && vels[i].linear.length_squared() > 1e-10
                                {
                                    lts[i].position += vels[i].linear * dt;
                                }
                            }
                        } else {
                            for i in 0..len {
                                if vels[i].linear.length_squared() > 1e-10 {
                                    lts[i].position += vels[i].linear * dt;
                                }
                            }
                        }

                        if let Some(c_wp) = col_wp {
                            let wps = std::slice::from_raw_parts_mut(
                                bytes.as_mut_ptr().add(c_wp.byte_offset) as *mut WorldPos,
                                len,
                            );
                            if let Some(pbs) = pbs_opt {
                                for i in 0..len {
                                    if pbs[i].kind != BodyKind::Dynamic
                                        && vels[i].linear.length_squared() > 1e-10
                                    {
                                        wps[i] = wps[i].translate(vels[i].linear * dt);
                                    }
                                }
                            } else {
                                for i in 0..len {
                                    if vels[i].linear.length_squared() > 1e-10 {
                                        wps[i] = wps[i].translate(vels[i].linear * dt);
                                    }
                                }
                            }
                        }
                    }
                }
            },
        );
    }
}

fn dispatch_blueprint_audio_events(
    events: &[BpEvent],
    world: &World,
    audio_router: &mut MultiPieAudioFocusRouter,
    instance_key: String,
    dt: f32,
) {
    if let Some(backend) = audio_router.backend_mut(&instance_key) {
        for ev in events {
            if ev.kind == "PlayAudio" || ev.kind == "PlayOwnedAudio" {
                let pos = world
                    .get_local_transform(ev.source)
                    .map(|t| t.position)
                    .unwrap_or(Vec3::ZERO);
                let synth = if ev.detail.contains("fire") || ev.detail.contains("laser") {
                    SynthPreset::LaserZap
                } else if ev.detail.contains("dash") {
                    SynthPreset::DashWhoosh
                } else if ev.detail.contains("portal") || ev.detail.contains("hum") {
                    SynthPreset::PortalHum
                } else {
                    SynthPreset::StoneThud
                };
                let _ = backend.play_spatial(
                    None,
                    None,
                    synth,
                    SpatialVoiceParams {
                        position: pos,
                        ..SpatialVoiceParams::default()
                    },
                );
            }
        }
        backend.step_virtual_clock(dt);
    }
}

/// Ensures any entity whose `SemanticMeta` declares a known `blueprint_id` is attached to `BlueprintVm`
/// by scanning only `COMP_ID_SEMANTIC_META` chunks (zero full-world `world.entities()` allocations!).
fn sync_blueprint_attachments(world: &World, blueprints: &mut BlueprintVm) {
    if blueprints.synced_timeline_epoch() != 0
        && blueprints.synced_timeline_epoch() != world.timeline_epoch()
    {
        blueprints.sync_from_world(world);
    }

    let mut to_attach: Vec<(EntityId, String)> = Vec::new();
    for arch in world.archetypes() {
        if !arch.has_component(COMP_ID_SEMANTIC_META) {
            continue;
        }
        for chunk in arch.chunks() {
            let Some(ref sems) = chunk.semantic else {
                continue;
            };
            for (i, &eid) in chunk.entities.iter().enumerate() {
                if blueprints.runtime(eid).is_some() || world.blueprint_runtimes().contains(eid) {
                    continue;
                }
                if let Some(ref bp_id) = sems[i].blueprint_id {
                    if blueprints.blueprint(bp_id).is_some() {
                        to_attach.push((eid, bp_id.clone()));
                    }
                }
            }
        }
    }
    to_attach.sort_unstable_by_key(|&(eid, _)| eid);
    for (eid, bp_id) in to_attach {
        let _ = blueprints.attach(eid, &bp_id);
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
    let wish_opt = (move_horiz.is_finite() && move_horiz.length_squared() > 1e-4)
        .then(|| normalize_vec3_det(move_horiz))
        .flatten();
    let has_move_dir = wish_opt.is_some();
    let wish_dir = wish_opt.unwrap_or(Vec3::ZERO);

    let mut dash_entities = Vec::new();
    for arch in world.archetypes() {
        if !arch.has_component(COMP_ID_DASH_STATE) {
            continue;
        }
        for chunk in arch.chunks() {
            dash_entities.extend_from_slice(&chunk.entities);
        }
    }
    dash_entities.sort_unstable();

    for eid in dash_entities {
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
                normalize_vec3_det(fwd_horiz).unwrap_or(Vec3::Z)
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

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
fn map_static_field_ty(ty: &str) -> FieldKind {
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

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
fn sync_static_manifest_into_world(world: &mut World, manifest: &PluginManifestDto) {
    for decl in &manifest.components {
        let fields = decl
            .fields
            .iter()
            .map(|f| {
                let mut fd = FieldDescriptor::new(
                    f.name.clone(),
                    map_static_field_ty(&f.ty),
                    serde_json::Value::Null,
                )
                .with_binary_layout(f.byte_offset, f.byte_size, Vec::new());
                if let Some(ref old_name) = f.renamed_from {
                    fd = fd.with_renamed_from(old_name.clone());
                }
                fd
            })
            .collect();
        let new_schema = ComponentSchema::new(decl.name.clone(), decl.version, fields);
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

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
fn build_static_config_slab(
    configs: &ConfigStore,
    decls: &[PluginConfigDecl],
) -> (Vec<ConfigSlabEntry>, Vec<u8>) {
    use sag_config::ConfigValue;

    if decls.is_empty() {
        return (Vec::new(), Vec::new());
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

        if let Some((b_off, b_len)) = baked_span {
            let raw_slab = configs.baked().as_wasm_slab();
            if let Some(src) = raw_slab.get(b_off as usize..(b_off + b_len) as usize) {
                struct_buf.copy_from_slice(src);
            }
        }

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
                    let derived_f32 = match f.name.as_str() {
                        "impulse_speed" => configs.get_f32(&doc.name, "impulse_speed").or_else(|| {
                            let dist = configs.get_f32(&doc.name, "dash_distance")?;
                            let dur = configs.get_f32(&doc.name, "dash_duration")?;
                            (dur > 1e-4).then_some(dist / dur)
                        }),
                        "cooldown_sec" => configs
                            .get_f32(&doc.name, "dash_cooldown")
                            .or_else(|| configs.get_f32(&doc.name, "cooldown_sec")),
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

    (entries, payload)
}

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
fn resolve_static_component_id(world: &World, raw_name: &str) -> Option<ComponentId> {
    let mapped = match raw_name {
        "InputState" => "PawnInputState",
        "Transform" => "LocalTransform",
        other => other,
    };
    world
        .component_registry()
        .id_by_name(mapped)
        .or_else(|| world.component_registry().id_by_name(raw_name))
}

#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
fn inject_static_pawn_input(
    world: &mut World,
    sys_reads: &[String],
    action_bits: u32,
    move_dir: [f32; 3],
) {
    if !sys_reads
        .iter()
        .any(|r| r == "PawnInputState" || r == "InputState")
    {
        return;
    }
    let Some(inp_cid) = world.component_registry().id_by_name("PawnInputState") else {
        return;
    };

    let mut missing = Vec::new();
    for arch in world.archetypes() {
        if arch.has_component(COMP_ID_PLAYER_CONTROLLED) && !arch.has_component(inp_cid) {
            for chunk in arch.chunks() {
                missing.extend_from_slice(&chunk.entities);
            }
        }
    }
    for eid in missing {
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

/// Executes stateless v2.0 [`SagPlugin`]s directly over 64-byte-aligned `ChunkPage` slices (`StaticNative`).
#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
fn run_static_v2_plugins(
    plugins: &[StaticV2PluginEntry],
    world: &mut World,
    configs: &ConfigStore,
    action_bits: u32,
    move_dir: [f32; 3],
    dt: f32,
) {
    if plugins.is_empty() {
        return;
    }
    for entry in plugins {
        sync_static_manifest_into_world(world, &entry.manifest);
        let (cfg_entries, cfg_payload) =
            build_static_config_slab(configs, &entry.manifest.configs);
        let tick = world.tick();
        let mut deferred_cmds = Vec::new();

        for (sys_idx, sys) in entry.manifest.systems.iter().enumerate() {
            inject_static_pawn_input(world, &sys.reads, action_bits, move_dir);

            let mut sys_cols: Vec<(ComponentId, bool)> = Vec::new();
            for r in &sys.reads {
                if let Some(cid) = resolve_static_component_id(world, r) {
                    sys_cols.push((cid, false));
                }
            }
            for w in &sys.writes {
                if let Some(cid) = resolve_static_component_id(world, w) {
                    sys_cols.push((cid, true));
                }
            }
            let excluded: Vec<ComponentId> = sys
                .without
                .iter()
                .filter_map(|n| resolve_static_component_id(world, n))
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

                    let mut ctx = SagSystemCtx::new(
                        row_count,
                        dt,
                        tick,
                        0x5A61_77A2_u64,
                        &cfg_entries,
                        &cfg_payload,
                    );
                    (entry.exec_fn)(sys_idx, &mut ctx, &mut borrows);

                    for ((layout, _), borrow) in col_layouts.iter().zip(borrows.iter()) {
                        if borrow.written {
                            chunk.mark_column_written(layout, tick);
                        }
                    }
                    deferred_cmds.extend(ctx.take_commands());
                }
            }
        }

        for cmd in deferred_cmds {
            match cmd.kind {
                RawPluginCommand::KIND_DESPAWN => {
                    world.despawn(EntityId(cmd.entity_raw));
                }
                RawPluginCommand::KIND_SPAWN_AT => {
                    let e = world.spawn();
                    let _ = world.set_local_transform(
                        e,
                        LocalTransform::from_position(Vec3::from_array(cmd.vec_xyz)),
                    );
                }
                _ => {}
            }
        }
    }
}

/// Loads a pre-compiled standalone shipping `cdylib` (`<project>/plugins/<stem>.dll`) when
/// `sag-app` is built in stripped `shipping-static` / `shipping-mp` mode.
#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
fn load_shipping_dylib_plugin(
    project_root: &Path,
    plugin_name: &str,
    world: &mut World,
) -> Option<ShippingDylibPluginEntry> {
    let ext = if cfg!(target_os = "windows") {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };
    let lib_stem = plugin_name.replace('-', "_");
    let file_name = format!("{lib_stem}.{ext}");
    let mut candidates = vec![project_root.join("plugins").join(&file_name)];
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates.push(exe_dir.join("plugins").join(&file_name));
        }
    }
    let dylib_path = candidates.into_iter().find(|p| p.is_file())?;

    // SAFETY: Loading packaged Tier-2 `cdylib` built against `sag_sdk::SAG_ABI_VERSION`.
    let lib = unsafe { libloading::Library::new(&dylib_path).ok()? };
    let vtable = unsafe {
        let sym: libloading::Symbol<'_, unsafe extern "C" fn() -> sag_sdk::SagDylibVtable> =
            lib.get(b"sag_dylib_entry_v2\0").ok()?;
        sym()
    };
    if vtable.abi_version != sag_sdk::SAG_ABI_VERSION {
        return None;
    }
    let mut json_len = 0usize;
    let json_ptr = (vtable.manifest_json_fn)(&mut json_len as *mut usize);
    if json_ptr.is_null() || json_len == 0 {
        return None;
    }
    let manifest_bytes = unsafe { std::slice::from_raw_parts(json_ptr, json_len) };
    let manifest: PluginManifestDto = serde_json::from_slice(manifest_bytes).ok()?;
    sync_static_manifest_into_world(world, &manifest);
    Some(ShippingDylibPluginEntry {
        manifest,
        vtable,
        _library: lib,
    })
}

/// Executes packaged shipping `cdylib` (`SagDylibVtable`) systems directly over `ChunkPage` columns.
#[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
fn run_shipping_dylib_plugins(
    plugins: &[ShippingDylibPluginEntry],
    world: &mut World,
    configs: &ConfigStore,
    action_bits: u32,
    move_dir: [f32; 3],
    dt: f32,
) {
    if plugins.is_empty() {
        return;
    }
    for entry in plugins {
        sync_static_manifest_into_world(world, &entry.manifest);
        let (cfg_entries, cfg_payload) =
            build_static_config_slab(configs, &entry.manifest.configs);
        let tick = world.tick();
        let mut deferred_cmds = Vec::new();

        for (sys_idx, sys) in entry.manifest.systems.iter().enumerate() {
            inject_static_pawn_input(world, &sys.reads, action_bits, move_dir);

            let mut sys_cols: Vec<(ComponentId, bool)> = Vec::new();
            for r in &sys.reads {
                if let Some(cid) = resolve_static_component_id(world, r) {
                    sys_cols.push((cid, false));
                }
            }
            for w in &sys.writes {
                if let Some(cid) = resolve_static_component_id(world, w) {
                    sys_cols.push((cid, true));
                }
            }
            let excluded: Vec<ComponentId> = sys
                .without
                .iter()
                .filter_map(|n| resolve_static_component_id(world, n))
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

                    let mut cmds = vec![RawPluginCommand::default(); 64];
                    let n_cmds = unsafe {
                        (entry.vtable.exec_system_fn)(
                            sys_idx,
                            row_count,
                            dt,
                            tick,
                            0x5A61_77A2_u64,
                            cfg_entries.as_ptr(),
                            cfg_entries.len(),
                            cfg_payload.as_ptr(),
                            cfg_payload.len(),
                            borrows.as_mut_ptr(),
                            borrows.len(),
                            cmds.as_mut_ptr(),
                            cmds.len(),
                        )
                    };
                    for ((layout, _), borrow) in col_layouts.iter().zip(borrows.iter()) {
                        if borrow.written {
                            chunk.mark_column_written(layout, tick);
                        }
                    }
                    if n_cmds < cmds.len() {
                        cmds.truncate(n_cmds);
                        deferred_cmds.extend(cmds);
                    }
                }
            }
        }

        for cmd in deferred_cmds {
            match cmd.kind {
                RawPluginCommand::KIND_DESPAWN => {
                    world.despawn(EntityId(cmd.entity_raw));
                }
                RawPluginCommand::KIND_SPAWN_AT => {
                    let e = world.spawn();
                    let _ = world.set_local_transform(
                        e,
                        LocalTransform::from_position(Vec3::from_array(cmd.vec_xyz)),
                    );
                }
                _ => {}
            }
        }
    }
}

/// Executes statically linked legacy `SagBatchPlugin`s directly with zero `wasmtime` dependency.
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
        let mut dash_entities = Vec::new();
        for arch in world.archetypes() {
            if !arch.has_component(COMP_ID_DASH_STATE) {
                continue;
            }
            for chunk in arch.chunks() {
                dash_entities.extend_from_slice(&chunk.entities);
            }
        }
        dash_entities.sort_unstable();

        let mut rows = Vec::with_capacity(dash_entities.len());
        for eid in dash_entities {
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

/// Parses `"x,y,z->tx,ty,tz"` (or `"x,y,z:tx,ty,tz"` / `"x,y,z,tx,ty,tz"`) into a [`CameraUniformData`].
#[cfg(feature = "render")]
pub fn parse_capture_camera_spec(spec: &str) -> Option<CameraUniformData> {
    let parse_vec3 = |s: &str| -> Option<Vec3> {
        let mut parts = s.split(',').map(|x| x.trim().parse::<f32>().ok());
        let x = parts.next()??;
        let y = parts.next()??;
        let z = parts.next()??;
        Some(Vec3::new(x, y, z))
    };
    let (pos, target) = if let Some((lhs, rhs)) = spec.split_once("->").or_else(|| spec.split_once(':')) {
        (parse_vec3(lhs)?, parse_vec3(rhs)?)
    } else {
        let nums: Vec<f32> = spec
            .split(',')
            .filter_map(|x| x.trim().parse::<f32>().ok())
            .collect();
        if nums.len() >= 6 {
            (
                Vec3::new(nums[0], nums[1], nums[2]),
                Vec3::new(nums[3], nums[4], nums[5]),
            )
        } else if nums.len() == 3 {
            let p = Vec3::new(nums[0], nums[1], nums[2]);
            (p, Vec3::ZERO)
        } else {
            return None;
        }
    };
    Some(CameraUniformData {
        position: pos,
        target,
        up: Vec3::Y,
        ..CameraUniformData::default()
    })
}

fn file_mtime(path: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn discover_project_hud_mtime(project_root: &Path) -> Option<std::time::SystemTime> {
    let ui_dir = project_root.join("ui");
    for preferred in ["fps_hud.hud.ron", "explorer_hud.hud.ron", "combat.hud.ron"] {
        let p = ui_dir.join(preferred);
        if let Some(mt) = file_mtime(&p) {
            return Some(mt);
        }
    }
    None
}

fn find_shrine_audio_pos(world: &World) -> Option<Vec3> {
    for arch in world.archetypes() {
        if !arch.has_component(COMP_ID_SEMANTIC_META)
            || !arch.has_component(COMP_ID_LOCAL_TRANSFORM)
        {
            continue;
        }
        let Some(col_lt) = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM) else {
            continue;
        };
        for chunk in arch.chunks() {
            let Some(sems) = chunk.semantic.as_ref() else {
                continue;
            };
            let lts = chunk.column_slice::<LocalTransform>(col_lt);
            for (i, meta) in sems.iter().enumerate() {
                let low = format!("{} {}", meta.name, meta.slot_id).to_ascii_lowercase();
                if low.contains("shrine") || low.contains("waystone") {
                    return Some(lts[i].position);
                }
            }
        }
    }
    None
}

fn compute_aim_forward_det(
    world: &World,
    active_pawn: Option<EntityId>,
    aim_yaw: f32,
    aim_pitch: f32,
) -> Vec3 {
    if aim_yaw.abs() > 1e-6 || aim_pitch.abs() > 1e-6 {
        let cp = sag_kernel::math::cos_f32(aim_pitch);
        let dir = Vec3::new(
            -sag_kernel::math::sin_f32(aim_yaw) * cp,
            sag_kernel::math::sin_f32(aim_pitch),
            -sag_kernel::math::cos_f32(aim_yaw) * cp,
        );
        if let Some(n) = normalize_vec3_det(dir) {
            return n;
        }
    }
    if let Some(eid) = active_pawn {
        if let Some(lt) = world.get_local_transform(eid) {
            let fwd = lt.rotation * Vec3::NEG_Z;
            if let Some(n) = normalize_vec3_det(fwd) {
                return n;
            }
        }
    }
    Vec3::NEG_Z
}

fn orient_pawn_and_viewmodel_to_aim(world: &mut World, aim_yaw: f32, aim_pitch: f32) {
    if let Some(pawn_eid) = first_player_controlled_entity(world) {
        if let Some(lt) = world.get_local_transform_mut(pawn_eid) {
            lt.rotation = Quat::from_array(sag_kernel::math::quat_normalize_det(
                Quat::from_rotation_y(aim_yaw).to_array(),
            ));
        }
    }
    let mut vm_ids = world.sparse().entities_with_tag("viewmodel");
    vm_ids.sort_unstable();
    for vm_eid in vm_ids {
        if let Some(lt) = world.get_local_transform_mut(vm_eid) {
            lt.rotation = Quat::from_array(sag_kernel::math::quat_normalize_det(
                Quat::from_rotation_x(aim_pitch).to_array(),
            ));
        }
    }
}

struct BoltImpactEvent {
    point: Vec3,
    normal: Vec3,
    hit_actor: bool,
    defeated: bool,
}

fn spawn_crossbow_bolt_det(world: &mut World, origin: Vec3, fwd: Vec3, bolt_speed: f32) {
    let bolt_eid = world.spawn();
    let rot = Quat::from_array(sag_kernel::math::quat_normalize_det(
        Quat::from_rotation_arc(Vec3::NEG_Z, fwd).to_array(),
    ));
    let _ = world.set_local_transform(
        bolt_eid,
        LocalTransform {
            position: origin,
            rotation: rot,
            scale: Vec3::new(0.24, 0.24, 0.90),
        },
    );
    let _ = world.set_velocity(
        bolt_eid,
        Velocity {
            linear: fwd * bolt_speed,
            angular: Vec3::ZERO,
        },
    );
    let _ = world.set_health(
        bolt_eid,
        sag_world::Health {
            current: 1.5,
            max: 5.0,
        },
    );
    let _ = world.set_semantic_meta(
        bolt_eid,
        sag_world::SemanticMeta {
            name: "CrossbowBolt".into(),
            role: "projectile".into(),
            slot_id: "slot://weapon/repeating_crossbow".into(),
            volume_id: None,
            blueprint_id: None,
            config_refs: Vec::new(),
        },
    );
    let _ = world.add_tag(bolt_eid, "projectile");
}

fn closest_point_on_segment_sq(a: Vec3, b: Vec3, p: Vec3) -> (Vec3, f32) {
    let ab = b - a;
    let ab_len2 = ab.length_squared();
    if ab_len2 <= 1e-8 {
        return (a, (p - a).length_squared());
    }
    let t = ((p - a).dot(ab) / ab_len2).clamp(0.0, 1.0);
    let q = a + ab * t;
    (q, (p - q).length_squared())
}

fn step_ballistic_bolts_and_destructibles(
    world: &mut World,
    physics: &mut PhysicsWorld,
    terrain: &TerrainWorld,
    bolt_damage: f32,
    dt: f32,
) -> Vec<BoltImpactEvent> {
    let mut bolt_ids = world.sparse().entities_with_tag("projectile");
    if bolt_ids.is_empty() {
        return Vec::new();
    }
    bolt_ids.sort_unstable();

    // Collect damageable non-player combat targets (`Sentinel` enemies & `destructible` RuneTargets)
    let mut target_ids: Vec<EntityId> = world
        .sparse()
        .entities_with_tag("destructible")
        .into_iter()
        .chain(world.sparse().entities_with_tag("enemy"))
        .collect();
    target_ids.sort_unstable();
    target_ids.dedup();

    let mut impacts = Vec::new();
    let mut need_phys_rebuild = false;

    for bolt_eid in bolt_ids {
        if !world.is_alive(bolt_eid) {
            continue;
        }
        let ttl = world.get_health(bolt_eid).map_or(0.0, |h| h.current);
        if ttl <= 0.0 {
            world.despawn(bolt_eid);
            continue;
        }
        let Some(cur_pos) = world.get_local_transform(bolt_eid).map(|t| t.position) else {
            world.despawn(bolt_eid);
            continue;
        };
        let vel = world
            .get_velocity(bolt_eid)
            .map_or(Vec3::NEG_Z * 60.0, |v| v.linear);
        let prev_pos = cur_pos - vel * dt.max(1.0 / 120.0);

        let mut hit_target: Option<(EntityId, Vec3, f32)> = None;
        for &tid in &target_ids {
            if !world.is_alive(tid) {
                continue;
            }
            let Some(t_pos) = world.get_local_transform(tid).map(|t| t.position) else {
                continue;
            };
            let hit_center = t_pos + Vec3::new(0.0, 1.05, 0.0);
            let (closest, d2) = closest_point_on_segment_sq(prev_pos, cur_pos, hit_center);
            if d2 <= 0.88 * 0.88 {
                let travel_d2 = (closest - prev_pos).length_squared();
                if hit_target.is_none_or(|(_, _, best_t)| travel_d2 < best_t) {
                    hit_target = Some((tid, closest, travel_d2));
                }
            }
        }

        if let Some((tid, hit_pt, _)) = hit_target {
            let mut defeated = false;
            if let Some(hp) = world.get_health_mut(tid) {
                hp.current = (hp.current - bolt_damage).max(0.0);
                defeated = hp.current <= 0.0;
            }
            let nrm = normalize_vec3_det(-vel).unwrap_or(Vec3::Z);
            impacts.push(BoltImpactEvent {
                point: hit_pt,
                normal: nrm,
                hit_actor: true,
                defeated,
            });
            world.despawn(bolt_eid);
            if defeated {
                let had_body = world.get_physics_body(tid).is_some();
                world.despawn(tid);
                need_phys_rebuild |= had_body;
            }
            continue;
        }

        if terrain.tile_count() > 0 {
            if let Some((ground_h, ground_n)) = terrain.sample_height_and_normal(cur_pos.x, cur_pos.z)
            {
                if cur_pos.y <= ground_h + 0.05 {
                    impacts.push(BoltImpactEvent {
                        point: Vec3::new(cur_pos.x, ground_h + 0.05, cur_pos.z),
                        normal: ground_n,
                        hit_actor: false,
                        defeated: false,
                    });
                    world.despawn(bolt_eid);
                    continue;
                }
            }
        }
    }

    if need_phys_rebuild {
        physics.rebuild_from_world(world);
    }
    impacts
}

/// Keeps non-physics terrestrial wildlife & sentinels grounded on sculpted `TerrainWorld` heightfields
/// and smoothly aligns wildlife/avian headings along their deterministic velocity vectors!
fn snap_kinematic_creatures_to_terrain(world: &mut World, terrain: &TerrainWorld, dt: f32) {
    let has_terrain = terrain.tile_count() > 0;
    let tick = world.tick();
    let blend = (dt * 6.0).clamp(0.0, 1.0);

    for arch in world.archetypes_mut() {
        if !arch.has_component(COMP_ID_SEMANTIC_META)
            || !arch.has_component(COMP_ID_LOCAL_TRANSFORM)
            || !arch.has_component(COMP_ID_VELOCITY)
            || arch.has_component(COMP_ID_PHYSICS_BODY)
        {
            continue;
        }
        let Some(&col_lt) = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM) else {
            continue;
        };
        let Some(&col_vel) = arch.column_layout(COMP_BIT_VELOCITY) else {
            continue;
        };
        for chunk in arch.chunks_mut() {
            if chunk.is_empty() || chunk.semantic.is_none() {
                continue;
            }
            let roles_and_avian: Vec<(bool, bool)> = chunk
                .semantic
                .as_ref()
                .unwrap()
                .iter()
                .map(|m| {
                    let r = m.role.as_str();
                    let is_creature = r.eq_ignore_ascii_case("wildlife")
                        || r.eq_ignore_ascii_case("enemy");
                    let low = format!("{} {}", m.name, m.slot_id).to_ascii_lowercase();
                    let is_avian =
                        low.contains("hawk") || low.contains("raven") || low.contains("bird");
                    (is_creature, is_avian)
                })
                .collect();
            if !roles_and_avian.iter().any(|&(c, _)| c) {
                continue;
            }
            let vels: Vec<Vec3> = chunk
                .column_slice::<Velocity>(&col_vel)
                .iter()
                .map(|v| v.linear)
                .collect();
            let lts = chunk.column_slice_mut::<LocalTransform>(&col_lt, tick);
            for (i, &(is_creature, is_avian)) in roles_and_avian.iter().enumerate() {
                if !is_creature {
                    continue;
                }
                let v = vels[i];
                if has_terrain && !is_avian {
                    if let Some((gh, _)) =
                        terrain.sample_height_and_normal(lts[i].position.x, lts[i].position.z)
                    {
                        lts[i].position.y = gh;
                    }
                }
                let horiz_sq = v.x * v.x + v.z * v.z;
                if horiz_sq > 0.09 {
                    let yaw = sag_kernel::math::atan2_f32(-v.x, -v.z);
                    let target_rot = if is_avian {
                        Quat::from_rotation_y(yaw) * Quat::from_rotation_z(0.24)
                    } else {
                        Quat::from_rotation_y(yaw)
                    };
                    let mut q1 = target_rot;
                    if lts[i].rotation.dot(q1) < 0.0 {
                        q1 = -q1;
                    }
                    let slerped = lts[i].rotation.lerp(q1, blend);
                    lts[i].rotation = Quat::from_array(sag_kernel::math::quat_normalize_det(
                        slerped.to_array(),
                    ));
                }
            }
        }
    }
}

fn discover_project_hud_manifest(project_root: &Path) -> HudLayoutManifest {
    let ui_dir = project_root.join("ui");
    for preferred in ["fps_hud.hud.ron", "explorer_hud.hud.ron", "combat.hud.ron"] {
        let p = ui_dir.join(preferred);
        if p.is_file() {
            if let Ok(s) = std::fs::read_to_string(&p) {
                if let Ok(m) = HudLayoutManifest::from_ron_str(&s) {
                    return m;
                }
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir(&ui_dir) {
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".hud.ron"))
            })
            .collect();
        files.sort();
        for p in files {
            if let Ok(s) = std::fs::read_to_string(&p) {
                if let Ok(m) = HudLayoutManifest::from_ron_str(&s) {
                    return m;
                }
            }
        }
    }
    HudLayoutManifest::preset_combat_and_exploration_hud()
}

fn sync_hud_state_extended(
    hud_state: &mut HudTelemetryState,
    world: &World,
    configs: &ConfigStore,
    active_pawn: Option<EntityId>,
    dash_cd: f32,
    crossbow_ammo_opt: Option<(u32, u32)>,
) {
    hud_state.sync_from_world(world, Some(configs), active_pawn, dash_cd);
    if let Some(pawn_eid) = active_pawn {
        if let Some(lt) = world.get_local_transform(pawn_eid) {
            let [yaw_deg, _, _] = sag_kernel::math::quat_to_euler_yxz_deg(lt.rotation.to_array());
            hud_state.camera_yaw_deg = yaw_deg;
        }
    }
    if let Some(hud_doc) = configs.get_doc("hud") {
        if let Some(f) = hud_doc.fields.get("objective") {
            if let sag_config::ConfigValue::String(ref s) = f.value {
                hud_state
                    .text_bindings
                    .insert("@controller.objective".into(), s.clone());
            }
        }
        if let Some(f) = hud_doc.fields.get("ammo_text") {
            if let sag_config::ConfigValue::String(ref s) = f.value {
                hud_state
                    .text_bindings
                    .insert("@pawn.ammo_text".into(), s.clone());
            }
        }
    }
    if let Some((mag, reserve)) = crossbow_ammo_opt {
        hud_state
            .text_bindings
            .insert("@pawn.ammo_text".into(), format!("{mag} / {reserve} BOLTS"));
        hud_state
            .float_bindings
            .insert("@pawn.ammo_ratio".into(), (mag as f32 / 12.0).clamp(0.0, 1.0));
        let sentinels_alive = world
            .sparse()
            .entities_with_tag("enemy")
            .into_iter()
            .filter(|&e| world.is_alive(e))
            .count();
        let targets_alive = world
            .sparse()
            .entities_with_tag("destructible")
            .into_iter()
            .filter(|&e| world.is_alive(e))
            .count();
        if sentinels_alive == 0 && targets_alive == 0 && world.tick() > 0 {
            hud_state.text_bindings.insert(
                "@controller.objective".into(),
                "KOVIR GATEHOUSE SECURED  -  ALL TARGETS CLEARED".into(),
            );
        } else if (sentinels_alive < 3 || targets_alive < 2) && world.tick() > 0 {
            hud_state.text_bindings.insert(
                "@controller.objective".into(),
                format!("SENTINELS: {sentinels_alive}   RUNE TARGETS: {targets_alive}"),
            );
        }
    }
}

fn seed_world_vfx_emitters(
    world: &World,
    terrain: &TerrainWorld,
    configs: &ConfigStore,
    vfx_system: &mut VfxSystem,
) {
    let mut torch_count = 0usize;
    let mut shrine_count = 0usize;

    for arch in world.archetypes() {
        if !arch.has_component(COMP_ID_SEMANTIC_META)
            || !arch.has_component(COMP_ID_LOCAL_TRANSFORM)
        {
            continue;
        }
        let Some(col_lt) = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM) else {
            continue;
        };
        for chunk in arch.chunks() {
            if chunk.is_empty() {
                continue;
            }
            let Some(sems) = chunk.semantic.as_ref() else {
                continue;
            };
            let lts = chunk.column_slice::<LocalTransform>(col_lt);
            for (i, meta) in sems.iter().enumerate() {
                let pos = lts[i].position;
                let key_low = format!("{} {} {}", meta.name, meta.role, meta.slot_id)
                    .to_ascii_lowercase();
                if (key_low.contains("torch")
                    || key_low.contains("brazier")
                    || key_low.contains("campfire"))
                    && torch_count < 24
                {
                    vfx_system.add_emitter(
                        VfxEmitterSpec::from_preset(VfxPreset::EmbersAndTorches),
                        pos + Vec3::new(0.0, 1.35, 0.0),
                    );
                    torch_count += 1;
                } else if (key_low.contains("shrine") || key_low.contains("waystone"))
                    && shrine_count < 8
                {
                    vfx_system.add_emitter(
                        VfxEmitterSpec::from_preset(VfxPreset::Fireflies),
                        pos + Vec3::new(0.0, 1.8, 0.0),
                    );
                    vfx_system.add_emitter(
                        VfxEmitterSpec::from_preset(VfxPreset::MorningMist),
                        pos + Vec3::new(0.0, 0.8, 0.0),
                    );
                    shrine_count += 1;
                }
            }
        }
    }

    let spores_enabled = configs
        .get_bool("atmosphere", "spores_enabled")
        .unwrap_or(terrain.scatter_rules.len() >= 3);
    if spores_enabled {
        for &[gx, gz] in &[[-18.0f32, -16.0f32], [18.0, -14.0], [0.0, 18.0], [0.0, -34.0]] {
            let base_y = terrain
                .sample_height_and_normal(gx, gz)
                .map_or(0.0, |(h, _)| h);
            vfx_system.add_emitter(
                VfxEmitterSpec::from_preset(VfxPreset::ForestSporesPollen),
                Vec3::new(gx, base_y + 2.8, gz),
            );
            vfx_system.add_emitter(
                VfxEmitterSpec::from_preset(VfxPreset::Fireflies),
                Vec3::new(gx * 0.7, base_y + 1.9, gz * 0.7),
            );
        }
    }

    // Pre-warm ambient particles so frame-0 viewport & headless captures show living embers/spores/fireflies!
    if torch_count > 0 || shrine_count > 0 || spores_enabled {
        let atmo = read_atmosphere_params(configs);
        let wind = Vec3::new(
            atmo.wind_dir_xz[0] * atmo.wind_speed * 0.5,
            0.0,
            atmo.wind_dir_xz[1] * atmo.wind_speed * 0.5,
        );
        for _ in 0..24 {
            vfx_system.step(0.05, wind);
        }
    }
}

/// Evaluates deterministic procedural `sag-anim` (`QuadrupedWildlife` + 2-Bone Foot/Look-At IK
/// and `AvianBird` wing-beat/bank) matrices at non-overlapping slots `19` and `20`.
fn append_wildlife_and_creature_skin_palettes(
    world: &World,
    time_sec: f32,
    palette: &mut Vec<GpuBoneMat3x4>,
) {
    // `SkeletonAsset::preset_biped_humanoid()` occupies 18 bones (`slots 1..=18` after `slot 0 = IDENTITY`,
    // total len = 19). Pad cleanly to 19 so quadruped (`slot 19`) and avian (`slot 20`) never collide
    // with `foot_l` / `foot_r` on tick 1+!
    while palette.len() < 19 {
        palette.push(GpuBoneMat3x4::IDENTITY);
    }
    palette.truncate(19);

    let quad_skel = SkeletonAsset::preset_quadruped_wildlife();
    let mut quad_buf = sag_anim::PoseBuffer::from_skeleton(&quad_skel);
    let phase_01 = (time_sec * 0.85).rem_euclid(1.0);
    sag_anim::synthesize_procedural_pose(
        &quad_skel,
        ProceduralGaitKind::QuadrupedWildlife,
        phase_01,
        0.55,
        0.0,
        time_sec * 2.2,
        1.0 / 60.0,
        &mut quad_buf,
    );
    // Exercise sloped-ground 2-Bone Foot IK (`front_upper_l -> front_lower_l -> front_foot_l`) & Head Look-At IK!
    sag_anim::solve_two_bone_ik_in_place(
        &quad_skel,
        &mut quad_buf,
        6,
        7,
        8,
        Vec3::new(-0.16, 0.02, -0.44),
        Vec3::NEG_Z,
        0.5,
    );
    sag_anim::solve_look_at_ik_in_place(
        &quad_skel,
        &mut quad_buf,
        5,
        Vec3::new(0.0, 1.45, -2.5),
        0.65,
        0.6,
    );
    let pelvis_trs = quad_buf.locals.get(1).copied().unwrap_or_default();
    let quad_bob = (pelvis_trs.translation.y - 0.95).clamp(-0.08, 0.08);
    let quad_mat = glam::Mat4::from_rotation_translation(
        pelvis_trs.rotation,
        Vec3::new(0.0, quad_bob, 0.0),
    );

    let bird_skel = SkeletonAsset::preset_avian_bird();
    let mut bird_buf = sag_anim::PoseBuffer::from_skeleton(&bird_skel);
    sag_anim::synthesize_procedural_pose(
        &bird_skel,
        ProceduralGaitKind::AvianBird,
        (time_sec * 0.65).rem_euclid(1.0),
        0.45,
        sag_kernel::math::cos_f32(time_sec * 0.9) * 0.5,
        time_sec * 3.0,
        1.0 / 60.0,
        &mut bird_buf,
    );
    let body_trs = bird_buf.locals.get(1).copied().unwrap_or_default();
    let hawk_mat = glam::Mat4::from_rotation_translation(
        body_trs.rotation,
        Vec3::new(0.0, body_trs.translation.y * 2.5, 0.0),
    );
    let _ = world;
    palette.push(GpuBoneMat3x4::from_mat4(quad_mat)); // slot 19
    palette.push(GpuBoneMat3x4::from_mat4(hawk_mat)); // slot 20
}

#[cfg(feature = "render")]
pub fn classify_entity_skin_slot(slot_id: &str) -> u32 {
    let low = slot_id.to_ascii_lowercase();
    if low.contains("stag")
        || low.contains("deer")
        || low.contains("fox")
        || low.contains("wolf")
    {
        19
    } else if low.contains("hawk") || low.contains("raven") || low.contains("bird") {
        20
    } else {
        0
    }
}

/// Extracts a complete `RenderFrameInput` from `world` + `assets` directly over `SemanticMeta` SoA chunks.
#[cfg(feature = "render")]
pub fn build_render_frame_from_world(
    world: &World,
    assets: &mut AssetRegistry,
    camera: CameraUniformData,
    show_wireframes: bool,
    volumes: Vec<VolumeOverlayBox>,
    highlight_fn: impl Fn(EntityId) -> u32,
) -> RenderFrameInput {
    build_render_frame_from_world_with_configs(
        world,
        assets,
        None,
        camera,
        show_wireframes,
        volumes,
        highlight_fn,
    )
}

#[cfg(feature = "render")]
pub fn build_render_frame_from_world_with_configs(
    world: &World,
    assets: &mut AssetRegistry,
    configs: Option<&ConfigStore>,
    camera: CameraUniformData,
    show_wireframes: bool,
    volumes: Vec<VolumeOverlayBox>,
    highlight_fn: impl Fn(EntityId) -> u32,
) -> RenderFrameInput {
    let mut instances = Vec::new();
    let mut raw_lights: Vec<(EntityId, PointLightInput)> = Vec::new();
    let atmo = configs.map(read_atmosphere_params).unwrap_or_default();

    for arch in world.archetypes() {
        let has_sem = arch.has_component(COMP_ID_SEMANTIC_META);
        let has_arch_inst = arch.has_component(COMP_ID_ARCHETYPE_INSTANCE);
        if !has_sem && !has_arch_inst {
            continue;
        }
        let col_gt = arch.column_layout(COMP_BIT_GLOBAL_TRANSFORM);
        let col_lt = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM);
        let col_ai = arch.column_layout(COMP_BIT_ARCHETYPE_INSTANCE);
        if col_gt.is_none() && col_lt.is_none() {
            continue;
        }

        for chunk in arch.chunks() {
            if chunk.is_empty() {
                continue;
            }
            let sems = chunk.semantic.as_ref();
            let gts = col_gt.map(|c| chunk.column_slice::<GlobalTransform>(c));
            let lts = col_lt.map(|c| chunk.column_slice::<LocalTransform>(c));
            let ais = col_ai.map(|c| chunk.column_slice::<sag_world::ArchetypeInstance>(c));

            for (i, &eid) in chunk.entities.iter().enumerate() {
                let meta_opt = sems.map(|s| &s[i]);
                let mut resolved_key = meta_opt
                    .map(|m| m.slot_id.clone())
                    .unwrap_or_default();
                if resolved_key.is_empty() {
                    if let Some(ai_slice) = ais {
                        let aid = ai_slice[i].archetype_id;
                        if let Some(b) = assets
                            .bundles()
                            .values()
                            .find(|b| sag_world::ObjectArchetypeId::from_slug(&b.archetype_id) == aid)
                        {
                            resolved_key = b
                                .legacy_slot_alias
                                .clone()
                                .unwrap_or_else(|| b.archetype_id.clone());
                        }
                    }
                }
                if resolved_key.is_empty() {
                    continue;
                }
                if let Some(slot) = assets.get_slot(&resolved_key) {
                    if slot.kind != AssetKind::Mesh3D {
                        continue;
                    }
                    if assets.get_mesh(&resolved_key).is_none() {
                        let _ = assets.resolve_slot(&resolved_key);
                    }
                } else if assets.get_mesh(&resolved_key).is_none()
                    && assets.resolve_slot(&resolved_key).is_err()
                {
                    continue;
                }

                let model = if let Some(gt_slice) = gts {
                    gt_slice[i].matrix
                } else if let Some(lt_slice) = lts {
                    lt_slice[i].to_matrix()
                } else {
                    continue;
                };

                let pos = model.w_axis.truncate();
                let role_str = meta_opt.map(|m| m.role.as_str()).unwrap_or("");
                let name_low = meta_opt
                    .map(|m| format!("{} {}", m.name, m.slot_id).to_ascii_lowercase())
                    .unwrap_or_else(|| resolved_key.to_ascii_lowercase());
                if name_low.contains("torch")
                    || name_low.contains("brazier")
                    || name_low.contains("lantern")
                {
                    raw_lights.push((
                        eid,
                        PointLightInput {
                            position: [pos.x, pos.y + 1.45, pos.z],
                            radius: 16.0,
                            color: [1.0, 0.58, 0.20],
                            intensity: 7.5,
                        },
                    ));
                } else if name_low.contains("shrine") || name_low.contains("waystone") {
                    raw_lights.push((
                        eid,
                        PointLightInput {
                            position: [pos.x, pos.y + 2.2, pos.z],
                            radius: 19.0,
                            color: [0.24, 0.92, 0.78],
                            intensity: 5.5,
                        },
                    ));
                } else if role_str.eq_ignore_ascii_case("hazard") {
                    raw_lights.push((
                        eid,
                        PointLightInput {
                            position: [pos.x, pos.y + 1.2, pos.z],
                            radius: 9.0,
                            color: [1.0, 0.48, 0.14],
                            intensity: 4.5,
                        },
                    ));
                } else if role_str.eq_ignore_ascii_case("interactive") {
                    raw_lights.push((
                        eid,
                        PointLightInput {
                            position: [pos.x, pos.y + 2.2, pos.z],
                            radius: 10.0,
                            color: [0.22, 0.85, 1.0],
                            intensity: 3.5,
                        },
                    ));
                }

                instances.push(MeshInstanceInput {
                    entity_id: eid.raw(),
                    slot_id: resolved_key,
                    model,
                    highlight_mode: highlight_fn(eid),
                });
            }
        }
    }

    instances.sort_unstable_by_key(|inst| inst.entity_id);
    raw_lights.sort_unstable_by_key(|&(eid, _)| eid);
    let point_lights = raw_lights
        .into_iter()
        .take(sag_render::MAX_CLUSTERED_LIGHTS)
        .map(|(_, l)| l)
        .collect();

    let sun = if configs.is_some_and(|c| c.get_doc("atmosphere").is_some()) {
        DirectionalLightInput {
            direction: atmo.sun_dir,
            color: atmo.sun_color,
            intensity: atmo.sun_intensity,
        }
    } else {
        DirectionalLightInput::default()
    };
    let (fog_color, fog_density) = if configs.is_some_and(|c| c.get_doc("atmosphere").is_some()) {
        (atmo.fog_color, atmo.fog_density)
    } else {
        ([0.14, 0.19, 0.26], 0.007)
    };

    RenderFrameInput {
        camera,
        sun,
        point_lights,
        instances,
        sprites_2d: Vec::new(),
        volumes,
        show_wireframes,
        fog_color,
        fog_density,
    }
}

/// Renders `VisionPassKind::Rgb` through the full Phase 3 `ClusteredPhase3Engine` (Hillaire sky,
/// 4-cascade CSM shadows, GPU Clipmap Terrain + CC0 splat textures, 4-band Voxel-Nanite SGGX trees
/// & Band-2 Horizon Vistas, Froxel dynamic lights, `sag-anim`, `sag-vfx`, Dual-Kawase Bloom, AgX,
/// and optional `sag-ui` HUD) while preserving `depth`, `semantic_id`, and `navmesh` vision passes!
#[cfg(feature = "render")]
#[allow(clippy::too_many_arguments)]
fn capture_phase3_vision_passes_from_parts(
    req: &VisionCaptureRequest,
    world: &World,
    terrain: &mut TerrainWorld,
    assets: &mut AssetRegistry,
    configs: &ConfigStore,
    hud_opt: Option<(&HudLayoutManifest, &HudTelemetryState)>,
    vfx_particles_opt: Option<&[sag_vfx::GpuVfxParticle]>,
    bone_palettes_opt: Option<&[GpuBoneMat3x4]>,
    camera: CameraUniformData,
    want_wire: bool,
    vol_boxes: Vec<VolumeOverlayBox>,
    out_dir: &Path,
) -> Result<VisionCaptureResult, sag_render::RenderError> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| sag_render::RenderError::Backend(e.to_string()))?;
    let frame = build_render_frame_from_world_with_configs(
        world,
        assets,
        Some(configs),
        camera,
        want_wire,
        vol_boxes,
        |_| sag_render::HIGHLIGHT_NONE,
    );

    let want_rgb = req.passes.contains(&VisionPassKind::Rgb);
    let non_rgb_passes: Vec<VisionPassKind> = req
        .passes
        .iter()
        .copied()
        .filter(|&p| p != VisionPassKind::Rgb)
        .collect();

    let mut result = if !non_rgb_passes.is_empty() {
        let sub_req = VisionCaptureRequest {
            width: req.width,
            height: req.height,
            passes: non_rgb_passes,
        };
        sag_render::with_cached_headless_renderer(req.width, req.height, |r| {
            r.capture_vision_passes(&sub_req, &frame, assets, out_dir)
        })?
    } else {
        VisionCaptureResult {
            files: BTreeMap::new(),
            semantic_legend: BTreeMap::new(),
        }
    };

    if want_rgb {
        let pso_dir = assets.project_root().join(".sag_cache").join("pso");
        let ctx = SharedGpuContext::new_headless(Some(&pso_dir))?;
        let mut p3 = ClusteredPhase3Engine::new(
            &ctx,
            req.width,
            req.height,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );

        // 1. Cook & upload multi-species Voxel-Nanite Cluster-DAGs matching `terrain.scatter_rules`!
        let mut trees = Vec::new();
        if terrain.tile_count() > 0 {
            if terrain.scatter_rules.is_empty() {
                if let Ok(dag) = sag_assets::cook_botanical_tree_dag(
                    sag_assets::BotanicalTreePreset::AlpineSpruce,
                    20.0,
                    2026,
                ) {
                    p3.upload_voxel_nanite_dag(&ctx, &dag);
                }
            } else {
                for rule in &terrain.scatter_rules {
                    let preset = rule
                        .tree_preset
                        .unwrap_or(sag_assets::BotanicalTreePreset::AlpineSpruce);
                    if let Ok(dag) =
                        sag_assets::cook_botanical_tree_dag(preset, rule.dag_height_m, rule.dag_seed)
                    {
                        p3.upload_voxel_nanite_dag(&ctx, &dag);
                    }
                }
            }
            p3.upload_terrain_world_with_assets(&ctx, terrain, Some(assets));
            let cells: Vec<[i32; 2]> = terrain.tiles().map(|(&c, _)| c).collect();
            for cell_xz in cells {
                trees.extend_from_slice(terrain.scatter_foliage_for_cell(cell_xz));
            }
        }

        // 2. Register cooked MegaMeshes + upload PBR MaterialSlot textures!
        let mut p3_cam = camera;
        let is_fps_view = hud_opt.is_some() && configs.get_doc("combat").is_some();
        if let CameraMode::Perspective3D {
            fov_y_deg,
            near,
            far,
        } = p3_cam.mode
        {
            p3_cam.mode = CameraMode::Perspective3D {
                fov_y_deg: if is_fps_view { 68.0 } else { fov_y_deg },
                near: if is_fps_view { 0.05 } else { near.max(0.08) },
                far: far.max(4500.0),
            };
        }
        let player_ent = first_player_controlled_entity(world);
        let cam_inside_player = player_ent
            .and_then(|eid| world.get_local_transform(eid))
            .is_some_and(|lt| {
                let eye = lt.position + Vec3::new(0.0, 1.55, 0.0);
                (p3_cam.position - eye).length() < 0.95
            });
        let hide_player_raw = (is_fps_view || cam_inside_player)
            .then(|| player_ent.map(EntityId::raw))
            .flatten();

        let mut slot_batches: BTreeMap<String, u32> = BTreeMap::new();
        let mut opaque_instances = Vec::with_capacity(frame.instances.len());
        for inst in &frame.instances {
            if hide_player_raw == Some(inst.entity_id) {
                continue;
            }
            if cam_inside_player && !is_fps_view && inst.slot_id.contains("crossbow") {
                continue;
            }
            let batch_id = if let Some(&b) = slot_batches.get(&inst.slot_id) {
                b
            } else {
                let Some(mesh) = assets.get_mesh(&inst.slot_id) else {
                    continue;
                };
                let Ok(cooked) = sag_assets::cook_mesh_data(mesh) else {
                    continue;
                };
                let is_proxy = matches!(mesh.source, sag_assets::AssetSource::ProceduralProxy);
                let Some(bid) = p3.register_cooked_mesh(
                    &ctx,
                    &cooked,
                    [1.0, 1.0, 1.0, 1.0],
                    0.06,
                    if is_proxy { 0.72 } else { 0.62 },
                ) else {
                    continue;
                };
                p3.upload_material_slot_textures(&ctx, assets, &inst.slot_id, bid);
                slot_batches.insert(inst.slot_id.clone(), bid);
                bid
            };
            let skin_slot = classify_entity_skin_slot(&inst.slot_id);
            let (model, extra_flags) = if is_fps_view && inst.slot_id.contains("crossbow") {
                (
                    first_person_viewmodel_matrix(&p3_cam),
                    sag_render::OBJ_FLAG_NO_SHADOW_CAST,
                )
            } else {
                (inst.model, 0)
            };
            let packed_flags =
                (skin_slot << 16) | ((inst.highlight_mode | extra_flags) & 0xFFFF);
            opaque_instances.push((batch_id, model, packed_flags));
        }

        // 3. Build 8-ring 4km clipmap!
        let clipmap_rings = sag_terrain::build_clipmap_rings(
            [p3_cam.position.x, p3_cam.position.z],
            8,
            1.0,
            64,
        );
        let vista_cells: Vec<HorizonVistaCellInput> = terrain
            .horizon_vista_cells
            .iter()
            .map(|v| HorizonVistaCellInput {
                cell_xz: v.cell_xz,
                base_elevation_m: v.base_elevation_m,
                canopy_density: v.canopy_density,
            })
            .collect();

        let mut tmp_vfx;
        let vfx_slice: &[sag_vfx::GpuVfxParticle] = if let Some(s) = vfx_particles_opt {
            s
        } else {
            tmp_vfx = VfxSystem::default();
            seed_world_vfx_emitters(world, terrain, configs, &mut tmp_vfx);
            tmp_vfx.gpu_particles()
        };

        let mut tmp_bones = vec![GpuBoneMat3x4::IDENTITY];
        let bones_slice: &[GpuBoneMat3x4] = if let Some(b) = bone_palettes_opt {
            b
        } else {
            append_wildlife_and_creature_skin_palettes(
                world,
                (world.tick() as f32) / 60.0,
                &mut tmp_bones,
            );
            &tmp_bones
        };

        let hud_prims = if let Some((hm, hs)) = hud_opt {
            let aspect = (req.width.max(1) as f32) / (req.height.max(1) as f32);
            build_hud_primitives(
                hm,
                hs,
                req.width as f32,
                req.height as f32,
                1.0,
                p3_cam.view_proj(aspect),
            )
        } else {
            Vec::new()
        };

        let atmo = read_atmosphere_params(configs);
        let sun = DirectionalLightInput {
            direction: atmo.sun_dir,
            color: atmo.sun_color,
            intensity: atmo.sun_intensity,
        };
        let scene_in = Phase3SceneInput {
            camera: p3_cam,
            sun,
            point_lights: &frame.point_lights,
            spot_lights: &[],
            opaque_instances: &opaque_instances,
            bone_palettes_3x4: bones_slice,
            terrain_clipmap_rings: &clipmap_rings,
            vnanite_trees: &trees,
            horizon_vista_cells: &vista_cells,
            voxel_distance_cfg: terrain.voxel_distance_config,
            vfx_particles: vfx_slice,
            post_tonemap_lines: &[],
            hud_primitives: &hud_prims,
            time_sec: (world.tick() as f32) / 60.0 + 1.25,
            wind_dir_xz: atmo.wind_dir_xz,
            wind_speed: atmo.wind_speed,
            fog_color: atmo.fog_color,
            fog_density: atmo.fog_density,
            bloom_intensity: atmo.bloom_intensity,
            exposure: atmo.exposure,
        };

        // Frame 1 seeds Reverse-Z Hi-Z & TAA history; Frame 2 resolves full 2-phase occlusion + YCoCg TAA!
        let _ = p3.render_frame_phase3(&ctx, &scene_in, None);
        let _ = p3.render_frame_phase3(&ctx, &scene_in, None);

        let rgb_path = out_dir.join("rgb.png");
        p3.save_headless_png(&ctx, &rgb_path)?;
        result.files.insert("rgb".to_string(), rgb_path);
    }

    Ok(result)
}

#[cfg(feature = "render")]
pub fn first_person_viewmodel_matrix(cam: &CameraUniformData) -> glam::Mat4 {
    let fwd = (cam.target - cam.position)
        .try_normalize()
        .unwrap_or(Vec3::NEG_Z);
    let right = fwd.cross(cam.up).try_normalize().unwrap_or(Vec3::X);
    let up = right.cross(fwd).try_normalize().unwrap_or(Vec3::Y);
    let cam_rot = glam::Mat3::from_cols(right, up, -fwd);
    let aim_inward = glam::Mat3::from_euler(glam::EulerRot::YXZ, 0.07, 0.035, -0.04);
    let vm_pos = cam.position + right * 0.24 - up * 0.23 + fwd * 0.54;
    glam::Mat4::from_cols_array_2d(&{
        let m = cam_rot * aim_inward * 0.56;
        [
            [m.x_axis.x, m.x_axis.y, m.x_axis.z, 0.0],
            [m.y_axis.x, m.y_axis.y, m.y_axis.z, 0.0],
            [m.z_axis.x, m.z_axis.y, m.z_axis.z, 0.0],
            [vm_pos.x, vm_pos.y, vm_pos.z, 1.0],
        ]
    })
}

fn first_player_controlled_entity(world: &World) -> Option<EntityId> {
    let mut best: Option<EntityId> = None;
    for arch in world.archetypes() {
        if !arch.has_component(COMP_ID_PLAYER_CONTROLLED) {
            continue;
        }
        for chunk in arch.chunks() {
            for &eid in chunk.entities.iter() {
                if best.is_none_or(|b| eid < b) {
                    best = Some(eid);
                }
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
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

    #[test]
    fn rolling_profiler_evicts_old_spike_after_256_ticks_and_libm_player_math_is_upright() {
        let mut prof = RollingProfiler::new();
        let first = prof.record_system("fixed_sim_pre", TickGroup::FixedSimPre, 50_000, 500);
        assert_eq!(first.p99_us, 50_000);

        for _ in 0..256 {
            let _ = prof.record_system("fixed_sim_pre", TickGroup::FixedSimPre, 40, 500);
        }
        let after_window = prof.stats_for("fixed_sim_pre").unwrap();
        assert_eq!(
            after_window.p99_us, 40,
            "256-tick RollingProfiler must age out stale spike instead of sticking at all-time max"
        );

        let mut world = World::new();
        let player = world.spawn();
        world
            .set_local_transform(
                player,
                LocalTransform {
                    position: Vec3::new(0.0, 1.0, 0.0),
                    rotation: Quat::from_xyzw(0.35, 0.45, -0.25, 0.78).normalize(),
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        world.set_velocity(player, Velocity::default()).unwrap();
        world
            .set_player_controlled(
                player,
                PlayerControlled {
                    move_speed: 6.0,
                    jump_force: 7.5,
                    grounded: true,
                },
            )
            .unwrap();

        let configs = ConfigStore::new("configs");
        apply_player_input(
            &mut world,
            &configs,
            &InputFrame {
                move_dir: Vec3::new(1.0, 0.0, 1.0),
                jump_pressed: true,
                ..InputFrame::default()
            },
            1.0 / 60.0,
        );
        let v = world.get_velocity(player).unwrap();
        assert!(v.linear.y > 5.0);
        assert!(v.linear.x > 0.0 && v.linear.z > 0.0);

        // Tipped rotation should be restored strictly upright (pitch = 0, roll = 0) via libm YXZ
        world.get_local_transform_mut(player).unwrap().rotation =
            Quat::from_xyzw(0.4, 0.5, 0.2, 0.74).normalize();
        keep_player_capsules_upright(&mut world);
        let [_, pitch_deg, roll_deg] = sag_kernel::math::quat_to_euler_yxz_deg(
            world.get_local_transform(player).unwrap().rotation.to_array(),
        );
        assert!(pitch_deg.abs() < 1e-3 && roll_deg.abs() < 1e-3);
    }

    #[test]
    fn sync_blueprint_attachments_after_snapshot_restore_preserves_fsm_state() {
        let bp_ron = r#"
BlueprintDoc(
    id: "bp/test_turret",
    schema_version: 2,
    target_archetype: "turret",
    state_machine: StateMachineDef(
        initial: "Idle",
        states: {
            "Idle": StateDef(
                on_enter: [],
                on_tick: [
                    SenseRadius(tag: "Player", radius: 20.0, out: "target"),
                    IfHas(var: "target", then: [Transition("Tracking")]),
                ],
                on_exit: [],
            ),
            "Tracking": StateDef(
                on_enter: [SetBlackboardFloat(key: "locked_on", value: 1.0)],
                on_tick: [],
                on_exit: [],
            ),
        },
    ),
)
"#;
        let (doc, _) = sag_blueprints::validate_blueprint_ron(bp_ron).unwrap();
        let mut blueprints = BlueprintVm::new();
        blueprints.upsert_blueprint(doc);

        let configs = ConfigStore::new("configs");
        let physics = sag_world::PhysicsWorld::new();
        let mut world = World::new();
        world.set_tick(1);

        let turret = world.spawn();
        world
            .set_local_transform(turret, LocalTransform::from_position(Vec3::ZERO))
            .unwrap();
        world
            .set_semantic_meta(
                turret,
                SemanticMeta {
                    name: "Turret".into(),
                    role: "hazard".into(),
                    slot_id: "slot://hazard/turret".into(),
                    volume_id: None,
                    blueprint_id: Some("bp/test_turret".into()),
                    config_refs: Vec::new(),
                },
            )
            .unwrap();

        let player = world.spawn();
        world.add_tag(player, "Player").unwrap();
        world
            .set_local_transform(player, LocalTransform::from_position(Vec3::new(0.0, 0.0, -5.0)))
            .unwrap();

        // Step 1: auto-attach & transition `turret` into `"Tracking"`, then save snapshot at tick 1.
        sync_blueprint_attachments(&world, &mut blueprints);
        let _ = blueprints.tick_all(&mut world, &physics, &configs, 1.0 / 60.0);
        assert_eq!(blueprints.runtime(turret).unwrap().current_state, "Tracking");
        world.commit_snapshot();

        // Step 2: despawn `turret` at tick 2 and step so `blueprints.runtimes` evicts `turret`.
        world.advance_tick();
        assert!(world.despawn(turret));
        sync_blueprint_attachments(&world, &mut blueprints);
        let _ = blueprints.tick_all(&mut world, &physics, &configs, 1.0 / 60.0);
        assert!(blueprints.runtime(turret).is_none());

        // Step 3: rewind to tick 1 and run `sync_blueprint_attachments` + `tick_all`:
        // `turret` MUST remain in `"Tracking"` (never overwritten back to `"Idle"`!).
        world.restore_snapshot(1).unwrap();
        sync_blueprint_attachments(&world, &mut blueprints);
        let _ = blueprints.tick_all(&mut world, &physics, &configs, 1.0 / 60.0);
        assert_eq!(
            blueprints.runtime(turret).unwrap().current_state,
            "Tracking"
        );
        assert_eq!(
            blueprints.runtime(turret).unwrap().blackboard.get("locked_on").copied(),
            Some(1.0)
        );
    }

    #[cfg(feature = "bus")]
    #[test]
    fn live_pie_instances_publish_to_bus_daemon_and_clear_on_stop() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sag_app_live_pie_bus_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut runner = EngineRunner::load(&tmp_dir, false).expect("load temp project");
        let addr = runner.start_bus_daemon().expect("start bus daemon");
        let tok = runner.daemon_session_token();

        let mut client =
            sag_bus::BusClient::connect_with_token(&addr.to_string(), tok).expect("connect client");
        client.set_agent_id("pie-inspector");
        let _ = client
            .call("connect", serde_json::json!({ "agent_id": "pie-inspector" }))
            .expect("connect handshake");
        assert_eq!(
            runner.daemon_primary_agent().as_deref(),
            Some("pie-inspector")
        );

        let report = runner
            .launch_pie(&PieLaunchConfig::default())
            .expect("launch PIE");
        assert_eq!(report.instances_spawned, vec![WorldInstanceId::PieStandalone]);

        for _ in 0..5 {
            runner.step_fixed(&InputFrame::default(), 1.0 / 60.0, true);
        }

        client.set_default_instance(Some("pie-standalone".to_string()));
        let pie_status = client
            .call("status", serde_json::json!({}))
            .expect("pie-standalone status");
        assert_eq!(pie_status["tick"], 5);
        assert_eq!(pie_status["instance"], "pie-standalone");

        // EditorAuthored must still be at tick 0!
        client.set_default_instance(Some("editor".to_string()));
        let ed_status = client
            .call("status", serde_json::json!({}))
            .expect("editor status");
        assert_eq!(ed_status["tick"], 0);

        runner.stop_pie();
        client.set_default_instance(Some("pie-standalone".to_string()));
        let stopped_err = client
            .call("status", serde_json::json!({}))
            .expect_err("pie-standalone must be cleared after stop_pie");
        assert!(stopped_err.to_string().contains("SAG_E028_INSTANCE_NOT_FOUND"));

        runner.stop_bus_daemon();
        sag_bus::remove_editor_lock_if_owned(&tmp_dir);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[cfg(feature = "bus")]
    #[test]
    fn concurrent_world_tx_during_active_cow_pie_isolates_pie_and_retains_editor_commit_on_stop() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sag_app_concurrent_pie_tx_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut runner = EngineRunner::load(&tmp_dir, false).expect("load temp project");
        // Seed a dynamic falling crate in EditorAuthored before launching PIE.
        {
            let mut rt_guard = runner.runtime.write();
            let rt = &mut *rt_guard;
            let dyn_id = rt.world.spawn();
            rt.world
                .set_local_transform(dyn_id, LocalTransform::from_position(Vec3::new(0.0, 6.0, 0.0)))
                .unwrap();
            rt.world
                .set_velocity(dyn_id, Velocity::default())
                .unwrap();
            rt.world
                .set_physics_body(
                    dyn_id,
                    PhysicsBody {
                        kind: BodyKind::Dynamic,
                        collider: sag_world::ColliderSpec::Box {
                            half_extents: Vec3::new(0.5, 0.5, 0.5),
                        },
                        ccd: false,
                    },
                )
                .unwrap();
            rt.physics.rebuild_from_world(&rt.world);
            rt.world.commit_snapshot();
        }

        let addr = runner.start_bus_daemon().expect("start bus daemon");
        let tok = runner.daemon_session_token();
        let mut client =
            sag_bus::BusClient::connect_with_token(&addr.to_string(), tok).expect("connect client");

        // Launch CoW PIE.
        let _ = runner
            .launch_pie(&PieLaunchConfig::default())
            .expect("launch PIE");
        let pie_entities_initial = runner
            .pie_manager
            .as_ref()
            .and_then(|wm| wm.instance(WorldInstanceId::PieStandalone))
            .unwrap()
            .entity_count();

        // While PIE is actively running, commit a background `world.tx` spawning a static obstacle
        // at (0.0, 4.0, 0.0) directly in the falling crate's path on `EditorAuthored`!
        let batch = sag_bus::CommandBatch {
            actor: sag_bus::ActorKind::ExternalAgent("cli".into()),
            reason: "Spawn static blocker on EditorAuthored during active PIE".to_string(),
            ops: vec![sag_bus::BusOp::SpawnEntity {
                name: "ConcurrentStaticBlocker".to_string(),
                role: "cover".to_string(),
                slot_id: String::new(),
                position: [0.0, 4.0, 0.0],
                rotation_deg: [0.0; 3],
                scale: [1.0, 1.0, 1.0],
                volume_id: None,
                blueprint_id: None,
                physics: Some(PhysicsBody {
                    kind: BodyKind::Static,
                    collider: sag_world::ColliderSpec::Box {
                        half_extents: Vec3::new(3.0, 0.5, 3.0),
                    },
                    ccd: false,
                }),
                health: None,
                tags: Vec::new(),
                persistent: true,
            }],
            ..sag_bus::CommandBatch::default()
        };
        let tx_res = client
            .call("world.tx", serde_json::to_value(&batch).unwrap())
            .expect("concurrent world.tx during PIE");
        let spawned_raw = tx_res["spawned_entities"][0].as_u64().expect("spawned entity id");

        // Step PIE 45 ticks (0.75 s): the PIE dynamic crate MUST fall unobstructed below y=3.5
        // (isolated from the background `EditorAuthored` static blocker) and PIE entity count must not change!
        for _ in 0..45 {
            runner.step_fixed(&InputFrame::default(), 1.0 / 60.0, false);
        }
        {
            let pie_w = runner
                .pie_manager
                .as_ref()
                .and_then(|wm| wm.instance(WorldInstanceId::PieStandalone))
                .unwrap();
            assert_eq!(pie_w.entity_count(), pie_entities_initial);
            assert!(
                !pie_w.is_alive(EntityId(spawned_raw)),
                "concurrent EditorAuthored spawn must never leak into active PIE fork"
            );
            // Dynamic crate in PIE fell freely below y=4.0 blocker!
            let crate_id = pie_w
                .entities()
                .into_iter()
                .find(|&id| pie_w.get_physics_body(id).is_some_and(|b| b.kind == BodyKind::Dynamic))
                .unwrap();
            let y_pie = pie_w.get_local_transform(crate_id).unwrap().position.y;
            assert!(
                y_pie < 3.0,
                "active PIE physics must remain isolated from EditorAuthored rebuilds (got y={y_pie})"
            );
        }

        // Stop PIE: EditorAuthored MUST retain the concurrent `world.tx` commit AND its physics collider,
        // while the EditorAuthored dynamic crate is still untouched at y = 6.0!
        runner.stop_pie();
        {
            let rt = runner.runtime.read();
            assert!(rt.world.is_alive(EntityId(spawned_raw)));
            assert_eq!(rt.physics.body_count(), 2);
            let crate_id = rt
                .world
                .entities()
                .into_iter()
                .find(|&id| {
                    rt.world
                        .get_physics_body(id)
                        .is_some_and(|b| b.kind == BodyKind::Dynamic)
                })
                .unwrap();
            let y_ed = rt.world.get_local_transform(crate_id).unwrap().position.y;
            assert!((y_ed - 6.0).abs() < 1e-5);
        }

        runner.stop_bus_daemon();
        sag_bus::remove_editor_lock_if_owned(&tmp_dir);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[cfg(all(not(feature = "wasm-plugins"), feature = "shipping-static"))]
    #[test]
    fn static_v2_sag_plugin_executes_directly_on_soa_columns() {
        use sag_sdk::prelude::*;

        #[sag_component(version = 1, replicate = "None")]
        #[repr(C)]
        #[derive(Copy, Default, PartialEq, Pod, Zeroable)]
        struct BoostMeter {
            pub charge: f32,
        }

        #[sag_system(group = "FixedSimPlugins", reads = [PawnInputState], writes = [BoostMeter])]
        fn exec_boost(
            ctx: &mut SagSystemCtx<'_>,
            inputs: &[PawnInputState],
            meters: &mut [BoostMeter],
        ) {
            for i in 0..ctx.len() {
                if inputs[i].is_pressed(ACTION_DASH) {
                    meters[i].charge += 2.5;
                }
            }
        }

        #[sag_plugin(name = "test_static_v2", version = "0.1.0")]
        #[derive(Default)]
        struct TestStaticPlugin;
        impl SagPlugin for TestStaticPlugin {
            fn manifest() -> PluginManifestDto {
                PluginManifestDto {
                    abi_version: sag_sdk::SAG_ABI_VERSION,
                    plugin_name: "test_static_v2".to_string(),
                    plugin_version: "0.1.0".to_string(),
                    components: vec![PluginComponentDecl::of::<BoostMeter>()],
                    configs: Vec::new(),
                    systems: vec![PluginSystemDecl::from_dag(exec_boost_dag_descriptor())],
                }
            }

            fn exec_system(
                system_idx: usize,
                ctx: &mut SagSystemCtx<'_>,
                cols: &mut [RawColBorrow],
            ) {
                if system_idx == 0 {
                    exec_boost_exec_columns(ctx, cols);
                }
            }
        }

        let mut world = World::new();
        let entry = StaticV2PluginEntry {
            manifest: TestStaticPlugin::manifest(),
            exec_fn: TestStaticPlugin::exec_system,
        };
        sync_static_manifest_into_world(&mut world, &entry.manifest);
        let boost_cid = world.component_registry().id_by_name("BoostMeter").unwrap();

        let p = world.spawn();
        world
            .set_player_controlled(p, PlayerControlled::default())
            .unwrap();
        world
            .set_pod_component(p, boost_cid, BoostMeter { charge: 1.0 })
            .unwrap();

        let configs = ConfigStore::new("configs");
        run_static_v2_plugins(
            &[entry],
            &mut world,
            &configs,
            ACTION_DASH,
            [0.0, 0.0, 1.0],
            1.0 / 60.0,
        );

        let after: &BoostMeter =
            sag_sdk::bytemuck::from_bytes(world.get_raw_pod_component(p, boost_cid).unwrap());
        assert!((after.charge - 3.5).abs() < 1e-5);
    }
}
