//! `sag-plugins` — Hybrid Tier-2 Plugin Runtime for Sagittarius Engine.
//!
//! Combines:
//! - [`WasmPluginInstance`] (`wasm_host`): `wasmtime` sandbox with per-tick CPU fuel limits
//!   and linear memory ceilings for safe AI-authored dev iteration.
//! - [`IncrementalWasmBuilder`] & [`scaffold_plugin`] (`builder`): fast incremental
//!   `wasm32-unknown-unknown` builds with structured JSON compiler diagnostics.
//! - [`PluginManager`] (`manager`): unified registry supporting atomic hot-swap with 60-tick
//!   forked-world smoke tests in dev mode and zero-overhead static native plugins in shipping builds.

pub mod builder;
pub mod error;
pub mod manager;
pub mod wasm_host;

pub use builder::{
    parse_cargo_json_messages, scaffold_plugin, IncrementalWasmBuilder, PluginBuildOutput,
};
pub use error::{PluginBuildDiagnostic, PluginError};
pub use manager::{
    sync_manifest_into_world, HotSwapReport, PluginManager, PluginRuntimeMode, PluginTickReport,
    DEFAULT_SMOKE_TEST_TICKS,
};
pub use wasm_host::{
    HostColumnBinding, WasmHostEngine, WasmPluginInstance, WasmSandboxLimits,
    DEFAULT_FUEL_PER_TICK, DEFAULT_MAX_MEMORY_BYTES,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use sag_config::{ConfigDocument, ConfigFieldDef, ConfigStore, ConfigValue};
    use sag_sdk::glam::Vec3;
    use sag_sdk::{EntityBatchRow, SagBatchPlugin, ACTION_DASH};
    use sag_world::{DashState, LocalTransform, Velocity, World};

    use super::*;
    use crate::wasm_host::{decode_row, encode_row};

    /// Valid WASM plugin implementing batched dash impulse + cooldown via the Sagittarius ABI.
    const GOOD_DASH_WASM_WAT: &str = r#"
(module
  (memory (export "memory") 1)
  (func (export "sag_alloc") (param $bytes i32) (result i32)
    (i32.const 1024)
  )
  (func (export "sag_plugin_tick") (param $ptr i32) (param $count i32) (result i32)
    (local $i i32)
    (local $row i32)
    (local $dirty i32)
    (local $speed f32)
    (local $cd f32)
    (local.set $i (i32.const 0))
    (local.set $dirty (i32.const 0))
    (block $break
      (loop $continue
        (br_if $break (i32.ge_u (local.get $i) (local.get $count)))
        (local.set $row
          (i32.add (local.get $ptr) (i32.mul (local.get $i) (i32.const 72)))
        )
        (if
          (i32.and
            (i32.and (i32.load offset=52 (local.get $row)) (i32.const 1))
            (f32.le (f32.load offset=32 (local.get $row)) (f32.const 0.0))
          )
          (then
            (local.set $speed (f32.load offset=56 (local.get $row)))
            (local.set $cd (f32.load offset=60 (local.get $row)))
            (f32.store offset=20 (local.get $row) (local.get $speed))
            (f32.store offset=32 (local.get $row) (local.get $cd))
            (f32.store offset=36 (local.get $row) (f32.const 0.18))
            (i32.store offset=68 (local.get $row) (i32.const 1))
            (local.set $dirty (i32.add (local.get $dirty) (i32.const 1)))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $continue)
      )
    )
    (local.get $dirty)
  )
)
"#;

    /// Malicious/buggy WASM plugin that enters an infinite loop inside `sag_plugin_tick`.
    const INFINITE_LOOP_WASM_WAT: &str = r#"
(module
  (memory (export "memory") 1)
  (func (export "sag_alloc") (param $bytes i32) (result i32)
    (i32.const 1024)
  )
  (func (export "sag_plugin_tick") (param $ptr i32) (param $count i32) (result i32)
    (loop $spin
      (br $spin)
    )
    (i32.const 0)
  )
)
"#;

    /// Buggy WASM plugin that panics / executes `unreachable` inside `sag_plugin_tick`.
    const UNREACHABLE_TRAP_WASM_WAT: &str = r#"
(module
  (memory (export "memory") 1)
  (func (export "sag_alloc") (param $bytes i32) (result i32)
    (i32.const 1024)
  )
  (func (export "sag_plugin_tick") (param $ptr i32) (param $count i32) (result i32)
    (unreachable)
  )
)
"#;

    /// WASM plugin requesting 600 linear memory pages (~37.5 MiB), exceeding default 32 MiB cap.
    const EXCESSIVE_MEMORY_WASM_WAT: &str = r#"
(module
  (memory (export "memory") 600)
  (func (export "sag_alloc") (param $bytes i32) (result i32)
    (i32.const 1024)
  )
  (func (export "sag_plugin_tick") (param $ptr i32) (param $count i32) (result i32)
    (i32.const 0)
  )
)
"#;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sag_plugins_test_{prefix}_{}_{}",
                std::process::id(),
                id
            ));
            std::fs::create_dir_all(&path).expect("failed to create temp test dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct NativeTestDashPlugin;

    impl SagBatchPlugin for NativeTestDashPlugin {
        fn name(&self) -> &'static str {
            "native_dash"
        }

        fn tick_batch(&mut self, rows: &mut [EntityBatchRow]) {
            for row in rows.iter_mut() {
                row.dash_remaining_cd = (row.dash_remaining_cd - row.dt).max(0.0);
                row.dash_active_timer = (row.dash_active_timer - row.dt).max(0.0);
                if row.has_action(ACTION_DASH) && row.dash_remaining_cd <= 0.0 {
                    let dir = Vec3::from_array(row.move_dir);
                    let norm = if dir.length_squared() > 1e-6 {
                        dir.normalize()
                    } else {
                        Vec3::Z
                    };
                    row.vel = (norm * row.impulse_speed).to_array();
                    row.dash_remaining_cd = row.cooldown_sec;
                    row.dash_active_timer = 0.18;
                    row.mark_dirty();
                }
            }
        }
    }

    fn sample_dash_configs() -> ConfigStore {
        let mut store = ConfigStore::new(std::env::temp_dir().join("sag_plugins_unused_cfg"));
        let mut fields = BTreeMap::new();
        fields.insert(
            "impulse_speed".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(28.0),
                default_value: ConfigValue::Float(28.0),
                min: Some(5.0),
                max: Some(40.0),
                unit: Some("m/s".to_string()),
                description: "Dash burst speed".to_string(),
                human_tuned: false,
            },
        );
        fields.insert(
            "cooldown_sec".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(1.5),
                default_value: ConfigValue::Float(1.5),
                min: Some(0.1),
                max: Some(5.0),
                unit: Some("s".to_string()),
                description: "Dash cooldown".to_string(),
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

    fn world_with_player() -> (World, sag_world::EntityId) {
        let mut world = World::new();
        let player = world.spawn();
        world
            .set_local_transform(player, LocalTransform::from_position(Vec3::new(1.0, 2.0, 3.0)))
            .unwrap();
        world.set_velocity(player, Velocity::default()).unwrap();
        world.set_dash_state(player, DashState::default()).unwrap();
        (world, player)
    }

    #[test]
    fn entity_batch_row_wire_codec_round_trips_exact_layout() {
        assert_eq!(EntityBatchRow::SIZE_BYTES, 72);
        let original = EntityBatchRow {
            entity_id: 0x0123_4567_89AB_CDEF,
            pos: [1.5, -2.25, 3.75],
            vel: [10.0, 0.0, -5.5],
            dash_remaining_cd: 0.75,
            dash_active_timer: 0.18,
            move_dir: [0.6, 0.0, 0.8],
            action_bits: ACTION_DASH,
            impulse_speed: 24.0,
            cooldown_sec: 1.25,
            dt: 1.0 / 60.0,
            dirty: 1,
        };
        let mut buf = [0u8; EntityBatchRow::SIZE_BYTES];
        encode_row(&original, &mut buf);
        let decoded = decode_row(&buf);
        assert_eq!(decoded, original);
    }

    #[test]
    fn wasm_host_executes_valid_plugin_and_tracks_fuel_and_hash() {
        let mut instance = WasmPluginInstance::from_bytes(
            "good_dash",
            GOOD_DASH_WASM_WAT.as_bytes(),
            WasmSandboxLimits::default(),
        )
        .expect("valid WAT should instantiate");

        assert_eq!(
            instance.wasm_hash(),
            *blake3::hash(GOOD_DASH_WASM_WAT.as_bytes()).as_bytes()
        );

        let mut rows = [EntityBatchRow {
            entity_id: 42,
            action_bits: ACTION_DASH,
            impulse_speed: 30.0,
            cooldown_sec: 2.0,
            dt: 1.0 / 60.0,
            ..Default::default()
        }];

        let dirty = instance.tick_batch(&mut rows).expect("tick should succeed");
        assert_eq!(dirty, 1);
        assert!(instance.last_fuel_used() > 0);
        assert!(rows[0].is_dirty());
        assert!((rows[0].vel[0] - 30.0).abs() < 1e-5);
        assert!((rows[0].dash_remaining_cd - 2.0).abs() < 1e-5);
        assert!((rows[0].dash_active_timer - 0.18).abs() < 1e-5);
    }

    #[test]
    fn wasm_fuel_exhaustion_traps_cleanly_and_hot_swap_rolls_back() {
        let (mut world, player) = world_with_player();
        let configs = sample_dash_configs();
        let limits = WasmSandboxLimits {
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            fuel_per_tick: 50_000,
        };
        let mut manager = PluginManager::with_limits(PluginRuntimeMode::WasmSandbox, limits);

        // 1. Hot-swap a valid plugin first and verify it becomes live.
        let report = manager
            .hot_swap_wasm("dash_plugin", GOOD_DASH_WASM_WAT.as_bytes(), &world, &configs)
            .expect("good WASM plugin should pass 60-tick smoke test");
        assert_eq!(report.plugin_name, "dash_plugin");
        assert!(!report.replaced_existing);
        assert_eq!(report.smoke_test_ticks, DEFAULT_SMOKE_TEST_TICKS);
        assert!(report.max_fuel_used > 0);
        let original_hash = report.wasm_hash;

        // 2. Attempt to hot-swap an infinite-loop WASM plugin -> MUST fail with FuelExhausted
        //    and leave the previous live plugin completely untouched!
        let err = manager
            .hot_swap_wasm(
                "dash_plugin",
                INFINITE_LOOP_WASM_WAT.as_bytes(),
                &world,
                &configs,
            )
            .unwrap_err();
        assert!(
            matches!(err, PluginError::FuelExhausted),
            "expected FuelExhausted, got {err:?}"
        );
        assert_eq!(
            manager.wasm_plugin("dash_plugin").unwrap().wasm_hash(),
            original_hash,
            "previous live plugin must remain active after failed hot-swap"
        );

        // 3. Also verify panic/`unreachable` trap aborts hot-swap cleanly and preserves live plugin.
        let trap_err = manager
            .hot_swap_wasm(
                "dash_plugin",
                UNREACHABLE_TRAP_WASM_WAT.as_bytes(),
                &world,
                &configs,
            )
            .unwrap_err();
        assert!(
            matches!(trap_err, PluginError::Trap(_)),
            "expected Trap, got {trap_err:?}"
        );
        assert_eq!(
            manager.wasm_plugin("dash_plugin").unwrap().wasm_hash(),
            original_hash
        );

        // 4. Verify live world was untouched by smoke tests and still executes the healthy plugin!
        assert_eq!(world.get_velocity(player).unwrap().linear, Vec3::ZERO);
        let tick_reports = manager.tick_all(
            &mut world,
            &configs,
            ACTION_DASH,
            [1.0, 0.0, 0.0],
            1.0 / 60.0,
        );
        assert_eq!(tick_reports.len(), 1);
        assert!(tick_reports[0].trapped.is_none());
        assert_eq!(tick_reports[0].dirty_rows, 1);
        assert!(tick_reports[0].fuel_used > 0);

        let vel = world.get_velocity(player).unwrap().linear;
        assert!((vel.x - 28.0).abs() < 1e-4);
        let dash = world.get_dash_state(player).unwrap();
        assert!((dash.remaining_cd - 1.5).abs() < 1e-5);
        assert!((dash.active_timer - 0.18).abs() < 1e-5);
    }

    #[test]
    fn wasm_memory_limit_rejects_oversized_module_without_crashing_host() {
        let res = WasmPluginInstance::from_bytes(
            "mem_hog",
            EXCESSIVE_MEMORY_WASM_WAT.as_bytes(),
            WasmSandboxLimits::default(),
        );
        let err = match res {
            Err(e) => e,
            Ok(_) => panic!("expected memory limit violation error"),
        };
        assert!(
            matches!(err, PluginError::Trap(_)),
            "expected Trap for memory limit violation, got {err:?}"
        );
    }

    #[test]
    fn static_native_plugin_ticks_world_entities_deterministically() {
        let (mut world, player) = world_with_player();
        let configs = sample_dash_configs();

        // Add a non-dash static obstacle to ensure it is unaffected.
        let wall = world.spawn();
        world
            .set_local_transform(wall, LocalTransform::from_position(Vec3::new(5.0, 0.0, 0.0)))
            .unwrap();

        let mut manager = PluginManager::new(PluginRuntimeMode::StaticNative);
        manager.register_native(Box::new(NativeTestDashPlugin));
        assert_eq!(manager.active_plugin_names(), vec!["native_dash"]);

        let reports = manager.tick_all(
            &mut world,
            &configs,
            ACTION_DASH,
            [0.0, 0.0, 5.0],
            1.0 / 60.0,
        );
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].mode, PluginRuntimeMode::StaticNative);
        assert_eq!(reports[0].rows_processed, 1);
        assert_eq!(reports[0].dirty_rows, 1);
        assert_eq!(reports[0].fuel_used, 0);
        assert!(reports[0].trapped.is_none());

        let vel = world.get_velocity(player).unwrap().linear;
        assert!((vel.z - 28.0).abs() < 1e-4);
        assert!((world.get_dash_state(player).unwrap().remaining_cd - 1.5).abs() < 1e-5);
        assert_eq!(
            world.get_local_transform(wall).unwrap().position,
            Vec3::new(5.0, 0.0, 0.0)
        );
    }

    #[test]
    fn cargo_json_diagnostic_parser_extracts_errors_and_wasm_artifact() {
        let sample_stdout = r#"{"reason":"compiler-message","package_id":"demo 0.1.0","message":{"rendered":"error[E0308]: mismatched types\n","message":"mismatched types","code":{"code":"E0308","explanation":null},"level":"error","spans":[{"file_name":"src/lib.rs","line_start":42,"column_start":12,"is_primary":true}]}}
{"reason":"compiler-artifact","package_id":"demo 0.1.0","filenames":["/tmp/cache/wasm32-unknown-unknown/release/demo.wasm"]}
not json noise line
"#;

        let (diags, artifact) = parse_cargo_json_messages(sample_stdout);
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].level, "error");
        assert_eq!(diags[0].message, "mismatched types");
        assert_eq!(diags[0].code.as_deref(), Some("E0308"));
        assert_eq!(diags[0].file.as_deref(), Some("src/lib.rs"));
        assert_eq!(diags[0].line, Some(42));
        assert_eq!(diags[0].column, Some(12));
        assert_eq!(
            artifact,
            Some(PathBuf::from(
                "/tmp/cache/wasm32-unknown-unknown/release/demo.wasm"
            ))
        );
    }

    #[test]
    fn scaffold_plugin_generates_valid_tier2_crate_and_rejects_bad_names() {
        let dir = TempDir::new("scaffold");
        assert!(matches!(
            scaffold_plugin(&dir.path, "123_invalid"),
            Err(PluginError::InvalidPluginName(_))
        ));
        assert!(matches!(
            scaffold_plugin(&dir.path, ""),
            Err(PluginError::InvalidPluginName(_))
        ));

        let created = scaffold_plugin(&dir.path, "grapple_hook").expect("scaffold should succeed");
        assert_eq!(created, dir.path.join("grapple_hook"));

        let cargo_toml = std::fs::read_to_string(created.join("Cargo.toml")).unwrap();
        assert!(cargo_toml.contains("crate-type = [\"cdylib\", \"rlib\"]"));
        assert!(cargo_toml.contains("sag-sdk = { workspace = true }"));

        let lib_rs = std::fs::read_to_string(created.join("src").join("lib.rs")).unwrap();
        assert!(lib_rs.contains("use sag_sdk::prelude::*;"));
        assert!(lib_rs.contains("pub struct GrappleHookPlugin"));
        assert!(lib_rs.contains("impl SagPlugin for GrappleHookPlugin"));
        assert!(lib_rs.contains("export_sag_plugin!(GrappleHookPlugin);"));

        // Duplicate scaffold rejected cleanly
        assert!(matches!(
            scaffold_plugin(&dir.path, "grapple_hook"),
            Err(PluginError::AlreadyExists(_))
        ));
    }

    #[test]
    fn v2_column_window_wasm_build_aot_cache_and_custom_pod_component_execution() {
        use sag_sdk::prelude::*;

        // 1. Custom dynamic `#[sag_component]` (`ComponentId >= 12`) executed via stateless `SagPlugin`!
        #[sag_component(version = 1, replicate = "ServerAuthoritative")]
        #[repr(C)]
        #[derive(Copy, Default, PartialEq, Pod, Zeroable)]
        pub struct ShieldPool {
            pub charge: f32,
            pub max_charge: f32,
        }

        #[sag_system(group = "FixedSimPlugins", writes = [ShieldPool])]
        pub fn regen_shields(ctx: &mut SagSystemCtx<'_>, shields: &mut [ShieldPool]) {
            let dt = ctx.fixed_dt();
            for s in shields.iter_mut() {
                s.charge = (s.charge + 10.0 * dt).min(s.max_charge);
            }
        }

        #[sag_plugin(name = "shield_regen", version = "0.1.0")]
        pub struct ShieldRegenPlugin;

        impl SagPlugin for ShieldRegenPlugin {
            fn manifest() -> PluginManifestDto {
                PluginManifestDto {
                    abi_version: sag_sdk::SAG_ABI_VERSION,
                    plugin_name: Self::PLUGIN_NAME.to_string(),
                    plugin_version: Self::PLUGIN_VERSION.to_string(),
                    components: vec![PluginComponentDecl::of::<ShieldPool>()],
                    configs: Vec::new(),
                    systems: vec![PluginSystemDecl::from_dag(regen_shields_dag_descriptor())],
                }
            }

            fn exec_system(
                system_idx: usize,
                ctx: &mut SagSystemCtx<'_>,
                cols: &mut [RawColBorrow],
            ) {
                if system_idx == 0 {
                    regen_shields_exec_columns(ctx, cols);
                }
            }
        }

        let mut custom_world = World::new();
        let mut static_mgr = PluginManager::new(PluginRuntimeMode::StaticNative);
        static_mgr.register_sag_plugin::<ShieldRegenPlugin>(&mut custom_world);

        let shield_cid = custom_world
            .component_registry()
            .id_by_name("ShieldPool")
            .expect("ShieldPool auto-registered");
        assert!(shield_cid.0 >= sag_world::FIRST_DYNAMIC_COMPONENT_ID);

        let hero = custom_world.spawn();
        custom_world
            .set_pod_component(
                hero,
                shield_cid,
                ShieldPool {
                    charge: 25.0,
                    max_charge: 100.0,
                },
            )
            .unwrap();

        let cfg_empty = sample_dash_configs();
        let st_reports = static_mgr.tick_all(&mut custom_world, &cfg_empty, 0, [0.0; 3], 0.5);
        assert_eq!(st_reports.len(), 1);
        assert_eq!(st_reports[0].rows_processed, 1);
        let updated_shield = custom_world
            .get_pod_component::<ShieldPool>(hero, shield_cid)
            .unwrap();
        assert!((updated_shield.charge - 30.0).abs() < 1e-4);

        // 2. Real `wasm32-unknown-unknown` build of `samples/arena_proving_ground/plugins/player_dash`
        //    + `.cwasm` AOT precompilation cache + 64 KiB `SagColumnView` execution!
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let player_dash_dir = workspace_root
            .join("samples")
            .join("arena_proving_ground")
            .join("plugins")
            .join("player_dash");
        let shared_wasm_target = workspace_root.join(".sag_cache").join("test_wasm_target");
        let aot_dir = TempDir::new("aot_cwasm");

        let builder = IncrementalWasmBuilder::new(&shared_wasm_target);
        let built = builder
            .build_plugin(&player_dash_dir)
            .expect("player_dash must compile cleanly to wasm32-unknown-unknown");
        assert!(!built.wasm_bytes.is_empty());

        let (mut world, player) = world_with_player();
        world
            .set_pawn_input(player, PawnInputState::default())
            .unwrap();
        let configs = sample_dash_configs();

        let mut wasm_mgr = PluginManager::new(PluginRuntimeMode::WasmSandbox);
        wasm_mgr.set_aot_cache_dir(&aot_dir.path);

        let swap = wasm_mgr
            .hot_swap_wasm("player_dash", &built.wasm_bytes, &world, &configs)
            .expect("v2 SagColumnView WASM plugin must pass 60-tick smoke test");
        assert_eq!(swap.smoke_test_ticks, DEFAULT_SMOKE_TEST_TICKS);
        assert!(
            wasm_mgr
                .wasm_plugin("player_dash")
                .unwrap()
                .is_v2_column_abi(),
            "player_dash.wasm must negotiate v2 SagColumnView 64 KiB window ABI"
        );

        // Verify `.cwasm` AOT cache file was written to disk!
        let cwasm_count = std::fs::read_dir(&aot_dir.path)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("cwasm"))
            .count();
        assert_eq!(cwasm_count, 1, "expected 1 precompiled .cwasm artifact");

        // Execute live tick with ACTION_DASH along +X -> velocity becomes 28.0, cooldown becomes 1.5!
        let reports = wasm_mgr.tick_all(
            &mut world,
            &configs,
            ACTION_DASH,
            [1.0, 0.0, 0.0],
            1.0 / 60.0,
        );
        assert_eq!(reports.len(), 1);
        assert!(reports[0].trapped.is_none());
        assert_eq!(reports[0].rows_processed, 1);
        assert!(reports[0].dirty_rows >= 1);
        assert!(reports[0].fuel_used > 0);

        let vel = world.get_velocity(player).unwrap().linear;
        assert!((vel.x - 28.0).abs() < 1e-4, "expected vx=28.0, got {vel:?}");
        let ds = world.get_dash_state(player).unwrap();
        assert!((ds.remaining_cd - 1.5).abs() < 1e-4);
        assert!((ds.active_timer - 0.18).abs() < 1e-4);
    }

    #[test]
    fn epoch_watchdog_interrupts_unfueled_loop_and_static_native_handles_64b_simd_alignment() {
        use sag_sdk::prelude::*;

        // 1. Even with `fuel_per_tick = u64::MAX` (infinite fuel), the 25ms cooperative
        //    `EpochWatchdog` thread interrupts an infinite WASM loop cleanly without hanging!
        let unfueled_limits = WasmSandboxLimits {
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            fuel_per_tick: u64::MAX,
        };
        let mut rogue = WasmPluginInstance::from_bytes(
            "rogue_spin",
            INFINITE_LOOP_WASM_WAT.as_bytes(),
            unfueled_limits,
        )
        .expect("instantiate rogue WAT");
        let mut dummy_rows = [EntityBatchRow {
            entity_id: 1,
            dt: 1.0 / 60.0,
            ..Default::default()
        }];
        let t0 = std::time::Instant::now();
        let err = rogue
            .tick_batch(&mut dummy_rows)
            .expect_err("EpochWatchdog must interrupt infinite loop even with u64::MAX fuel");
        assert!(
            matches!(err, PluginError::Trap(_)),
            "expected epoch interrupt Trap, got {err:?}"
        );
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "EpochWatchdog took too long: {:?}",
            t0.elapsed()
        );

        // 2. 64-byte-aligned SIMD component (`#[repr(C, align(64))]`) executes zero-copy directly
        //    on `SlabPageStorage` in `StaticNative` without misaligned `RawColBorrow` panics!
        #[sag_component(version = 1, replicate = "None")]
        #[repr(C, align(64))]
        #[derive(Copy, PartialEq, Pod, Zeroable)]
        pub struct SimdWave64 {
            pub lanes: [f32; 16],
        }
        impl Default for SimdWave64 {
            fn default() -> Self {
                Self { lanes: [0.0; 16] }
            }
        }

        #[sag_system(group = "FixedSimPlugins", reads = [GlobalTransform], writes = [SimdWave64])]
        pub fn step_simd_wave(
            ctx: &mut SagSystemCtx<'_>,
            globals: &[sag_world::GlobalTransform],
            waves: &mut [SimdWave64],
        ) {
            assert_eq!((globals.as_ptr() as usize) % 16, 0);
            assert_eq!((waves.as_ptr() as usize) % 64, 0);
            let dt = ctx.fixed_dt();
            for (gt, w) in globals.iter().zip(waves.iter_mut()) {
                w.lanes[0] += gt.matrix.w_axis.x * dt;
            }
        }

        #[sag_plugin(name = "simd_wave_test", version = "0.1.0")]
        pub struct SimdWavePlugin;
        impl SagPlugin for SimdWavePlugin {
            fn manifest() -> PluginManifestDto {
                PluginManifestDto {
                    abi_version: sag_sdk::SAG_ABI_VERSION,
                    plugin_name: Self::PLUGIN_NAME.to_string(),
                    plugin_version: Self::PLUGIN_VERSION.to_string(),
                    components: vec![PluginComponentDecl::of::<SimdWave64>()],
                    configs: Vec::new(),
                    systems: vec![PluginSystemDecl::from_dag(step_simd_wave_dag_descriptor())],
                }
            }
            fn exec_system(
                system_idx: usize,
                ctx: &mut SagSystemCtx<'_>,
                cols: &mut [RawColBorrow],
            ) {
                if system_idx == 0 {
                    step_simd_wave_exec_columns(ctx, cols);
                }
            }
        }

        let mut world = World::new();
        let mut mgr = PluginManager::new(PluginRuntimeMode::StaticNative);
        mgr.register_sag_plugin::<SimdWavePlugin>(&mut world);
        let wave_cid = world
            .component_registry()
            .id_by_name("SimdWave64")
            .unwrap();
        let e = world.spawn();
        world
            .set_global_transform(
                e,
                sag_world::GlobalTransform {
                    matrix: sag_sdk::glam::Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
                },
            )
            .unwrap();
        world
            .set_pod_component(e, wave_cid, SimdWave64::default())
            .unwrap();

        let cfg = sample_dash_configs();
        let rep = mgr.tick_all(&mut world, &cfg, 0, [0.0; 3], 0.5);
        assert_eq!(rep[0].rows_processed, 1);
        assert!(
            (world.get_pod_component::<SimdWave64>(e, wave_cid).unwrap().lanes[0] - 5.0).abs()
                < 1e-5
        );
    }

    #[test]
    fn real_arena_proving_ground_dash_and_live_native_dylib_and_wide64k_subwindow_and_cow_rollback()
    {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let sample_root = workspace_root.join("samples").join("arena_proving_ground");
        let player_dash_dir = sample_root.join("plugins").join("player_dash");
        let shared_wasm_target = workspace_root.join(".sag_cache").join("test_wasm_target");

        // 1. Load REAL `arena_01.ron` + REAL `configs/dash.ron` (`dash_distance: 5.5`,
        //    `dash_duration: 0.18`, `dash_cooldown: 1.1`) and run `player_dash.wasm`!
        let mut arena_world =
            sag_world::load_level_ron(sample_root.join("world").join("levels").join("arena_01.ron"))
                .expect("load real arena_01.ron");
        let mut arena_configs = ConfigStore::new(sample_root.join("configs"));
        assert!(arena_configs.load_dir().expect("load sample configs") >= 1);

        let player_id = arena_world
            .entities()
            .into_iter()
            .find(|&id| arena_world.get_player_controlled(id).is_some())
            .expect("Player entity in arena_01.ron");
        // Notice `arena_01.ron` does NOT have `PawnInputState` attached on disk!
        assert!(arena_world.get_pawn_input(player_id).is_none());

        let builder = IncrementalWasmBuilder::new(&shared_wasm_target);
        let built_dash = builder
            .build_plugin(&player_dash_dir)
            .expect("build player_dash.wasm");

        let mut arena_mgr = PluginManager::new(PluginRuntimeMode::WasmSandbox);
        arena_mgr
            .hot_swap_wasm("player_dash", &built_dash.wasm_bytes, &arena_world, &arena_configs)
            .expect("hot-swap player_dash onto real arena_01 world");

        let dash_reports = arena_mgr.tick_all(
            &mut arena_world,
            &arena_configs,
            ACTION_DASH,
            [0.0, 0.0, 1.0],
            1.0 / 60.0,
        );
        assert_eq!(dash_reports.len(), 1);
        assert_eq!(
            dash_reports[0].rows_processed, 1,
            "PawnInputState must auto-attach to PlayerControlled entities in arena_01.ron!"
        );
        let expected_speed = 5.5_f32 / 0.18_f32;
        let player_vel = arena_world.get_velocity(player_id).unwrap().linear;
        assert!(
            (player_vel.z - expected_speed).abs() < 1e-2,
            "expected impulse_speed ~{expected_speed} from real dash.ron, got {player_vel:?}"
        );
        let player_ds = arena_world.get_dash_state(player_id).unwrap();
        assert!(
            (player_ds.remaining_cd - 1.1).abs() < 1e-4,
            "expected cooldown_sec=1.1 from real dash.ron, got {}",
            player_ds.remaining_cd
        );

        // 2. Build an adversarial v2 plugin crate to BOTH `wasm32-unknown-unknown` AND host native `.dll` (`cdylib`)
        //    testing:
        //    (a) `Wide64K` (`> 64 KiB` queried columns in 1 chunk) automatic sub-windowing in `WasmSandbox`,
        //    (b) mid-tick WASM trap (`action_bits == 0xBAD0`) CoW rollback of earlier chunks, and
        //    (c) live `NativeDylib` `.dll` shadow-copy load, execution, mid-tick `panic!` `catch_unwind` + CoW rollback,
        //        and shadow `.dll` file deletion on `Drop`!
        let adv_dir = TempDir::new("adv_plugin");
        std::fs::create_dir_all(adv_dir.path.join("src")).unwrap();
        let sdk_path_toml = workspace_root
            .join("crates")
            .join("sag-sdk")
            .display()
            .to_string()
            .replace('\\', "/");
        std::fs::write(
            adv_dir.path.join("Cargo.toml"),
            format!(
                r#"[package]
name = "adv_probe"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
sag-sdk = {{ path = "{sdk_path_toml}" }}

[workspace]
"#
            ),
        )
        .unwrap();
        std::fs::copy(
            workspace_root.join("Cargo.lock"),
            adv_dir.path.join("Cargo.lock"),
        )
        .unwrap();
        std::fs::write(
            adv_dir.path.join("src").join("lib.rs"),
            r#"use sag_sdk::prelude::*;

#[sag_component(version = 1, replicate = "None")]
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct WidePayloadA {
    pub data: [[f32; 32]; 2], // 256 B
}

#[sag_component(version = 1, replicate = "None")]
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct WidePayloadB {
    pub data: [[f32; 32]; 2], // 256 B -> 512 B + 28 B PawnInputState = 540 B/row!
}

#[sag_system(
    group = "FixedSimPlugins",
    reads = [PawnInputState, WidePayloadA],
    writes = [WidePayloadB]
)]
pub fn step_wide(
    _ctx: &mut SagSystemCtx<'_>,
    inputs: &[PawnInputState],
    src_a: &[WidePayloadA],
    dst_b: &mut [WidePayloadB],
) {
    for ((inp, a), b) in inputs.iter().zip(src_a.iter()).zip(dst_b.iter_mut()) {
        // Mutate BEFORE checking panic trigger on later chunk/sub-window to verify CoW rollback!
        if a.data[0][0] < 0.0 && inp.action_bits == 0xBAD0 {
            panic!("deliberate second-chunk fault after mutating first chunk");
        }
        b.data[0][0] = a.data[0][0] + 10.0;
        b.data[1][31] = a.data[1][31] + 1.0;
    }
}

#[sag_plugin(name = "adv_probe", version = "0.1.0")]
pub struct AdvProbePlugin;

impl SagPlugin for AdvProbePlugin {
    fn manifest() -> PluginManifestDto {
        PluginManifestDto {
            abi_version: sag_sdk::SAG_ABI_VERSION,
            plugin_name: Self::PLUGIN_NAME.to_string(),
            plugin_version: Self::PLUGIN_VERSION.to_string(),
            components: vec![
                PluginComponentDecl::of::<WidePayloadA>(),
                PluginComponentDecl::of::<WidePayloadB>(),
            ],
            configs: Vec::new(),
            systems: vec![PluginSystemDecl::from_dag(step_wide_dag_descriptor())],
        }
    }

    fn exec_system(system_idx: usize, ctx: &mut SagSystemCtx<'_>, cols: &mut [RawColBorrow]) {
        if system_idx == 0 {
            step_wide_exec_columns(ctx, cols);
        }
    }
}

export_sag_plugin!(AdvProbePlugin);
"#,
        )
        .unwrap();

        // Build `adv_probe.wasm`
        let built_adv_wasm = builder
            .build_plugin(&adv_dir.path)
            .expect("build adv_probe.wasm");

        let mut wide_world = World::new();
        let mut wasm_mgr = PluginManager::new(PluginRuntimeMode::WasmSandbox);
        wasm_mgr.set_smoke_test_ticks(2);
        wasm_mgr
            .hot_swap_wasm("adv_probe", &built_adv_wasm.wasm_bytes, &wide_world, &arena_configs)
            .expect("hot-swap adv_probe.wasm");
        wasm_mgr.sync_wasm_schemas_into_world("adv_probe", &mut wide_world);

        let cid_inp = wide_world
            .component_registry()
            .id_by_name("PawnInputState")
            .unwrap();
        let cid_a = wide_world
            .component_registry()
            .id_by_name("WidePayloadA")
            .unwrap();
        let cid_b = wide_world
            .component_registry()
            .id_by_name("WidePayloadB")
            .unwrap();

        // Spawn 200 entities (`200 * 540 B = 108,000 B > 64 KiB` across `Wide64K` chunks + sub-windows!)
        let spawned = wide_world.spawn_batch_with_signature(200, &[cid_inp, cid_a, cid_b]);
        for (idx, &eid) in spawned.iter().enumerate() {
            let mut a = [0.0f32; 128];
            // Mark the last entity negative so `action_bits == 0xBAD0` traps AFTER mutating chunk 0!
            a[0] = if idx == 199 { -5.0 } else { idx as f32 };
            a[63] = 2.0;
            wide_world
                .set_raw_pod_component(eid, cid_a, bytemuck::cast_slice(&a[..64]))
                .unwrap();
        }

        // (a) Healthy `Wide64K` multi-window execution processes all 200 rows!
        let rep_ok = wasm_mgr.tick_all(&mut wide_world, &arena_configs, 0, [0.0; 3], 1.0 / 60.0);
        assert!(rep_ok[0].trapped.is_none(), "unexpected trap: {:?}", rep_ok[0]);
        assert_eq!(rep_ok[0].rows_processed, 200);
        let first_b = wide_world.get_raw_pod_component(spawned[0], cid_b).unwrap();
        let first_b_f0 = f32::from_le_bytes(first_b[0..4].try_into().unwrap());
        assert!((first_b_f0 - 10.0).abs() < 1e-5);
        let last_b = wide_world.get_raw_pod_component(spawned[199], cid_b).unwrap();
        let last_b_f0 = f32::from_le_bytes(last_b[0..4].try_into().unwrap());
        assert!((last_b_f0 - 5.0).abs() < 1e-5);

        // Reset `WidePayloadB[0]` to `77.0` on entity 0, then trigger `0xBAD0` trap on entity 199:
        // entity 0 in chunk 0 MUST roll back to `77.0` via CoW!
        let mut marker_b = [0.0f32; 64];
        marker_b[0] = 77.0;
        wide_world
            .set_raw_pod_component(spawned[0], cid_b, bytemuck::cast_slice(&marker_b))
            .unwrap();
        let hash_pre_wasm_trap = wide_world.state_hash();

        let rep_trap =
            wasm_mgr.tick_all(&mut wide_world, &arena_configs, 0xBAD0, [0.0; 3], 1.0 / 60.0);
        assert!(rep_trap[0].trapped.is_some());
        assert_eq!(
            wide_world.state_hash(),
            hash_pre_wasm_trap,
            "mid-tick WASM trap must roll back earlier chunk mutations via CoW!"
        );

        // (c) Compile `adv_probe` as a REAL host native dynamic library (`.dll` / `.so` / `.dylib`)
        //     and test `PluginManager::hot_swap_dylib` + `NativeDylib` execution + panic CoW rollback!
        let shared_dylib_target = workspace_root.join(".sag_cache").join("test_dylib_target");
        let mut dylib_cmd = std::process::Command::new("cargo");
        dylib_cmd
            .arg("build")
            .arg("--manifest-path")
            .arg(adv_dir.path.join("Cargo.toml"))
            .arg("--target-dir")
            .arg(&shared_dylib_target)
            .arg("--offline");
        #[cfg(target_os = "windows")]
        crate::builder::apply_windows_msvc_env(&mut dylib_cmd);

        let dylib_out = dylib_cmd.output().expect("spawn cargo build for host cdylib");
        assert!(
            dylib_out.status.success(),
            "host cdylib build failed:\n{}",
            String::from_utf8_lossy(&dylib_out.stderr)
        );

        let dylib_filename = if cfg!(target_os = "windows") {
            "adv_probe.dll"
        } else if cfg!(target_os = "macos") {
            "libadv_probe.dylib"
        } else {
            "libadv_probe.so"
        };
        let built_dylib_path = shared_dylib_target.join("debug").join(dylib_filename);
        assert!(
            built_dylib_path.is_file(),
            "expected compiled cdylib at {}",
            built_dylib_path.display()
        );

        let mut dylib_world = World::new();
        let shadow_dir = std::env::temp_dir().join("sag_dylib_shadows");
        let shadows_before: std::collections::BTreeSet<PathBuf> = std::fs::read_dir(&shadow_dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .collect();

        {
            let mut dylib_mgr = PluginManager::new(PluginRuntimeMode::NativeDylib);
            let manifest = dylib_mgr
                .hot_swap_dylib("adv_probe", &built_dylib_path, &mut dylib_world)
                .expect("live NativeDylib hot_swap_dylib must succeed");
            assert_eq!(manifest.plugin_name, "adv_probe");

            let shadows_live: Vec<PathBuf> = std::fs::read_dir(&shadow_dir)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .filter(|p| !shadows_before.contains(p))
                .collect();
            assert_eq!(shadows_live.len(), 1, "shadow cdylib must exist while loaded");

            let d_inp = dylib_world
                .component_registry()
                .id_by_name("PawnInputState")
                .unwrap();
            let d_a = dylib_world
                .component_registry()
                .id_by_name("WidePayloadA")
                .unwrap();
            let d_b = dylib_world
                .component_registry()
                .id_by_name("WidePayloadB")
                .unwrap();
            let d_ents = dylib_world.spawn_batch_with_signature(150, &[d_inp, d_a, d_b]);
            for (idx, &eid) in d_ents.iter().enumerate() {
                let mut a = [0.0f32; 64];
                a[0] = if idx == 149 { -3.0 } else { 5.0 };
                dylib_world
                    .set_raw_pod_component(eid, d_a, bytemuck::cast_slice(&a))
                    .unwrap();
            }

            // Healthy NativeDylib tick
            let d_rep = dylib_mgr.tick_all(&mut dylib_world, &arena_configs, 0, [0.0; 3], 1.0 / 60.0);
            assert!(d_rep[0].trapped.is_none());
            assert_eq!(d_rep[0].rows_processed, 150);
            let b0_raw = dylib_world.get_raw_pod_component(d_ents[0], d_b).unwrap();
            assert!(
                (f32::from_le_bytes(b0_raw[0..4].try_into().unwrap()) - 15.0).abs() < 1e-5
            );

            // Deliberate guest DLL panic on entity 149 (`0xBAD0`) caught by `catch_unwind` + CoW rollback!
            let mut sentinel = [0.0f32; 64];
            sentinel[0] = 99.0;
            dylib_world
                .set_raw_pod_component(d_ents[0], d_b, bytemuck::cast_slice(&sentinel))
                .unwrap();
            let hash_pre_panic = dylib_world.state_hash();

            let panic_rep =
                dylib_mgr.tick_all(&mut dylib_world, &arena_configs, 0xBAD0, [0.0; 3], 1.0 / 60.0);
            assert!(
                panic_rep[0]
                    .trapped
                    .as_deref()
                    .is_some_and(|s| s.contains("panicked")),
                "expected caught dylib panic report, got {:?}",
                panic_rep[0]
            );
            assert_eq!(
                dylib_world.state_hash(),
                hash_pre_panic,
                "NativeDylib panic must roll back partial in-place chunk mutations via CoW!"
            );
        }

        // After `dylib_mgr` drops, the unmapped shadow `.dll` copy is deleted!
        let shadows_after: Vec<PathBuf> = std::fs::read_dir(&shadow_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| !shadows_before.contains(p))
            .collect();
        assert!(
            shadows_after.is_empty(),
            "DylibPluginEntry::drop must delete temporary shadow DLLs, left: {shadows_after:?}"
        );
    }
}
