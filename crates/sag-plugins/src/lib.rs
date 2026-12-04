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
    HotSwapReport, PluginManager, PluginRuntimeMode, PluginTickReport, DEFAULT_SMOKE_TEST_TICKS,
};
pub use wasm_host::{
    WasmPluginInstance, WasmSandboxLimits, DEFAULT_FUEL_PER_TICK, DEFAULT_MAX_MEMORY_BYTES,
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
    #[cfg_attr(target_os = "windows", ignore = "wasmtime longjmp GS failure on Windows MSVC")]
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
        assert!(lib_rs.contains("export_wasm_plugin!(GrappleHookPlugin);"));

        // Duplicate scaffold rejected cleanly
        assert!(matches!(
            scaffold_plugin(&dir.path, "grapple_hook"),
            Err(PluginError::AlreadyExists(_))
        ));
    }
}
