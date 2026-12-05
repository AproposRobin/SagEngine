//! Schema-validated, deterministic RON configuration store and hot-reload watcher
//! with `human_tuned` lock protection.

pub mod baked;
pub mod store;
pub mod types;
pub mod watcher;

pub use baked::{BakedConfigTable, ConfigHandle, SagConfigBake};
pub use store::{ConfigStore, DEFAULT_SAVE_DEBOUNCE};
pub use types::{ConfigDocument, ConfigError, ConfigFieldDef, ConfigValue};
pub use watcher::ConfigWatcher;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sag_config_test_{prefix}_{}_{}",
                std::process::id(),
                id
            ));
            std::fs::create_dir_all(&path).expect("failed to create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn sample_movement_doc() -> ConfigDocument {
        let mut fields = BTreeMap::new();
        fields.insert(
            "run_speed".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(7.5),
                default_value: ConfigValue::Float(7.5),
                min: Some(1.0),
                max: Some(25.0),
                unit: Some("m/s".to_string()),
                description: "Base ground sprint speed".to_string(),
                human_tuned: false,
            },
        );
        fields.insert(
            "max_jumps".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Int(2),
                default_value: ConfigValue::Int(2),
                min: Some(1.0),
                max: Some(5.0),
                unit: None,
                description: "Allowed mid-air jumps".to_string(),
                human_tuned: false,
            },
        );
        fields.insert(
            "coyote_time_enabled".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Bool(true),
                default_value: ConfigValue::Bool(true),
                min: None,
                max: None,
                unit: None,
                description: "Allow jump briefly after leaving ledge".to_string(),
                human_tuned: false,
            },
        );
        fields.insert(
            "preset_name".to_string(),
            ConfigFieldDef {
                value: ConfigValue::String("arena_standard".to_string()),
                default_value: ConfigValue::String("arena_standard".to_string()),
                min: None,
                max: None,
                unit: None,
                description: "Active movement preset label".to_string(),
                human_tuned: false,
            },
        );
        fields.insert(
            "gravity".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Vec3([0.0, -18.0, 0.0]),
                default_value: ConfigValue::Vec3([0.0, -18.0, 0.0]),
                min: Some(-100.0),
                max: Some(100.0),
                unit: Some("m/s^2".to_string()),
                description: "World gravity vector".to_string(),
                human_tuned: false,
            },
        );

        ConfigDocument {
            name: "movement".to_string(),
            schema_version: 1,
            fields,
        }
    }

    #[test]
    fn ron_round_trip_preserves_all_variants_and_metadata() {
        let dir = TempDir::new("roundtrip");
        let mut store = ConfigStore::new(&dir.path);
        let original = sample_movement_doc();
        store.register_default(original.clone());
        store.save_config("movement").expect("save_config failed");

        let mut reloaded = ConfigStore::new(&dir.path);
        let count = reloaded.load_dir().expect("load_dir failed");
        assert_eq!(count, 1);

        let loaded_doc = reloaded.get_doc("movement").expect("missing movement doc");
        assert_eq!(loaded_doc, &original);
        assert_eq!(reloaded.get_f32("movement", "run_speed"), Some(7.5));
        assert_eq!(reloaded.get_f64("movement", "run_speed"), Some(7.5));
        assert_eq!(reloaded.get_i64("movement", "max_jumps"), Some(2));
        assert_eq!(
            reloaded.get_bool("movement", "coyote_time_enabled"),
            Some(true)
        );
        assert_eq!(
            reloaded.get_string("movement", "preset_name"),
            Some("arena_standard")
        );
        assert_eq!(
            reloaded.get_vec3("movement", "gravity"),
            Some([0.0, -18.0, 0.0])
        );
    }

    #[test]
    fn range_and_type_validation_rejects_invalid_updates() {
        let dir = TempDir::new("validation");
        let mut store = ConfigStore::new(&dir.path);
        store.register_default(sample_movement_doc());

        // Below min
        let err = store
            .set_human("movement", "run_speed", ConfigValue::Float(0.25))
            .unwrap_err();
        assert!(matches!(err, ConfigError::OutOfRange { .. }));

        // Above max
        let err = store
            .set_ai("movement", "max_jumps", ConfigValue::Int(9), false)
            .unwrap_err();
        assert!(matches!(err, ConfigError::OutOfRange { .. }));

        // NaN rejected
        let err = store
            .set_human("movement", "run_speed", ConfigValue::Float(f64::NAN))
            .unwrap_err();
        assert!(matches!(err, ConfigError::OutOfRange { .. }));

        // Vec3 component out of range
        let err = store
            .set_human(
                "movement",
                "gravity",
                ConfigValue::Vec3([0.0, -150.0, 0.0]),
            )
            .unwrap_err();
        assert!(matches!(err, ConfigError::OutOfRange { .. }));

        // Type mismatch
        let err = store
            .set_human("movement", "run_speed", ConfigValue::Int(10))
            .unwrap_err();
        assert!(matches!(err, ConfigError::TypeMismatch { .. }));

        // Missing config / field
        let err = store
            .set_ai("nonexistent", "run_speed", ConfigValue::Float(5.0), false)
            .unwrap_err();
        assert!(matches!(err, ConfigError::NotFound(_)));

        let err = store
            .set_ai("movement", "missing_field", ConfigValue::Float(5.0), false)
            .unwrap_err();
        assert!(matches!(err, ConfigError::FieldNotFound { .. }));

        // Original value unchanged after rejections
        assert_eq!(store.get_f32("movement", "run_speed"), Some(7.5));
    }

    #[test]
    fn human_tuned_lock_blocks_ai_unless_reviser_override_granted() {
        let dir = TempDir::new("lock");
        let mut store = ConfigStore::new(&dir.path);
        store.register_default(sample_movement_doc());

        // AI can update unlocked fields freely
        store
            .set_ai("movement", "run_speed", ConfigValue::Float(9.0), false)
            .expect("unlocked AI write should succeed");
        assert_eq!(store.get_f32("movement", "run_speed"), Some(9.0));
        assert!(
            !store
                .get_doc("movement")
                .unwrap()
                .fields
                .get("run_speed")
                .unwrap()
                .human_tuned
        );

        // Human tweak stamps human_tuned = true and persists to disk
        store
            .set_human("movement", "run_speed", ConfigValue::Float(11.5))
            .expect("human write should succeed");
        assert_eq!(store.get_f32("movement", "run_speed"), Some(11.5));
        assert!(
            store
                .get_doc("movement")
                .unwrap()
                .fields
                .get("run_speed")
                .unwrap()
                .human_tuned
        );
        assert!(dir.path.join("movement.ron").exists());

        // Subsequent AI write without lock override must fail with HumanTunedLocked
        let err = store
            .set_ai("movement", "run_speed", ConfigValue::Float(6.0), false)
            .unwrap_err();
        assert!(matches!(
            err,
            ConfigError::HumanTunedLocked {
                ref config,
                ref field
            } if config == "movement" && field == "run_speed"
        ));
        assert_eq!(store.get_f32("movement", "run_speed"), Some(11.5));

        // Explicit reviser override succeeds
        store
            .set_ai("movement", "run_speed", ConfigValue::Float(12.0), true)
            .expect("reviser override should succeed");
        assert_eq!(store.get_f32("movement", "run_speed"), Some(12.0));
    }

    #[test]
    fn schema_json_includes_bounds_metadata_and_current_values() {
        let dir = TempDir::new("schema");
        let mut store = ConfigStore::new(&dir.path);
        store.register_default(sample_movement_doc());
        store
            .set_human("movement", "run_speed", ConfigValue::Float(10.0))
            .unwrap();

        assert!(store.schema_json("missing").is_none());

        let schema = store.schema_json("movement").expect("missing schema");
        assert_eq!(schema["title"], "movement");
        assert_eq!(schema["schema_version"], 1);
        assert_eq!(schema["type"], "object");

        let speed_prop = &schema["properties"]["run_speed"];
        assert_eq!(speed_prop["type"], "number");
        assert_eq!(speed_prop["value"], 10.0);
        assert_eq!(speed_prop["default"], 7.5);
        assert_eq!(speed_prop["minimum"], 1.0);
        assert_eq!(speed_prop["maximum"], 25.0);
        assert_eq!(speed_prop["unit"], "m/s");
        assert_eq!(speed_prop["human_tuned"], true);

        let gravity_prop = &schema["properties"]["gravity"];
        assert_eq!(gravity_prop["type"], "array");
        assert_eq!(gravity_prop["minItems"], 3);
        assert_eq!(gravity_prop["maxItems"], 3);

        assert_eq!(schema["values"]["run_speed"], 10.0);
        assert_eq!(schema["values"]["max_jumps"], 2);
        assert_eq!(schema["values"]["coyote_time_enabled"], true);
        assert_eq!(schema["values"]["preset_name"], "arena_standard");
    }

    #[test]
    fn register_default_preserves_disk_human_tuned_values() {
        let dir = TempDir::new("merge");
        let mut disk_store = ConfigStore::new(&dir.path);
        let mut initial = ConfigDocument {
            name: "weapons".to_string(),
            schema_version: 1,
            fields: BTreeMap::new(),
        };
        initial.fields.insert(
            "fire_rate".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(10.0),
                default_value: ConfigValue::Float(10.0),
                min: Some(1.0),
                max: Some(30.0),
                unit: Some("rps".to_string()),
                description: "Shots per second".to_string(),
                human_tuned: false,
            },
        );
        disk_store.register_default(initial);
        disk_store
            .set_human("weapons", "fire_rate", ConfigValue::Float(14.0))
            .unwrap();

        // Boot a new store: load disk first, then register expanded code defaults
        let mut boot_store = ConfigStore::new(&dir.path);
        assert_eq!(boot_store.load_dir().unwrap(), 1);

        let mut code_defaults = ConfigDocument {
            name: "weapons".to_string(),
            schema_version: 2,
            fields: BTreeMap::new(),
        };
        code_defaults.fields.insert(
            "fire_rate".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(10.0),
                default_value: ConfigValue::Float(10.0),
                min: Some(1.0),
                max: Some(30.0),
                unit: Some("rps".to_string()),
                description: "Shots per second".to_string(),
                human_tuned: false,
            },
        );
        code_defaults.fields.insert(
            "reload_time".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(1.4),
                default_value: ConfigValue::Float(1.4),
                min: Some(0.2),
                max: Some(5.0),
                unit: Some("s".to_string()),
                description: "Reload duration".to_string(),
                human_tuned: false,
            },
        );
        boot_store.register_default(code_defaults);

        assert_eq!(boot_store.get_f32("weapons", "fire_rate"), Some(14.0));
        assert!(
            boot_store
                .get_doc("weapons")
                .unwrap()
                .fields
                .get("fire_rate")
                .unwrap()
                .human_tuned
        );
        assert_eq!(boot_store.get_f32("weapons", "reload_time"), Some(1.4));
        assert_eq!(boot_store.all_docs().count(), 1);
    }

    #[test]
    fn watcher_drains_queued_ron_reloads_and_skips_invalid_files() {
        let dir = TempDir::new("watcher");
        let mut store = ConfigStore::new(&dir.path);
        store.register_default(sample_movement_doc());
        store.save_config("movement").unwrap();

        let watcher = ConfigWatcher::new(&dir.path).expect("watcher init failed");
        assert!(watcher.drain_reloads(&mut store).is_empty());

        // Modify the RON file on disk directly
        let mut edited_doc = sample_movement_doc();
        edited_doc.fields.get_mut("run_speed").unwrap().value = ConfigValue::Float(16.0);
        let ron_path = dir.path.join("movement.ron");
        let encoded = ron::ser::to_string_pretty(&edited_doc, ron::ser::PrettyConfig::default())
            .expect("ron serialize");
        std::fs::write(&ron_path, encoded).unwrap();

        // Also drop a malformed .ron file to verify graceful handling
        let bad_path = dir.path.join("broken.ron");
        std::fs::write(&bad_path, "not valid ron (((").unwrap();

        watcher.queue_path(ron_path);
        watcher.queue_path(bad_path);
        watcher.queue_path(dir.path.join("ignored.txt"));

        let reloaded = watcher.drain_reloads(&mut store);
        assert_eq!(reloaded, vec!["movement".to_string()]);
        assert_eq!(store.get_f32("movement", "run_speed"), Some(16.0));
        assert!(watcher.drain_reloads(&mut store).is_empty());
    }

    #[test]
    fn set_human_without_existing_root_dir_succeeds_in_memory() {
        let dir = TempDir::new("in_memory");
        let missing_sub = dir.path.join("does_not_exist");
        let mut store = ConfigStore::new(&missing_sub);
        assert_eq!(store.load_dir().unwrap(), 0);

        store.register_default(sample_movement_doc());
        store
            .set_human("movement", "run_speed", ConfigValue::Float(13.0))
            .expect("in-memory update should succeed");
        assert_eq!(store.get_f32("movement", "run_speed"), Some(13.0));
        assert!(!missing_sub.exists());
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    struct MovementBaked {
        run_speed: f32,
        max_jumps: i32,
    }

    impl SagConfigBake for MovementBaked {
        const CONFIG_NAME: &'static str = "movement";

        fn sync_from_document(&mut self, doc: &ConfigDocument) {
            if let Some(f) = doc.fields.get("run_speed").and_then(|d| d.value.as_f32()) {
                self.run_speed = f;
            }
            if let Some(j) = doc.fields.get("max_jumps").and_then(|d| d.value.as_i64()) {
                self.max_jumps = j as i32;
            }
        }
    }

    #[test]
    fn baked_config_table_handle_lookup_rodata_roundtrip_and_mod_overlay() {
        let dir = TempDir::new("baked_and_mods");
        let cfg_dir = dir.path.join("configs");
        std::fs::create_dir_all(&cfg_dir).unwrap();

        let mut store = ConfigStore::new(&cfg_dir);
        store.register_default(sample_movement_doc());
        let handle = store.register_baked(MovementBaked {
            run_speed: 1.0,
            max_jumps: 1,
        });
        assert_eq!(handle, ConfigHandle(0));

        // Synced automatically from movement doc
        let cur = store.baked().get::<MovementBaked>(handle).unwrap();
        assert_eq!(cur.run_speed, 7.5);
        assert_eq!(cur.max_jumps, 2);

        // .rodata shipping round-trip preserves exact bytes and bake_hash (including empty table)
        let empty_tbl = BakedConfigTable::new();
        let empty_decoded =
            BakedConfigTable::from_rodata_bytes(&empty_tbl.encode_rodata_bytes()).expect("empty rodata");
        assert_eq!(empty_decoded.bake_hash(), empty_tbl.bake_hash());

        let rodata = store.baked().encode_rodata_bytes();
        let decoded = BakedConfigTable::from_rodata_bytes(&rodata).expect("valid rodata");
        assert_eq!(decoded.bake_hash(), store.baked().bake_hash());
        assert_eq!(decoded.get::<MovementBaked>(handle).unwrap(), cur);

        // Debounced human save + self-reload suppression
        let watcher = ConfigWatcher::new(&cfg_dir).unwrap();
        store
            .set_human_debounced("movement", "run_speed", ConfigValue::Float(14.5))
            .unwrap();
        assert_eq!(store.baked().get::<MovementBaked>(handle).unwrap().run_speed, 14.5);
        assert!(!cfg_dir.join("movement.ron").exists()); // not flushed yet!

        let flushed = store.flush_all_dirty().unwrap();
        assert_eq!(flushed, vec!["movement".to_string()]);
        let saved_path = cfg_dir.join("movement.ron");
        assert!(saved_path.exists());

        // Self-save suppression: queuing our own saved path must NOT trigger a redundant reload
        watcher.queue_path(saved_path);
        assert!(watcher.drain_reloads(&mut store).is_empty());

        // Opt-in PC mod overlay: valid mod updates baked table; out-of-range mod is rejected
        let mods_root = dir.path.join("mods");
        let good_mod_cfg = mods_root.join("01_speed_boost").join("configs");
        std::fs::create_dir_all(&good_mod_cfg).unwrap();
        let mut mod_doc = ConfigDocument {
            name: "movement".to_string(),
            schema_version: 1,
            fields: BTreeMap::new(),
        };
        mod_doc.fields.insert(
            "run_speed".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(20.0),
                default_value: ConfigValue::Float(7.5),
                min: None,
                max: None,
                unit: None,
                description: String::new(),
                human_tuned: false,
            },
        );
        std::fs::write(
            good_mod_cfg.join("movement.ron"),
            ron::ser::to_string_pretty(&mod_doc, ron::ser::PrettyConfig::default()).unwrap(),
        )
        .unwrap();

        // Disabled when allow_pc_mods == false (e.g., ranked multiplayer)
        let hash_pre_mod = store.baked().bake_hash();
        assert_eq!(store.apply_mod_overlays(&mods_root, false).unwrap(), 0);
        assert_eq!(store.baked().bake_hash(), hash_pre_mod);

        // Enabled when allow_pc_mods == true
        assert_eq!(store.apply_mod_overlays(&mods_root, true).unwrap(), 1);
        assert_eq!(store.baked().get::<MovementBaked>(handle).unwrap().run_speed, 20.0);
        assert_ne!(store.baked().bake_hash(), hash_pre_mod);

        // Out-of-range mod (> max 25.0) is rejected atomically!
        mod_doc.fields.get_mut("run_speed").unwrap().value = ConfigValue::Float(999.0);
        std::fs::write(
            good_mod_cfg.join("movement.ron"),
            ron::ser::to_string_pretty(&mod_doc, ron::ser::PrettyConfig::default()).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            store.apply_mod_overlays(&mods_root, true),
            Err(ConfigError::OutOfRange { .. })
        ));
        assert_eq!(store.baked().get::<MovementBaked>(handle).unwrap().run_speed, 20.0);
    }

    #[test]
    fn register_pod_sync_fn_path_stems_and_duplicate_self_save_suppression() {
        #[repr(C)]
        #[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
        struct TurretPod {
            turn_speed: f32,
            bolt_speed: f32,
        }

        fn sync_turret(doc: &ConfigDocument, out: &mut TurretPod) {
            if let Some(ConfigValue::Float(v)) = doc.fields.get("turn_speed").map(|f| &f.value) {
                out.turn_speed = *v as f32;
            }
            if let Some(ConfigValue::Float(v)) = doc.fields.get("bolt_speed").map(|f| &f.value) {
                out.bolt_speed = *v as f32;
            }
        }

        let dir = TempDir::new("pod_sync");
        let mut store = ConfigStore::new(&dir.path);
        let mut fields = BTreeMap::new();
        fields.insert(
            "turn_speed".into(),
            ConfigFieldDef {
                value: ConfigValue::Float(180.0),
                default_value: ConfigValue::Float(90.0),
                min: Some(10.0),
                max: Some(720.0),
                unit: None,
                description: String::new(),
                human_tuned: false,
            },
        );
        fields.insert(
            "bolt_speed".into(),
            ConfigFieldDef {
                value: ConfigValue::Float(45.0),
                default_value: ConfigValue::Float(30.0),
                min: Some(1.0),
                max: Some(200.0),
                unit: None,
                description: String::new(),
                human_tuned: false,
            },
        );
        store.register_default(ConfigDocument {
            name: "turret".into(),
            schema_version: 1,
            fields,
        });

        let mut table = BakedConfigTable::new();
        let h = table.register_pod("turret", TurretPod::default(), Some(sync_turret));
        table.sync_from_store(&store);
        assert_eq!(
            table.get::<TurretPod>(h),
            Some(&TurretPod {
                turn_speed: 180.0,
                bolt_speed: 45.0
            })
        );
        assert_eq!(table.handle_of("configs/turret"), Some(h));
        assert_eq!(table.handle_of("configs\\turret.ron"), Some(h));

        // Duplicate OS Modify notifications for the same atomic save are all suppressed,
        // while an external disk edit still reloads!
        let watcher = ConfigWatcher::new(&dir.path).unwrap();
        store
            .set_human("turret", "bolt_speed", ConfigValue::Float(55.0))
            .unwrap();
        let saved_path = dir.path.join("turret.ron");
        watcher.queue_path(saved_path.clone());
        assert!(watcher.drain_reloads(&mut store).is_empty());
        watcher.queue_path(saved_path.clone());
        assert!(
            watcher.drain_reloads(&mut store).is_empty(),
            "second duplicate OS Modify event from atomic rename must also be suppressed"
        );

        // External disk edit changes bytes -> reloads cleanly!
        let raw_on_disk = std::fs::read_to_string(&saved_path).unwrap();
        std::fs::write(&saved_path, raw_on_disk.replace("55", "62")).unwrap();
        watcher.queue_path(saved_path);
        assert_eq!(watcher.drain_reloads(&mut store), vec!["turret".to_string()]);
        assert_eq!(store.get_f32("turret", "bolt_speed"), Some(62.0));
    }
}
