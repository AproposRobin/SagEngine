//! Tier-1 declarative logic blueprint schema validator and deterministic VM
//! for Sagittarius Engine (`FixedSimBlueprints`).

pub mod schema;
pub mod vm;

pub use schema::{
    blueprint_schema_json, is_valid_cfg_ref, levenshtein, resolve_config_value,
    validate_blueprint_ron, BlueprintDiagnostic, BlueprintDoc, BpAction, BpValue, StateDef,
    StateMachineDef, KNOWN_ACTION_NAMES,
};
pub use vm::{
    BlueprintError, BlueprintVm, BpEntityRuntime, BpEvent, MAX_OPS_PER_TICK,
    MAX_TRANSITIONS_PER_TICK,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use glam::{Quat, Vec3};
    use sag_config::{ConfigDocument, ConfigFieldDef, ConfigStore, ConfigValue};
    use sag_world::{LocalTransform, PhysicsWorld, World};

    use super::*;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sag_blueprints_test_{prefix}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn turret_config_store() -> ConfigStore {
        let mut store = ConfigStore::new(std::env::temp_dir().join("sag_bp_unused_cfg"));
        let mut fields = BTreeMap::new();
        let entries = [
            ("detect_range", 12.0_f64),
            ("turn_speed", 180.0_f64),
            ("fire_cooldown", 0.5_f64),
            ("bolt_speed", 32.0_f64),
        ];
        for (name, val) in entries {
            fields.insert(
                name.to_string(),
                ConfigFieldDef {
                    value: ConfigValue::Float(val),
                    default_value: ConfigValue::Float(val),
                    min: Some(0.0),
                    max: Some(1000.0),
                    unit: None,
                    description: String::new(),
                    human_tuned: false,
                },
            );
        }
        store.register_default(ConfigDocument {
            name: "turret".to_string(),
            schema_version: 1,
            fields,
        });
        store
    }

    fn sample_turret_ron() -> &'static str {
        r#"
Blueprint(
  id: "bp/turret_guard",
  schema_version: 1,
  target_archetype: ["Transform", "Health", "TurretConfig"],
  state_machine: StateMachine(
    initial: "Idle",
    states: {
      "Idle": State(
        on_tick: [
          SenseRadius(tag: "Player", radius: "@cfg.detect_range", out: "target"),
          IfHas(var: "target", then: [Transition("Tracking")]),
        ],
      ),
      "Tracking": State(
        on_tick: [
          RotateToward(target: "target", speed_deg: "@cfg.turret.turn_speed"),
          IfLineOfSight(target: "target", then: [
            CooldownGate(key: "fire", seconds: "@cfg.fire_cooldown", actions: [
              SpawnProjectile(slot: "slot://vfx/plasma_bolt", speed: "@cfg.bolt_speed"),
              PlayAudio(slot: "slot://sfx/turret_fire"),
            ]),
          ]),
          IfLostTarget(target: "target", timeout: 2.0, then: [Transition("Idle")]),
        ],
      ),
    },
  ),
)
"#
    }

    #[test]
    fn ron_parsing_and_roundtrip_succeeds() {
        let (doc, warnings) =
            validate_blueprint_ron(sample_turret_ron()).expect("valid turret RON should parse");
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(doc.id, "bp/turret_guard");
        assert_eq!(doc.schema_version, 1);
        assert_eq!(doc.state_machine.initial, "Idle");
        assert_eq!(doc.state_machine.states.len(), 2);

        let encoded = ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default())
            .expect("serialize BlueprintDoc");
        let (reloaded, reloaded_warnings) =
            validate_blueprint_ron(&encoded).expect("roundtrip RON should validate");
        assert!(reloaded_warnings.is_empty());
        assert_eq!(doc, reloaded);
    }

    #[test]
    fn levenshtein_suggests_closest_transition_and_initial_state() {
        let bad_transition_ron = r#"
BlueprintDoc(
  id: "bp/typo_test",
  schema_version: 1,
  target_archetype: [],
  state_machine: StateMachineDef(
    initial: "Idle",
    states: {
      "Idle": StateDef(
        on_tick: [
          Transition("Traking"),
        ],
      ),
      "Tracking": StateDef(
        on_tick: [
          Transition("Idle"),
        ],
      ),
    },
  ),
)
"#;
        let diags = validate_blueprint_ron(bad_transition_ron).unwrap_err();
        assert!(diags.iter().any(|d| {
            d.code == "SAG_BP_E005_INVALID_TRANSITION"
                && d.severity == "Error"
                && d.suggested_fix
                    .as_deref()
                    .is_some_and(|s| s.contains("Tracking"))
        }));

        let bad_initial_ron = r#"
BlueprintDoc(
  id: "bp/bad_init",
  schema_version: 1,
  state_machine: StateMachineDef(
    initial: "Idel",
    states: {
      "Idle": StateDef(),
    },
  ),
)
"#;
        let init_diags = validate_blueprint_ron(bad_initial_ron).unwrap_err();
        assert!(init_diags.iter().any(|d| {
            d.code == "SAG_BP_E004_MISSING_INITIAL"
                && d.suggested_fix
                    .as_deref()
                    .is_some_and(|s| s.contains("Idle"))
        }));
    }

    #[test]
    fn cfg_ref_validation_and_resolution_from_config_store() {
        let store = turret_config_store();

        let bare_ref = BpValue::ConfigRef("@cfg.detect_range".to_string());
        let scoped_ref = BpValue::ConfigRef("@cfg.turret.bolt_speed".to_string());
        let missing_ref = BpValue::ConfigRef("@cfg.nonexistent".to_string());
        let literal = BpValue::Float(4.5);

        assert_eq!(bare_ref.resolve_f32(&store), Some(12.0));
        assert_eq!(scoped_ref.resolve_f32(&store), Some(32.0));
        assert_eq!(missing_ref.resolve_f32(&store), None);
        assert_eq!(literal.resolve_f32(&store), Some(4.5));

        assert!(is_valid_cfg_ref("@cfg.detect_range"));
        assert!(is_valid_cfg_ref("@cfg.turret.turn_speed"));
        assert!(!is_valid_cfg_ref("@cfg."));
        assert!(!is_valid_cfg_ref("@cfg..foo"));
        assert!(!is_valid_cfg_ref("@cfg.a.b.c"));
        assert!(!is_valid_cfg_ref("@cfg.bad space"));

        let bad_cfg_ron = r#"
BlueprintDoc(
  id: "bp/bad_cfg",
  schema_version: 1,
  state_machine: StateMachineDef(
    initial: "Idle",
    states: {
      "Idle": StateDef(
        on_tick: [
          SenseRadius(tag: "Player", radius: "@cfg.", out: "target"),
        ],
      ),
    },
  ),
)
"#;
        let diags = validate_blueprint_ron(bad_cfg_ron).unwrap_err();
        assert!(diags.iter().any(|d| d.code == "SAG_BP_E006_INVALID_CFG_REF"));
    }

    #[test]
    fn blueprint_schema_json_contains_example_and_actions() {
        let schema = blueprint_schema_json();
        assert_eq!(schema["title"], "BlueprintDoc");
        let example = schema["example"].as_str().expect("example must be string");
        let (doc, _) = validate_blueprint_ron(example).expect("schema example must be valid RON");
        assert_eq!(doc.id, "bp/turret_guard");
    }

    #[test]
    fn vm_transitions_idle_to_tracking_and_enforces_cooldown_gate() {
        let dir = TempDir::new("load_and_tick");
        std::fs::write(dir.path.join("turret_guard.ron"), sample_turret_ron()).unwrap();

        let configs = turret_config_store();
        let mut vm = BlueprintVm::new();
        let count = vm.load_dir(&dir.path).expect("load_dir should succeed");
        assert_eq!(count, 1);

        let mut world = World::new();
        let physics = PhysicsWorld::new();

        let turret = world.spawn();
        world.set_local_transform(
            turret,
            LocalTransform {
                position: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );

        let player = world.spawn();
        world.add_tag(player, "Player");
        world.set_local_transform(
            player,
            LocalTransform {
                position: Vec3::new(0.0, 0.0, -5.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );

        vm.attach(turret, "bp/turret_guard")
            .expect("attach turret blueprint");
        assert_eq!(vm.runtime(turret).unwrap().current_state, "Idle");

        // Tick 1: Idle senses Player within @cfg.detect_range (12m) and transitions to Tracking.
        let events_t1 = vm.tick_all(&mut world, &physics, &configs, 1.0 / 60.0);
        assert!(events_t1.is_empty());
        let rt = vm.runtime(turret).unwrap();
        assert_eq!(rt.current_state, "Tracking");
        assert_eq!(rt.blackboard_entities.get("target"), Some(&player));

        // Tick 2: Tracking has line of sight -> CooldownGate fires SpawnProjectile + PlayAudio.
        let events_t2 = vm.tick_all(&mut world, &physics, &configs, 0.1);
        assert!(events_t2.iter().any(|e| e.kind == "SpawnProjectile"));
        assert!(events_t2.iter().any(|e| e.kind == "PlayAudio"));

        // Tick 3 (0.2s elapsed < 0.5s cooldown): CooldownGate blocks firing.
        let events_t3 = vm.tick_all(&mut world, &physics, &configs, 0.2);
        assert!(!events_t3.iter().any(|e| e.kind == "SpawnProjectile"));

        // Tick 4 (another 0.35s elapsed -> total 0.55s >= 0.5s): CooldownGate fires again.
        let events_t4 = vm.tick_all(&mut world, &physics, &configs, 0.35);
        assert!(events_t4.iter().any(|e| e.kind == "SpawnProjectile"));
    }

    #[test]
    fn vm_traps_runaway_transition_and_op_loops_without_hanging() {
        let configs = turret_config_store();
        let mut world = World::new();
        let physics = PhysicsWorld::new();

        // 1. Ping-pong transition loop exceeding MAX_TRANSITIONS_PER_TICK (4)
        let mut ping_pong_states = BTreeMap::new();
        ping_pong_states.insert(
            "A".to_string(),
            StateDef {
                on_enter: vec![BpAction::Transition("B".to_string())],
                on_tick: vec![BpAction::Transition("B".to_string())],
                on_exit: vec![],
            },
        );
        ping_pong_states.insert(
            "B".to_string(),
            StateDef {
                on_enter: vec![BpAction::Transition("A".to_string())],
                on_tick: vec![],
                on_exit: vec![],
            },
        );

        let mut vm = BlueprintVm::new();
        vm.upsert_blueprint(BlueprintDoc {
            id: "bp/ping_pong".to_string(),
            schema_version: 1,
            target_archetype: vec![],
            state_machine: StateMachineDef {
                initial: "A".to_string(),
                states: ping_pong_states,
            },
        });

        // 2. Instruction-count runaway (> MAX_OPS_PER_TICK = 256)
        let mut op_heavy_states = BTreeMap::new();
        op_heavy_states.insert(
            "Spin".to_string(),
            StateDef {
                on_enter: vec![],
                on_tick: vec![
                    BpAction::EmitEvent {
                        name: "Ping".to_string(),
                        payload: "1".to_string(),
                    };
                    (MAX_OPS_PER_TICK as usize) + 10
                ],
                on_exit: vec![],
            },
        );
        vm.upsert_blueprint(BlueprintDoc {
            id: "bp/too_many_ops".to_string(),
            schema_version: 1,
            target_archetype: vec![],
            state_machine: StateMachineDef {
                initial: "Spin".to_string(),
                states: op_heavy_states,
            },
        });

        let e_trans = world.spawn();
        let e_ops = world.spawn();
        vm.attach(e_trans, "bp/ping_pong").unwrap();
        vm.attach(e_ops, "bp/too_many_ops").unwrap();

        let events = vm.tick_all(&mut world, &physics, &configs, 1.0 / 60.0);
        assert!(vm.runtime(e_trans).unwrap().faulted);
        assert!(vm.runtime(e_ops).unwrap().faulted);
        assert_eq!(
            events
                .iter()
                .filter(|e| e.kind == "BlueprintFault")
                .count(),
            2
        );

        // Faulted entities are skipped on subsequent ticks.
        let events_after = vm.tick_all(&mut world, &physics, &configs, 1.0 / 60.0);
        assert!(events_after.is_empty());
    }
}
