//! `sag-bus` — Native AI Control Plane, Local Loopback IPC Daemon, Transactional CommandBus,
//! Progressive Schema Discovery, Token-Budgeted World Queries, Symbolic Spatial Probes,
//! Informative Volumes, Viewport Revisers, Semantic Change-Ledger, and Optional LLM Dispatcher.

pub mod chat;
pub mod connector;
pub mod dispatcher;
pub mod ipc;
pub mod ledger;
pub mod protocol;
pub mod revisers;
pub mod state;
pub mod volumes;

pub use chat::{
    build_engine_context_system_prompt, format_context_tag, parse_engine_chat_response,
    run_engine_chat_turn, ChatRole, EngineChatContext, EngineChatMessage, EngineChatTurnResult,
};
pub use connector::{
    call_provider_chat, connector_config_path, discover_provider_models, load_connector_config,
    save_connector_config, test_connector, AiConnectorConfig, AiProviderKind,
};
pub use dispatcher::{
    build_reviser_prompt, dispatch_reviser_to_llm, dispatch_reviser_with_connector,
    dispatch_reviser_with_retries, extract_command_batch_json, list_ollama_models,
    DispatcherConfig,
};
pub use ipc::{daemon_info_path, dispatch_rpc, BusClient, BusDaemon, CustomRpcHandler, DaemonInfo};
pub use ledger::{
    append_ledger_jsonl, load_ledger_jsonl, ChangeLedgerEntry, EntityChangeKind,
    EntityChangeRecord, ReviewState,
};
pub use protocol::{
    bus_op_schema_json, ActorKind, BatchExecutionReport, BusError, BusOp, BusRequest, BusResponse,
    CommandBatch, DiagnosticSeverity, DiagnosticTarget, RpcError, StructuredDiagnostic, VerifySpec,
    KNOWN_BUS_OP_NAMES,
};
pub use revisers::{
    load_revisers_from_project, parse_reviser_target, save_reviser_to_project, CameraPose,
    ReviserMessage, ReviserStatus, ReviserTarget, ReviserTicket,
};
pub use state::{closest_match, ProjectManifest, ProjectRuntime};
pub use volumes::{
    load_volume_brief, load_volume_ref_captions, load_volumes_from_project, save_volume_to_project,
    volume_dir_path, volume_dir_slug, volume_schema_json, InformativeVolume, PortalDef, RefImage,
    VolumeConstraints, VolumeShape,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use parking_lot::RwLock;
    use sag_config::{ConfigDocument, ConfigFieldDef, ConfigValue};
    use sag_world::{EntityId, PhysicsBody};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sag_bus_test_{label}_{}_{}",
                std::process::id(),
                n
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_runtime_with_movement_config(dir: &TempDir) -> ProjectRuntime {
        let mut rt = ProjectRuntime::new_empty(&dir.path);
        let mut fields = BTreeMap::new();
        fields.insert(
            "move_speed".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(7.5),
                default_value: ConfigValue::Float(7.5),
                min: Some(1.0),
                max: Some(25.0),
                unit: Some("m/s".to_string()),
                description: "Base run speed".to_string(),
                human_tuned: false,
            },
        );
        fields.insert(
            "jump_height".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(1.6),
                default_value: ConfigValue::Float(1.6),
                min: Some(0.2),
                max: Some(6.0),
                unit: Some("m".to_string()),
                description: "Jump apex height".to_string(),
                human_tuned: false,
            },
        );
        rt.configs.register_default(ConfigDocument {
            name: "movement".to_string(),
            schema_version: 1,
            fields,
        });
        rt
    }

    #[test]
    fn volume_ron_matches_sample_proving_ground_schema() {
        let sample_ron = r#"
InformativeVolume(
    id: "vol/south_entry",
    name: "South Entry Vestibule",
    shape: OrientedBox(center: (0.0, 3.0, 3.0), half_extents: (7.0, 4.0, 7.0), yaw_deg: 0.0),
    brief_path: "brief.md",
    ref_images: [],
    constraints: VolumeConstraints(
        traversal_clearance_min_m: 1.5,
        max_jump_gap_m: 0.0,
        max_dynamic_entities: 8,
        role_tags: ["spawn_staging", "safe_zone", "tutorial_dash"],
        portals: [
            PortalDef(name: "courtyard_threshold", pos: (0.0, 0.0, -4.0), facing_deg: 0.0),
        ],
    ),
    locked: false,
)
"#;
        let vol: InformativeVolume =
            ron::de::from_str(sample_ron).expect("must parse sample volume.ron 100%");
        assert_eq!(vol.id, "vol/south_entry");
        assert_eq!(vol.constraints.portals.len(), 1);
        assert!(vol.shape.contains_point(Vec3::new(0.0, 1.0, 0.0)));
        assert!(!vol.shape.contains_point(Vec3::new(20.0, 1.0, 0.0)));

        // Save and reload roundtrip on disk
        let tmp = TempDir::new("vol_roundtrip");
        save_volume_to_project(&tmp.path, &vol, Some("# South Entry\nSafe zone."))
            .expect("save volume");
        let loaded = load_volumes_from_project(&tmp.path).expect("load volumes");
        assert_eq!(loaded.get("vol/south_entry"), Some(&vol));
        let brief = load_volume_brief(&tmp.path, &vol).expect("load brief");
        assert!(brief.contains("Safe zone"));
    }

    #[test]
    fn discover_is_under_1kb_and_schema_provides_levenshtein_suggestions() {
        let tmp = TempDir::new("discover_schema");
        let rt = make_runtime_with_movement_config(&tmp);

        let disc = rt.discover_json();
        let compact = serde_json::to_string(&disc).expect("serialize discover");
        assert!(
            compact.len() < 1024,
            "discover_json exceeded 1 KB: {} bytes",
            compact.len()
        );
        assert_eq!(disc["configs"], serde_json::json!(["movement"]));

        // Valid schemas
        let comp = rt.schema_json("component", "LocalTransform").unwrap();
        assert_eq!(comp["name"], "LocalTransform");
        let cfg = rt.schema_json("config", "movement").unwrap();
        assert_eq!(cfg["title"], "movement");
        let bp = rt.schema_json("blueprint", "SpawnProjectile").unwrap();
        assert_eq!(bp["name"], "SpawnProjectile");

        // Typo suggestions via Levenshtein
        let err_comp = rt.schema_json("component", "LocalTransfrom").unwrap_err();
        assert_eq!(err_comp.code, "SAG_E004_UNKNOWN_SCHEMA");
        assert!(err_comp
            .suggested_fix
            .as_deref()
            .is_some_and(|s| s.contains("LocalTransform")));

        let err_bp = rt.schema_json("blueprint", "SpwnProjectile").unwrap_err();
        assert!(err_bp
            .suggested_fix
            .as_deref()
            .is_some_and(|s| s.contains("SpawnProjectile")));

        let err_cfg = rt.schema_json("config", "movemnt").unwrap_err();
        assert!(err_cfg
            .suggested_fix
            .as_deref()
            .is_some_and(|s| s.contains("movement")));
    }

    #[test]
    fn query_world_respects_token_budget_and_reports_remaining_count() {
        let tmp = TempDir::new("query_budget");
        let mut rt = ProjectRuntime::new_empty(&tmp.path);

        let mut ops = Vec::new();
        for i in 0..40 {
            ops.push(BusOp::SpawnEntity {
                name: format!("CoverPillar_{i:02}"),
                role: "cover".to_string(),
                slot_id: "slot://env/courtyard_pillar".to_string(),
                position: [i as f32 * 2.0, 0.0, -10.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                volume_id: Some("vol/courtyard".to_string()),
                blueprint_id: None,
                physics: None,
                health: None,
                tags: vec!["cover".to_string()],
                persistent: true,
            });
        }
        rt.execute_batch(CommandBatch {
            actor: ActorKind::Human,
            reason: "Populate arena".to_string(),
            ops,
            ..CommandBatch::default()
        })
        .expect("spawn 40 entities");

        // Tight token budget must truncate and report remaining_count > 0.
        let tight = rt.query_world(Some("vol/courtyard"), 180, false);
        let returned = tight["returned_count"].as_u64().unwrap();
        let remaining = tight["remaining_count"].as_u64().unwrap();
        let est_tokens = tight["estimated_tokens"].as_u64().unwrap();
        assert_eq!(tight["total_matched"], 40);
        assert!(returned > 0 && returned < 40, "expected truncation, got {returned}");
        assert_eq!(returned + remaining, 40);
        assert!(est_tokens <= 180, "estimated tokens {est_tokens} exceeded 180");

        // Generous budget returns all 40 with remaining_count == 0.
        let full = rt.query_world(Some("vol/courtyard"), 5000, false);
        assert_eq!(full["returned_count"], 40);
        assert_eq!(full["remaining_count"], 0);
    }

    #[test]
    fn lock_guard_blocks_human_locked_and_human_tuned_unless_reviser_overrides() {
        let tmp = TempDir::new("lock_guard");
        let mut rt = make_runtime_with_movement_config(&tmp);

        // 1. Human spawns an entity, locks it, and tunes movement.move_speed
        let spawn_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Place hero statue".to_string(),
                ops: vec![BusOp::SpawnEntity {
                    name: "HeroStatue".to_string(),
                    role: "landmark".to_string(),
                    slot_id: "slot://env/statue".to_string(),
                    position: [0.0, 0.0, -5.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    volume_id: None,
                    blueprint_id: None,
                    physics: None,
                    health: None,
                    tags: vec![],
                    persistent: true,
                }],
                ..CommandBatch::default()
            })
            .expect("human spawn");
        let statue_id = spawn_rep.spawned_entities[0];
        rt.set_entity_lock(EntityId(statue_id), true)
            .expect("lock statue");
        rt.configs
            .set_human("movement", "move_speed", ConfigValue::Float(9.5))
            .expect("human tune move_speed");

        // 2. AI tries to move the HumanLocked statue without override -> REJECTED!
        let err_entity = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("agent".into()),
                reason: "Shift statue".into(),
                override_locks: false,
                ops: vec![BusOp::SetTransform {
                    entity_id: statue_id,
                    position: [3.0, 0.0, -5.0],
                    rotation_deg: None,
                    scale: None,
                }],
                ..CommandBatch::default()
            })
            .unwrap_err();
        assert_eq!(err_entity[0].code, "SAG_E014_LOCKED_ENTITY");

        // 3. AI tries to edit human_tuned config without override -> REJECTED!
        let err_cfg = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("agent".into()),
                reason: "Lower move speed".into(),
                override_locks: true, // even true fails without an authorized ReviserId!
                ops: vec![BusOp::SetConfig {
                    config: "movement".into(),
                    field: "move_speed".into(),
                    value: ConfigValue::Float(5.0),
                }],
                ..CommandBatch::default()
            })
            .unwrap_err();
        assert_eq!(err_cfg[0].code, "SAG_E015_HUMAN_TUNED_CONFIG");
        assert_eq!(rt.configs.get_f32("movement", "move_speed"), Some(9.5));

        // 4. Human creates a Reviser targeting the statue with allow_lock_override: true
        let rev_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Authorize statue relocation".into(),
                ops: vec![BusOp::CreateReviser {
                    target: ReviserTarget::Entity(statue_id),
                    message: "Please move this statue 2m east and bump speed to 10.5".into(),
                    author: Some("Human".into()),
                    allow_lock_override: true,
                    camera_pose: None,
                }],
                ..CommandBatch::default()
            })
            .expect("create reviser");
        let rev_id = rev_rep.created_revisers[0].clone();

        // 5. AI cites that open Reviser with override_locks: true -> SUCCEEDS!
        let ok_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("agent".into()),
                reviser_id: Some(rev_id.clone()),
                reason: "Relocate statue per human Reviser".into(),
                override_locks: true,
                ops: vec![
                    BusOp::SetTransform {
                        entity_id: statue_id,
                        position: [2.0, 0.0, -5.0],
                        rotation_deg: None,
                        scale: None,
                    },
                    BusOp::SetConfig {
                        config: "movement".into(),
                        field: "move_speed".into(),
                        value: ConfigValue::Float(10.5),
                    },
                ],
                ..CommandBatch::default()
            })
            .expect("authorized reviser override should commit");
        assert!(ok_rep.committed);
        assert_eq!(
            rt.world.get_local_transform(EntityId(statue_id)).unwrap().position,
            Vec3::new(2.0, 0.0, -5.0)
        );
        assert_eq!(rt.configs.get_f32("movement", "move_speed"), Some(10.5));
        assert_eq!(rt.revisers[&rev_id].status, ReviserStatus::ReadyForReview);
    }

    #[test]
    fn cow_verify_rolls_back_on_clipping_and_ledger_ack_and_revert_work() {
        let tmp = TempDir::new("cow_ledger");
        let mut rt = ProjectRuntime::new_empty(&tmp.path);

        // Spawn a base static pillar (no clipping)
        let base_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Place base pillar".into(),
                verify: VerifySpec {
                    ticks: 10,
                    check_clipping: true,
                    max_tick_ms: None,
                },
                ops: vec![BusOp::SpawnEntity {
                    name: "BasePillar".into(),
                    role: "cover".into(),
                    slot_id: "slot://env/pillar".into(),
                    position: [0.0, 1.0, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    volume_id: None,
                    blueprint_id: None,
                    physics: Some(PhysicsBody::static_box(Vec3::new(1.0, 1.0, 1.0))),
                    health: None,
                    tags: vec![],
                    persistent: true,
                }],
                ..CommandBatch::default()
            })
            .expect("base pillar commit");
        assert_eq!(base_rep.verified_ticks, 10);
        let hash_after_base = rt.world.state_hash();

        // Failing AI batch: spawns an overlapping crate right inside BasePillar with check_clipping: true
        let clip_err = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("agent".into()),
                reason: "Bad overlapping crate".into(),
                verify: VerifySpec {
                    ticks: 15,
                    check_clipping: true,
                    max_tick_ms: None,
                },
                ops: vec![BusOp::SpawnEntity {
                    name: "BadCrate".into(),
                    role: "cover".into(),
                    slot_id: "slot://env/crate".into(),
                    position: [0.2, 1.0, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    volume_id: None,
                    blueprint_id: None,
                    physics: Some(PhysicsBody::static_box(Vec3::new(0.6, 0.6, 0.6))),
                    health: None,
                    tags: vec![],
                    persistent: true,
                }],
                ..CommandBatch::default()
            })
            .unwrap_err();
        assert_eq!(clip_err[0].code, "SAG_E021_CLIPPING_DETECTED");
        // Auto-rolled back: world state hash and entity count must be untouched!
        assert_eq!(rt.world.state_hash(), hash_after_base);
        assert_eq!(rt.world.entity_count(), 1);

        // Valid AI batch: spawns a non-overlapping crate 5m away -> stamps FLAG_UNREVIEWED
        let ai_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("agent".into()),
                reason: "Add clear crate".into(),
                verify: VerifySpec {
                    ticks: 10,
                    check_clipping: true,
                    max_tick_ms: None,
                },
                ops: vec![BusOp::SpawnEntity {
                    name: "GoodCrate".into(),
                    role: "cover".into(),
                    slot_id: "slot://env/crate".into(),
                    position: [5.0, 1.0, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    volume_id: None,
                    blueprint_id: None,
                    physics: Some(PhysicsBody::static_box(Vec3::new(0.5, 0.5, 0.5))),
                    health: None,
                    tags: vec![],
                    persistent: true,
                }],
                ..CommandBatch::default()
            })
            .expect("good crate commit");
        let crate_id = EntityId(ai_rep.spawned_entities[0]);
        assert!(rt.world.is_unreviewed(crate_id));
        assert_eq!(rt.ledger.last().unwrap().review_state, ReviewState::Unreviewed);

        // Acknowledge batch -> clears FLAG_UNREVIEWED and marks Acknowledged
        rt.acknowledge_batch(ai_rep.batch_id)
            .expect("acknowledge batch");
        assert!(!rt.world.is_unreviewed(crate_id));
        assert_eq!(
            rt.ledger.last().unwrap().review_state,
            ReviewState::Acknowledged
        );

        // Revert batch -> restores exact pre-batch world state!
        rt.revert_batch(ai_rep.batch_id).expect("revert batch");
        assert_eq!(rt.world.state_hash(), hash_after_base);
        assert_eq!(rt.world.entity_count(), 1);
        assert!(!rt.world.is_alive(crate_id));
        assert_eq!(rt.ledger.last().unwrap().review_state, ReviewState::Reverted);
    }

    #[test]
    fn live_loopback_bus_daemon_and_client_rpc_roundtrip() {
        let tmp = TempDir::new("ipc_roundtrip");
        let rt = make_runtime_with_movement_config(&tmp);
        let shared = Arc::new(RwLock::new(rt));

        let mut daemon = BusDaemon::start(Arc::clone(&shared)).expect("start BusDaemon");
        assert!(daemon.daemon_file_path().is_file());

        let mut client =
            BusClient::connect_from_project(&tmp.path).expect("connect BusClient from daemon.json");

        // 1. discover
        let disc = client.call("discover", serde_json::json!({})).expect("discover RPC");
        assert_eq!(disc["entities"], 0);

        // 2. schema
        let sch = client
            .call(
                "schema",
                serde_json::json!({ "kind": "component", "name": "Health" }),
            )
            .expect("schema RPC");
        assert_eq!(sch["name"], "Health");

        // 3. world.tx
        let tx = CommandBatch {
            actor: ActorKind::ExternalAgent("test-ipc".into()),
            reason: "Spawn floor and marker via IPC".into(),
            verify: VerifySpec {
                ticks: 5,
                check_clipping: true,
                max_tick_ms: None,
            },
            ops: vec![BusOp::SpawnEntity {
                name: "IpcMarker".into(),
                role: "spawn".into(),
                slot_id: "slot://env/marker".into(),
                position: [1.5, 0.0, -3.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                volume_id: None,
                blueprint_id: None,
                physics: Some(PhysicsBody::static_box(Vec3::new(0.5, 0.5, 0.5))),
                health: Some(100.0),
                tags: vec!["spawn".into()],
                persistent: true,
            }],
            ..CommandBatch::default()
        };
        let tx_res = client
            .call("world.tx", serde_json::to_value(&tx).unwrap())
            .expect("world.tx RPC");
        assert_eq!(tx_res["committed"], true);
        assert_eq!(tx_res["spawned_entities"].as_array().unwrap().len(), 1);

        // 4. world.query
        let q = client
            .call("world.query", serde_json::json!({ "budget_tokens": 1000 }))
            .expect("world.query RPC");
        assert_eq!(q["returned_count"], 1);
        assert_eq!(q["entities"][0]["name"], "IpcMarker");

        // 5. probe clipping
        let clip = client
            .call("probe", serde_json::json!({ "kind": "clipping" }))
            .expect("probe RPC");
        assert_eq!(clip["count"], 0);

        // 6. reviser.add -> reviser.list -> reviser.resolve
        let added = client
            .call(
                "reviser.add",
                serde_json::json!({
                    "target": "point:1.5,0.0,-3.0",
                    "message": "Check marker spacing"
                }),
            )
            .expect("reviser.add RPC");
        let rev_id = added["reviser_id"].as_str().unwrap().to_string();

        let listed = client
            .call("reviser.list", serde_json::json!({ "open_only": true }))
            .expect("reviser.list RPC");
        assert_eq!(listed["count"], 1);

        let resolved = client
            .call(
                "reviser.resolve",
                serde_json::json!({ "id": rev_id, "reply": "Verified" }),
            )
            .expect("reviser.resolve RPC");
        assert_eq!(resolved["resolved"], true);

        let listed_after = client
            .call("reviser.list", serde_json::json!({ "open_only": true }))
            .expect("reviser.list after resolve");
        assert_eq!(listed_after["count"], 0);

        // 7. status
        let status = client.call("status", serde_json::json!({})).expect("status RPC");
        assert_eq!(status["entity_count"], 1);

        // Shutdown cleans up daemon.json
        let daemon_file = daemon.daemon_file_path().to_path_buf();
        daemon.stop();
        assert!(!daemon_file.exists());
    }

    #[test]
    fn dispatcher_extracts_fenced_command_batch_json() {
        let llm_output = r#"
Here is the requested patch:
```json
{
  "reason": "Add mid-lane cover box",
  "override_locks": false,
  "verify": { "ticks": 30, "check_clipping": true },
  "ops": [
    {
      "SpawnEntity": {
        "name": "MidCover",
        "role": "cover",
        "slot_id": "slot://env/crate",
        "position": [0.0, 0.5, -12.0]
      }
    }
  ]
}
```
"#;
        let batch = extract_command_batch_json(llm_output).expect("extract fenced batch");
        assert_eq!(batch.reason, "Add mid-lane cover box");
        assert_eq!(batch.verify.ticks, 30);
        assert!(batch.verify.check_clipping);
        assert_eq!(batch.ops.len(), 1);
    }

    fn spawn_mock_http_server(
        responses: Vec<(String, String)>,
    ) -> (String, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock http server");
        let addr = listener.local_addr().expect("mock server local_addr");
        let handle = std::thread::spawn(move || {
            let mut captured_bodies = Vec::new();
            for (status, body) in responses {
                let (mut stream, _) = listener.accept().expect("accept mock http conn");
                let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
                let mut content_length: usize = 0;
                let mut line = String::new();
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line).expect("read header line");
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(val) = lower.strip_prefix("content-length:") {
                        content_length = val.trim().parse().unwrap_or(0);
                    }
                }
                let mut req_body = vec![0u8; content_length];
                if content_length > 0 {
                    reader.read_exact(&mut req_body).expect("read req body");
                }
                captured_bodies.push(String::from_utf8_lossy(&req_body).into_owned());

                let http_resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(http_resp.as_bytes()).expect("write mock http resp");
                let _ = stream.flush();
            }
            captured_bodies
        });
        (format!("http://{addr}"), handle)
    }

    #[test]
    fn list_ollama_models_parses_and_sorts_tags() {
        let tags_json = serde_json::json!({
            "models": [
                { "name": "qwen2.5-coder:14b" },
                { "name": "llama3.1:8b" },
                { "name": "qwen2.5-coder:14b" },
                { "model": "deepseek-coder-v2:16b" }
            ]
        })
        .to_string();

        let (endpoint, handle) =
            spawn_mock_http_server(vec![("200 OK".to_string(), tags_json)]);
        let models = list_ollama_models(&endpoint).expect("list_ollama_models");
        let _ = handle.join();

        assert_eq!(
            models,
            vec![
                "deepseek-coder-v2:16b".to_string(),
                "llama3.1:8b".to_string(),
                "qwen2.5-coder:14b".to_string(),
            ]
        );
    }

    #[test]
    fn build_reviser_prompt_embeds_valid_command_batch_examples() {
        let tmp = TempDir::new("prompt_examples");
        let mut rt = make_runtime_with_movement_config(&tmp);
        let rev_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Create test reviser".into(),
                ops: vec![BusOp::CreateReviser {
                    target: ReviserTarget::WorldPoint([0.0, 0.0, -5.0]),
                    message: "Add cover crate and bump move_speed".into(),
                    author: Some("human".into()),
                    allow_lock_override: false,
                    camera_pose: None,
                }],
                ..CommandBatch::default()
            })
            .expect("create reviser");
        let rev_id = &rev_rep.created_revisers[0];

        let prompt = build_reviser_prompt(&rt, rev_id, 1500).expect("build prompt");
        assert!(prompt.contains("SpawnEntity"));
        assert!(prompt.contains("SetTransform"));
        assert!(prompt.contains("SetConfig"));
        assert!(prompt.contains("movement"));

        // Verify both embedded JSON examples deserialize cleanly as CommandBatch.
        let ex1_start = prompt
            .find("Example 1 (SpawnEntity + SetTransform):")
            .expect("example 1 header");
        let ex2_start = prompt
            .find("Example 2 (SetConfig")
            .expect("example 2 header");
        let ex1_batch = extract_command_batch_json(&prompt[ex1_start..ex2_start])
            .expect("example 1 must parse as valid CommandBatch");
        assert_eq!(ex1_batch.ops.len(), 2);
        assert!(matches!(ex1_batch.ops[0], BusOp::SpawnEntity { .. }));
        assert!(matches!(ex1_batch.ops[1], BusOp::SetTransform { .. }));

        let ex2_batch = extract_command_batch_json(&prompt[ex2_start..])
            .expect("example 2 must parse as valid CommandBatch");
        assert_eq!(ex2_batch.ops.len(), 1);
        assert!(matches!(ex2_batch.ops[0], BusOp::SetConfig { .. }));
    }

    #[test]
    fn dispatch_reviser_with_retries_feeds_diagnostics_and_updates_status() {
        let tmp = TempDir::new("dispatch_retries");
        let mut rt = make_runtime_with_movement_config(&tmp);
        let rev_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Request cover crate".into(),
                ops: vec![BusOp::CreateReviser {
                    target: ReviserTarget::WorldPoint([2.0, 0.5, -6.0]),
                    message: "Spawn a cover crate at [2, 0.5, -6]".into(),
                    author: Some("human".into()),
                    allow_lock_override: false,
                    camera_pose: None,
                }],
                ..CommandBatch::default()
            })
            .expect("create reviser");
        let rev_id = rev_rep.created_revisers[0].clone();
        let shared = Arc::new(RwLock::new(rt));

        // Attempt 1 tries to SetTransform on non-existent entity -> StructuredDiagnostic fed back.
        let bad_batch = serde_json::json!({
            "reason": "Move missing entity",
            "override_locks": false,
            "verify": { "ticks": 0, "check_clipping": false },
            "ops": [
                { "SetTransform": { "entity_id": 99999999, "position": [2.0, 0.5, -6.0] } }
            ]
        })
        .to_string();
        // Attempt 2 fixes the error by spawning the requested crate.
        let good_batch = serde_json::json!({
            "reason": "Spawn cover crate at requested point",
            "override_locks": false,
            "verify": { "ticks": 5, "check_clipping": true },
            "ops": [
                {
                    "SpawnEntity": {
                        "name": "ReviserCrate",
                        "role": "cover",
                        "slot_id": "slot://env/crate",
                        "position": [2.0, 0.5, -6.0]
                    }
                }
            ]
        })
        .to_string();

        let resp1 = serde_json::json!({ "message": { "content": bad_batch } }).to_string();
        let resp2 = serde_json::json!({ "message": { "content": good_batch } }).to_string();
        let (endpoint, handle) = spawn_mock_http_server(vec![
            ("200 OK".to_string(), resp1),
            ("200 OK".to_string(), resp2),
        ]);

        let cfg = DispatcherConfig {
            provider: "ollama".to_string(),
            endpoint,
            model: "qwen2.5-coder:14b".to_string(),
            max_attempts: 3,
        };

        let report = dispatch_reviser_with_retries(&cfg, &shared, &rev_id)
            .expect("should succeed on attempt 2");
        let captured = handle.join().expect("join mock server");
        assert_eq!(captured.len(), 2);
        // Attempt 2 request must contain the StructuredDiagnostic error code from attempt 1.
        assert!(
            captured[1].contains("SAG_E010_ENTITY_NOT_FOUND"),
            "expected diagnostic feedback in attempt 2 payload, got: {}",
            captured[1]
        );
        assert!(report.committed);
        assert_eq!(report.spawned_entities.len(), 1);

        let rt_guard = shared.read();
        assert_eq!(rt_guard.revisers[&rev_id].status, ReviserStatus::ReadyForReview);
        assert!(rt_guard.revisers[&rev_id].linked_batches.contains(&report.batch_id));
    }

    #[test]
    fn dispatch_reviser_with_retries_marks_needs_human_input_on_exhaustion() {
        let tmp = TempDir::new("dispatch_exhausted");
        let mut rt = make_runtime_with_movement_config(&tmp);
        let rev_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Create failing reviser".into(),
                ops: vec![BusOp::CreateReviser {
                    target: ReviserTarget::WorldPoint([0.0, 0.0, 0.0]),
                    message: "Do something".into(),
                    author: Some("human".into()),
                    allow_lock_override: false,
                    camera_pose: None,
                }],
                ..CommandBatch::default()
            })
            .expect("create reviser");
        let rev_id = rev_rep.created_revisers[0].clone();
        let shared = Arc::new(RwLock::new(rt));

        let bad_resp = serde_json::json!({ "message": { "content": "not json at all" } }).to_string();
        let (endpoint, handle) = spawn_mock_http_server(vec![
            ("200 OK".to_string(), bad_resp.clone()),
            ("200 OK".to_string(), bad_resp),
        ]);

        let cfg = DispatcherConfig {
            provider: "ollama".to_string(),
            endpoint,
            model: "qwen2.5-coder:14b".to_string(),
            max_attempts: 2,
        };

        let err = dispatch_reviser_with_retries(&cfg, &shared, &rev_id)
            .expect_err("should fail after exhausting attempts");
        let _ = handle.join();
        assert!(err.contains("exhausted 2 attempt(s)"));

        let rt_guard = shared.read();
        assert_eq!(
            rt_guard.revisers[&rev_id].status,
            ReviserStatus::NeedsHumanInput
        );
    }

    struct CapturedHttpRequest {
        request_line: String,
        headers: Vec<String>,
        body: String,
    }

    fn spawn_detailed_mock_http_server(
        responses: Vec<(String, String)>,
    ) -> (String, std::thread::JoinHandle<Vec<CapturedHttpRequest>>) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind detailed mock http server");
        let addr = listener.local_addr().expect("detailed mock local_addr");
        let handle = std::thread::spawn(move || {
            let mut captured = Vec::new();
            for (status, body) in responses {
                let (mut stream, _) = listener.accept().expect("accept conn");
                let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
                let mut request_line = String::new();
                let _ = reader.read_line(&mut request_line);
                let mut headers = Vec::new();
                let mut content_length: usize = 0;
                let mut line = String::new();
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line).expect("read header line");
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(val) = lower.strip_prefix("content-length:") {
                        content_length = val.trim().parse().unwrap_or(0);
                    }
                    headers.push(line.trim().to_string());
                }
                let mut req_body = vec![0u8; content_length];
                if content_length > 0 {
                    reader.read_exact(&mut req_body).expect("read req body");
                }
                captured.push(CapturedHttpRequest {
                    request_line: request_line.trim().to_string(),
                    headers,
                    body: String::from_utf8_lossy(&req_body).into_owned(),
                });

                let http_resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(http_resp.as_bytes()).expect("write resp");
                let _ = stream.flush();
            }
            captured
        });
        (format!("http://{addr}"), handle)
    }

    #[test]
    fn connector_provider_defaults_switch_and_persistence_work() {
        assert_eq!(AiProviderKind::ALL.len(), 7);
        assert_eq!(AiProviderKind::Ollama.default_endpoint(), "http://localhost:11434");
        assert_eq!(AiProviderKind::LmStudio.default_endpoint(), "http://localhost:1234/v1");
        assert_eq!(AiProviderKind::OpenAi.default_endpoint(), "https://api.openai.com/v1");
        assert_eq!(AiProviderKind::Anthropic.default_endpoint(), "https://api.anthropic.com");
        assert_eq!(
            AiProviderKind::Gemini.default_endpoint(),
            "https://generativelanguage.googleapis.com"
        );
        assert_eq!(
            AiProviderKind::CustomOpenAi.default_endpoint(),
            "http://localhost:8080/v1"
        );
        assert_eq!(AiProviderKind::ExternalAgent.default_endpoint(), "");

        assert!(!AiProviderKind::Ollama.requires_api_key());
        assert!(!AiProviderKind::LmStudio.requires_api_key());
        assert!(AiProviderKind::OpenAi.requires_api_key());
        assert!(AiProviderKind::Anthropic.requires_api_key());
        assert!(AiProviderKind::Gemini.requires_api_key());
        assert!(!AiProviderKind::CustomOpenAi.requires_api_key());
        assert!(!AiProviderKind::ExternalAgent.requires_api_key());

        assert!(AiProviderKind::Ollama.supports_model_discovery());
        assert!(AiProviderKind::Gemini.supports_model_discovery());
        assert!(!AiProviderKind::ExternalAgent.supports_model_discovery());

        let mut cfg = AiConnectorConfig::default();
        assert_eq!(cfg.provider, AiProviderKind::Ollama);
        assert_eq!(cfg.max_attempts, 3);
        assert!((cfg.temperature - 0.2).abs() < 1e-6);

        cfg.switch_provider(AiProviderKind::Anthropic);
        assert_eq!(cfg.provider, AiProviderKind::Anthropic);
        assert_eq!(cfg.endpoint, "https://api.anthropic.com");
        assert_eq!(cfg.model, AiProviderKind::Anthropic.default_model());

        // User-local path check
        let path = connector_config_path();
        assert_eq!(
            path.file_name().and_then(|s| s.to_str()),
            Some("ai_connector.json")
        );

        // Save/load roundtrip + corrupt fallback using temp dir
        let tmp = TempDir::new("connector_persist");
        let cfg_file = tmp.path.join("nested").join("ai_connector.json");
        assert_eq!(
            connector::load_connector_config_from(&cfg_file),
            AiConnectorConfig::default()
        );

        cfg.api_key = "sk-test-secret".to_string();
        connector::save_connector_config_to(&cfg_file, &cfg).expect("save connector cfg");
        let loaded = connector::load_connector_config_from(&cfg_file);
        assert_eq!(loaded, cfg);

        std::fs::write(&cfg_file, "{ invalid json").expect("write corrupt");
        assert_eq!(
            connector::load_connector_config_from(&cfg_file),
            AiConnectorConfig::default()
        );
    }

    #[test]
    fn discover_and_test_connector_cover_all_providers() {
        // 1. Ollama
        let ollama_tags = serde_json::json!({
            "models": [
                { "name": "qwen2.5-coder:14b" },
                { "name": "llama3.2:latest" }
            ]
        })
        .to_string();
        let (ep, h) = spawn_detailed_mock_http_server(vec![
            ("200 OK".into(), ollama_tags.clone()),
            ("200 OK".into(), ollama_tags),
        ]);
        let mut cfg = AiConnectorConfig {
            provider: AiProviderKind::Ollama,
            endpoint: ep,
            model: "qwen2.5-coder:14b".into(),
            ..AiConnectorConfig::default()
        };
        let models = discover_provider_models(&cfg).expect("ollama models");
        assert_eq!(models, vec!["llama3.2:latest", "qwen2.5-coder:14b"]);
        let status = test_connector(&cfg).expect("ollama test");
        assert!(status.contains("Connected to Ollama"));
        assert!(status.contains("qwen2.5-coder:14b"));
        let reqs = h.join().unwrap();
        assert!(reqs[0].request_line.starts_with("GET /api/tags"));

        // 2. OpenAI (with Bearer auth)
        let openai_models = serde_json::json!({
            "data": [
                { "id": "gpt-4o" },
                { "id": "gpt-4o-mini" }
            ]
        })
        .to_string();
        let (ep, h) = spawn_detailed_mock_http_server(vec![("200 OK".into(), openai_models)]);
        cfg.provider = AiProviderKind::OpenAi;
        cfg.endpoint = format!("{ep}/v1");
        cfg.api_key = String::new();
        assert!(discover_provider_models(&cfg).is_err());
        cfg.api_key = "sk-openai-test".into();
        let models = discover_provider_models(&cfg).expect("openai models");
        assert_eq!(models, vec!["gpt-4o", "gpt-4o-mini"]);
        let reqs = h.join().unwrap();
        assert!(reqs[0].request_line.starts_with("GET /v1/models"));
        assert!(reqs[0]
            .headers
            .iter()
            .any(|hdr| hdr.eq_ignore_ascii_case("authorization: bearer sk-openai-test")));

        // 3. Anthropic curated discovery + key check
        cfg.provider = AiProviderKind::Anthropic;
        cfg.api_key = String::new();
        assert!(discover_provider_models(&cfg).is_err());
        cfg.api_key = "sk-ant-test".into();
        let claude_models = discover_provider_models(&cfg).expect("anthropic curated");
        assert!(claude_models.contains(&"claude-sonnet-4-20250514".to_string()));
        assert!(claude_models.contains(&"claude-opus-4-20250514".to_string()));

        // 4. Gemini filtering generateContent + stripping models/ prefix
        let gemini_models = serde_json::json!({
            "models": [
                {
                    "name": "models/gemini-2.5-flash",
                    "supportedGenerationMethods": ["generateContent", "countTokens"]
                },
                {
                    "name": "models/text-embedding-004",
                    "supportedGenerationMethods": ["embedContent"]
                },
                {
                    "name": "models/gemini-2.5-pro",
                    "supportedGenerationMethods": ["generateContent"]
                }
            ]
        })
        .to_string();
        let (ep, h) = spawn_detailed_mock_http_server(vec![("200 OK".into(), gemini_models)]);
        cfg.provider = AiProviderKind::Gemini;
        cfg.endpoint = ep;
        cfg.api_key = "AIza-secret".into();
        let g_models = discover_provider_models(&cfg).expect("gemini models");
        assert_eq!(g_models, vec!["gemini-2.5-flash", "gemini-2.5-pro"]);
        let reqs = h.join().unwrap();
        assert!(reqs[0]
            .request_line
            .starts_with("GET /v1beta/models?key=AIza-secret"));

        // 5. ExternalAgent
        cfg.provider = AiProviderKind::ExternalAgent;
        assert_eq!(
            discover_provider_models(&cfg).expect("external models"),
            vec!["external-cli"]
        );
        assert!(test_connector(&cfg).expect("external test").contains("External Agent"));
    }

    #[test]
    fn call_provider_chat_supports_all_live_http_apis_and_redacts_secrets() {
        let history = vec![("user".to_string(), "Ping engine".to_string())];

        // 1. Ollama /api/chat
        let (ep, h) = spawn_detailed_mock_http_server(vec![(
            "200 OK".into(),
            serde_json::json!({ "message": { "content": "ollama-ok" } }).to_string(),
        )]);
        let cfg = AiConnectorConfig {
            provider: AiProviderKind::Ollama,
            endpoint: ep,
            model: "qwen2.5-coder:14b".into(),
            ..AiConnectorConfig::default()
        };
        assert_eq!(
            call_provider_chat(&cfg, "sys", &history).expect("ollama chat"),
            "ollama-ok"
        );
        let reqs = h.join().unwrap();
        assert!(reqs[0].request_line.starts_with("POST /api/chat"));
        assert!(reqs[0].body.contains("\"role\":\"system\""));

        // 2. OpenAI / LM Studio / CustomOpenAi /chat/completions
        let (ep, h) = spawn_detailed_mock_http_server(vec![(
            "200 OK".into(),
            serde_json::json!({
                "choices": [{ "message": { "content": "openai-ok" } }]
            })
            .to_string(),
        )]);
        let cfg = AiConnectorConfig {
            provider: AiProviderKind::OpenAi,
            endpoint: format!("{ep}/v1"),
            model: "gpt-4o-mini".into(),
            api_key: "sk-live-key".into(),
            ..AiConnectorConfig::default()
        };
        assert_eq!(
            call_provider_chat(&cfg, "sys", &history).expect("openai chat"),
            "openai-ok"
        );
        let reqs = h.join().unwrap();
        assert!(reqs[0].request_line.starts_with("POST /v1/chat/completions"));
        assert!(reqs[0]
            .headers
            .iter()
            .any(|hdr| hdr.eq_ignore_ascii_case("authorization: bearer sk-live-key")));

        // 3. Anthropic /v1/messages
        let (ep, h) = spawn_detailed_mock_http_server(vec![(
            "200 OK".into(),
            serde_json::json!({
                "content": [{ "type": "text", "text": "anthropic-ok" }]
            })
            .to_string(),
        )]);
        let cfg = AiConnectorConfig {
            provider: AiProviderKind::Anthropic,
            endpoint: ep,
            model: "claude-sonnet-4-20250514".into(),
            api_key: "sk-ant-live".into(),
            ..AiConnectorConfig::default()
        };
        assert_eq!(
            call_provider_chat(&cfg, "sys-anthropic", &history).expect("anthropic chat"),
            "anthropic-ok"
        );
        let reqs = h.join().unwrap();
        assert!(reqs[0].request_line.starts_with("POST /v1/messages"));
        assert!(reqs[0]
            .headers
            .iter()
            .any(|hdr| hdr.eq_ignore_ascii_case("x-api-key: sk-ant-live")));
        assert!(reqs[0]
            .headers
            .iter()
            .any(|hdr| hdr.eq_ignore_ascii_case("anthropic-version: 2023-06-01")));
        assert!(reqs[0].body.contains("\"system\":\"sys-anthropic\""));

        // 4. Gemini /v1beta/models/{model}:generateContent + API key redaction on HTTP error
        let (ep, h) = spawn_detailed_mock_http_server(vec![
            (
                "200 OK".into(),
                serde_json::json!({
                    "candidates": [{ "content": { "parts": [{ "text": "gemini-ok" }] } }]
                })
                .to_string(),
            ),
            (
                "403 Forbidden".into(),
                serde_json::json!({
                    "error": { "message": "API key invalid" }
                })
                .to_string(),
            ),
        ]);
        let cfg = AiConnectorConfig {
            provider: AiProviderKind::Gemini,
            endpoint: ep,
            model: "gemini-2.5-flash".into(),
            api_key: "AIza-SUPER-SECRET".into(),
            ..AiConnectorConfig::default()
        };
        assert_eq!(
            call_provider_chat(&cfg, "sys-gemini", &history).expect("gemini chat"),
            "gemini-ok"
        );
        let err = call_provider_chat(&cfg, "sys-gemini", &history).unwrap_err();
        assert!(err.contains("HTTP 403"));
        assert!(err.contains("API key invalid"));
        assert!(
            !err.contains("AIza-SUPER-SECRET"),
            "Gemini API key must be redacted from error messages: {err}"
        );
        let reqs = h.join().unwrap();
        assert!(reqs[0]
            .request_line
            .starts_with("POST /v1beta/models/gemini-2.5-flash:generateContent?key=AIza-SUPER-SECRET"));
        assert!(reqs[0].body.contains("systemInstruction"));

        // 5. ExternalAgent returns clear error
        let mut ext_cfg = AiConnectorConfig::default();
        ext_cfg.switch_provider(AiProviderKind::ExternalAgent);
        assert!(call_provider_chat(&ext_cfg, "sys", &history).is_err());
    }

    #[test]
    fn engine_chat_context_tag_prompt_and_response_parser_work() {
        let tmp = TempDir::new("chat_prompt");
        let mut rt = make_runtime_with_movement_config(&tmp);
        let rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Spawn exit gate".into(),
                ops: vec![BusOp::SpawnEntity {
                    name: "ExitGate".into(),
                    role: "exit".into(),
                    slot_id: "slot://env/gate".into(),
                    position: [0.0, 0.0, -24.0],
                    rotation_deg: [0.0, 180.0, 0.0],
                    scale: [2.0, 3.0, 1.0],
                    volume_id: None,
                    blueprint_id: None,
                    physics: None,
                    health: None,
                    tags: vec!["exit".into()],
                    persistent: true,
                }],
                ..CommandBatch::default()
            })
            .expect("spawn gate");
        let gate_id = rep.spawned_entities[0];
        rt.set_entity_lock(EntityId(gate_id), true).expect("lock gate");

        let ctx = EngineChatContext {
            selected_entity: Some(gate_id),
            selected_volume: None,
            camera_pos: [0.0, 6.0, -10.0],
            camera_target: [0.0, 0.0, -24.0],
            active_mode: "Editor".into(),
        };

        let tag = format_context_tag(&rt, &ctx);
        assert!(tag.contains("Selected ExitGate (#"));
        assert!(tag.contains("Looking at (0.0, 0.0, -24.0)"));

        let prompt = build_engine_context_system_prompt(&rt, &ctx);
        assert!(prompt.contains("ExitGate"));
        assert!(prompt.contains("\"locked\":true"));
        assert!(prompt.contains("movement"));
        assert!(prompt.contains("move_speed"));
        assert!(prompt.contains("Example 1"));
        assert!(prompt.contains("Example 2"));

        // Verify parser handles fenced envelope, null batch, raw CommandBatch, and plain text.
        let fenced_envelope = r#"```json
{
  "reply": "Placed a crate near the gate.",
  "batch": {
    "reason": "Spawn crate",
    "ops": [
      {
        "SpawnEntity": {
          "name": "GateCrate",
          "role": "cover",
          "slot_id": "slot://env/crate",
          "position": [2.0, 0.5, -22.0]
        }
      }
    ]
  }
}
```"#;
        let (reply, batch) = parse_engine_chat_response(fenced_envelope);
        assert_eq!(reply, "Placed a crate near the gate.");
        assert_eq!(batch.expect("expected batch").ops.len(), 1);

        let info_envelope = r#"{"reply": "ExitGate is currently locked at (0, 0, -24).", "batch": null}"#;
        let (reply, batch) = parse_engine_chat_response(info_envelope);
        assert_eq!(reply, "ExitGate is currently locked at (0, 0, -24).");
        assert!(batch.is_none());

        let raw_batch = r#"{"reason": "Raw batch test", "ops": [{"SetConfig": {"config": "movement", "field": "move_speed", "value": {"Float": 10.0}}}]}"#;
        let (reply, batch) = parse_engine_chat_response(raw_batch);
        assert_eq!(reply, "Raw batch test");
        assert!(batch.is_some());

        let plain = "There are currently 1 entities in the scene.";
        let (reply, batch) = parse_engine_chat_response(plain);
        assert_eq!(reply, plain);
        assert!(batch.is_none());
    }

    #[test]
    fn run_engine_chat_turn_executes_batches_retries_diagnostics_and_handles_questions() {
        let tmp = TempDir::new("chat_turn");
        let rt = make_runtime_with_movement_config(&tmp);
        let shared = Arc::new(RwLock::new(rt));

        // 1. Informational question -> batch: null, no world mutation
        let info_resp = serde_json::json!({
            "choices": [{
                "message": {
                    "content": r#"{"reply": "Move speed is currently 7.5 m/s.", "batch": null}"#
                }
            }]
        })
        .to_string();

        // 2. Mutation attempt 1 fails SAG_E010_ENTITY_NOT_FOUND -> attempt 2 spawns crate & commits!
        let bad_edit = serde_json::json!({
            "reply": "Moving nonexistent entity",
            "batch": {
                "reason": "Move missing entity",
                "ops": [
                    { "SetTransform": { "entity_id": 987654321, "position": [1.0, 0.0, -5.0] } }
                ]
            }
        })
        .to_string();
        let good_edit = serde_json::json!({
            "reply": "Spawned a cover crate where you're looking.",
            "batch": {
                "reason": "Spawn cover crate at camera target",
                "verify": { "ticks": 5, "check_clipping": true },
                "ops": [
                    {
                        "SpawnEntity": {
                            "name": "ChatCrate",
                            "role": "cover",
                            "slot_id": "slot://env/crate",
                            "position": [0.0, 0.5, -8.0]
                        }
                    }
                ]
            }
        })
        .to_string();

        let (ep, h) = spawn_detailed_mock_http_server(vec![
            ("200 OK".into(), info_resp),
            (
                "200 OK".into(),
                serde_json::json!({ "choices": [{ "message": { "content": bad_edit } }] })
                    .to_string(),
            ),
            (
                "200 OK".into(),
                serde_json::json!({ "choices": [{ "message": { "content": good_edit } }] })
                    .to_string(),
            ),
        ]);

        let cfg = AiConnectorConfig {
            provider: AiProviderKind::LmStudio,
            endpoint: format!("{ep}/v1"),
            model: "local-qwen".into(),
            max_attempts: 3,
            ..AiConnectorConfig::default()
        };
        let ctx = EngineChatContext {
            selected_entity: None,
            selected_volume: None,
            camera_pos: [0.0, 5.0, 0.0],
            camera_target: [0.0, 0.5, -8.0],
            active_mode: "Editor".into(),
        };

        let info_turn = run_engine_chat_turn(&cfg, &shared, &ctx, &[], "What is my move speed?")
            .expect("info turn");
        assert_eq!(info_turn.reply_text, "Move speed is currently 7.5 m/s.");
        assert!(info_turn.report.is_none());
        assert_eq!(shared.read().world.entity_count(), 0);

        let edit_turn = run_engine_chat_turn(&cfg, &shared, &ctx, &[], "Put a crate here")
            .expect("edit turn should succeed on retry");
        assert_eq!(
            edit_turn.reply_text,
            "Spawned a cover crate where you're looking."
        );
        let report = edit_turn.report.expect("expected committed report");
        assert!(report.committed);
        assert_eq!(report.verified_ticks, 5);
        assert_eq!(report.spawned_entities.len(), 1);
        assert_eq!(shared.read().world.entity_count(), 1);
        assert_eq!(
            shared.read().ledger.last().unwrap().actor_label,
            ActorKind::Dispatcher("local-qwen".to_string()).label()
        );

        let reqs = h.join().unwrap();
        assert_eq!(reqs.len(), 3);
        assert!(
            reqs[2].body.contains("SAG_E010_ENTITY_NOT_FOUND"),
            "attempt 2 must receive StructuredDiagnostic feedback"
        );
    }

    #[test]
    fn dispatch_reviser_with_connector_works_with_anthropic_and_retries() {
        let tmp = TempDir::new("dispatch_connector");
        let mut rt = make_runtime_with_movement_config(&tmp);
        let rev_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Create reviser for connector test".into(),
                ops: vec![BusOp::CreateReviser {
                    target: ReviserTarget::WorldPoint([3.0, 0.5, -4.0]),
                    message: "Add a barrier at [3, 0.5, -4]".into(),
                    author: Some("human".into()),
                    allow_lock_override: false,
                    camera_pose: None,
                }],
                ..CommandBatch::default()
            })
            .expect("create reviser");
        let rev_id = rev_rep.created_revisers[0].clone();
        let shared = Arc::new(RwLock::new(rt));

        let bad_batch = serde_json::json!({
            "reason": "Wrong entity",
            "ops": [{ "DespawnEntity": { "entity_id": 123456789 } }]
        })
        .to_string();
        let good_batch = serde_json::json!({
            "reason": "Place barrier per reviser",
            "verify": { "ticks": 5, "check_clipping": true },
            "ops": [{
                "SpawnEntity": {
                    "name": "AnthropicBarrier",
                    "role": "cover",
                    "slot_id": "slot://env/crate",
                    "position": [3.0, 0.5, -4.0]
                }
            }]
        })
        .to_string();

        let (ep, h) = spawn_detailed_mock_http_server(vec![
            (
                "200 OK".into(),
                serde_json::json!({ "content": [{ "type": "text", "text": bad_batch }] })
                    .to_string(),
            ),
            (
                "200 OK".into(),
                serde_json::json!({ "content": [{ "type": "text", "text": good_batch }] })
                    .to_string(),
            ),
        ]);

        let cfg = AiConnectorConfig {
            provider: AiProviderKind::Anthropic,
            endpoint: ep,
            model: "claude-sonnet-4-20250514".into(),
            api_key: "sk-ant-reviser".into(),
            max_attempts: 3,
            temperature: 0.1,
        };

        let report = dispatch_reviser_with_connector(&cfg, &shared, &rev_id)
            .expect("connector reviser dispatch should succeed on attempt 2");
        assert!(report.committed);
        assert_eq!(report.spawned_entities.len(), 1);
        assert_eq!(
            shared.read().revisers[&rev_id].status,
            ReviserStatus::ReadyForReview
        );

        let reqs = h.join().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[0].request_line.starts_with("POST /v1/messages"));
        assert!(reqs[1].body.contains("SAG_E010_ENTITY_NOT_FOUND"));
    }
}
