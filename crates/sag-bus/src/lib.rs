//! `sag-bus` — Lock-Free Local Control Plane, Authenticated Session-Lease Gate (`Open Engine for Connect`),
//! Strictly Append-Only Engine Message Board (`.sag/board.jsonl`), Wait-Free `ArcSwap<PublishedWorldView>`,
//! `memmap2` Shared-Memory Bulk Arena, Progressive Schema Discovery, Spatial Probes, and Speculative CoW Transactions.

pub mod board;
pub mod connect;
pub mod ipc;
pub mod ledger;
pub mod protocol;
pub mod published;
pub mod revisers;
pub mod shm;
pub mod state;
pub mod volumes;

pub use board::{
    board_file_path, AgentWorkState, BoardAuthor, BoardEnvelope, BoardMessage, BoardService,
    ComponentReqKind, FoldedBoardEntry, ReviserEventKind, TopicMask, VerifyReportKind,
    VolumeEventKind, WatchPollEvent, WatchSubscription,
};
pub use connect::{
    check_offline_split_brain, constant_time_eq, editor_lock_path, generate_session_token,
    is_process_alive, remove_editor_lock_if_owned, write_editor_lock, ActiveLeaseSummary,
    DaemonInfo, EditorLockInfo, SessionLeaseRegistry,
};
pub use ipc::{daemon_info_path, dispatch_rpc, BusClient, BusDaemon, CustomRpcHandler};
pub use ledger::{
    append_ledger_jsonl, append_ledger_transition_jsonl, load_ledger_jsonl, ChangeLedgerEntry,
    EntityChangeKind, EntityChangeRecord, LedgerStateTransition, ReviewState,
};
pub use protocol::{
    bus_op_schema_json, ActorKind, BatchExecutionReport, BusError, BusOp, BusRequest, BusResponse,
    CommandBatch, DiagnosticSeverity, DiagnosticTarget, EntityRef, RpcError, StructuredDiagnostic,
    TerrainBusOpKind, VerifySpec, WorldPosSpec, KNOWN_BUS_OP_NAMES,
};
pub use published::{
    atomic_save_level_ron, AsyncPersistenceWorker, BusIngestQueue, InstanceRouter,
    PublishedWorldView, QueryCursor, SpatialQueryIndex,
};
pub use revisers::{
    delete_reviser_from_project, load_revisers_from_project, parse_reviser_target,
    reviser_file_path, save_reviser_to_project, CameraPose, ReviserMessage, ReviserStatus,
    ReviserTarget, ReviserTicket,
};
pub use shm::{
    decode_bulk_transforms, encode_bulk_transforms, resolve_bulk_payload, BulkInstanceTransform,
    BulkPayloadRef, ShmBulkArena,
};
pub use state::{
    closest_match, euler_deg_to_quat, quat_to_euler_ypr_deg, NetVerifyRequestParams,
    ProjectManifest, ProjectRuntime,
};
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
    use sag_assets::ObjectBundleManifest;
    use sag_config::{ConfigDocument, ConfigFieldDef, ConfigValue};
    use sag_world::{load_level_ron, EntityId, LocalTransform, PhysicsBody};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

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

        let comp = rt.schema_json("component", "LocalTransform").unwrap();
        assert_eq!(comp["name"], "LocalTransform");
        let cfg = rt.schema_json("config", "movement").unwrap();
        assert_eq!(cfg["title"], "movement");
        let bp = rt.schema_json("blueprint", "SpawnProjectile").unwrap();
        assert_eq!(bp["name"], "SpawnProjectile");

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

        let tight = rt.query_world(Some("vol/courtyard"), 180, false);
        let returned = tight["returned_count"].as_u64().unwrap();
        let remaining = tight["remaining_count"].as_u64().unwrap();
        let est_tokens = tight["estimated_tokens"].as_u64().unwrap();
        assert_eq!(tight["total_matched"], 40);
        assert!(returned > 0 && returned < 40, "expected truncation, got {returned}");
        assert_eq!(returned + remaining, 40);
        assert!(est_tokens <= 180, "estimated tokens {est_tokens} exceeded 180");

        let full = rt.query_world(Some("vol/courtyard"), 5000, false);
        assert_eq!(full["returned_count"], 40);
        assert_eq!(full["remaining_count"], 0);
    }

    #[test]
    fn lock_guard_blocks_human_locked_and_human_tuned_unless_reviser_overrides() {
        let tmp = TempDir::new("lock_guard");
        let mut rt = make_runtime_with_movement_config(&tmp);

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

        let err_cfg = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("agent".into()),
                reason: "Lower move speed".into(),
                override_locks: true,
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
        assert_eq!(rt.world.state_hash(), hash_after_base);
        assert_eq!(rt.world.entity_count(), 1);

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

        rt.acknowledge_batch(ai_rep.batch_id)
            .expect("acknowledge batch");
        assert!(!rt.world.is_unreviewed(crate_id));
        assert_eq!(
            rt.ledger.last().unwrap().review_state,
            ReviewState::Acknowledged
        );

        // Verify ledger reload preserves Acknowledged state!
        let reloaded_ack = load_ledger_jsonl(&tmp.path);
        assert_eq!(
            reloaded_ack.last().unwrap().review_state,
            ReviewState::Acknowledged
        );

        rt.revert_batch(ai_rep.batch_id).expect("revert batch");
        assert_eq!(rt.world.state_hash(), hash_after_base);
        assert_eq!(rt.world.entity_count(), 1);
        assert!(!rt.world.is_alive(crate_id));
        assert_eq!(rt.ledger.last().unwrap().review_state, ReviewState::Reverted);

        // Verify ledger reload preserves Reverted state!
        let reloaded_rev = load_ledger_jsonl(&tmp.path);
        assert_eq!(
            reloaded_rev.last().unwrap().review_state,
            ReviewState::Reverted
        );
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

        let disc = client.call("discover", serde_json::json!({})).expect("discover RPC");
        assert_eq!(disc["entities"], 0);

        let sch = client
            .call(
                "schema",
                serde_json::json!({ "kind": "component", "name": "Health" }),
            )
            .expect("schema RPC");
        assert_eq!(sch["name"], "Health");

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

        let q = client
            .call("world.query", serde_json::json!({ "budget_tokens": 1000 }))
            .expect("world.query RPC");
        assert_eq!(q["returned_count"], 1);
        assert_eq!(q["entities"][0]["name"], "IpcMarker");

        let clip = client
            .call("probe", serde_json::json!({ "kind": "clipping" }))
            .expect("probe RPC");
        assert_eq!(clip["count"], 0);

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

        let status = client.call("status", serde_json::json!({})).expect("status RPC");
        assert_eq!(status["entity_count"], 1);

        // Shutdown flushes AsyncPersistenceWorker so live IPC world.tx edits persist on disk!
        let daemon_file = daemon.daemon_file_path().to_path_buf();
        daemon.stop();
        assert!(!daemon_file.exists());

        let persisted_level = tmp.path.join("world/levels/arena_01.ron");
        assert!(
            persisted_level.is_file(),
            "live IPC world.tx must persist level manifest on daemon stop!"
        );
        let reloaded = load_level_ron(&persisted_level).expect("reload persisted level");
        assert_eq!(reloaded.entity_count(), 1);
    }

    #[test]
    fn connect_auth_token_lease_and_split_brain_editor_lock_guard() {
        let tmp = TempDir::new("connect_auth_split_brain");
        let rt = make_runtime_with_movement_config(&tmp);
        let shared = Arc::new(RwLock::new(rt));

        // 1. Live editor with Connect CLOSED -> refuses unforced offline fallback (`SAG_E001_CONNECT_CLOSED`)
        write_editor_lock(&tmp.path, false).expect("write closed editor.lock");
        let split_err = check_offline_split_brain(&tmp.path, false).unwrap_err();
        assert_eq!(split_err.code, "SAG_E001_CONNECT_CLOSED");
        assert!(check_offline_split_brain(&tmp.path, true).is_ok());

        // 2. Open Engine for Connect -> unauthenticated or wrong-token client is rejected (`SAG_E002_UNAUTHORIZED`)
        let mut daemon = BusDaemon::start(Arc::clone(&shared)).expect("start BusDaemon");
        let mut unauth_client =
            BusClient::connect(&daemon.addr().to_string()).expect("connect raw socket");
        let err = unauth_client
            .call("discover", serde_json::json!({}))
            .expect_err("unauthenticated request must fail");
        assert!(err.to_string().contains("SAG_E002_UNAUTHORIZED"));

        // 3. Authenticated `connect` registers 90s renewable session lease
        let mut auth_client = BusClient::connect_from_project(&tmp.path).expect("auth client");
        auth_client.set_agent_id("antigravity-cli");
        let hs = auth_client
            .call("connect", serde_json::json!({ "agent_id": "antigravity-cli" }))
            .expect("connect handshake");
        assert_eq!(hs["connected"], true);
        assert_eq!(hs["protocol_version"], 2);
        assert_eq!(
            daemon.leases().primary_agent().as_deref(),
            Some("antigravity-cli")
        );

        daemon.stop();
        remove_editor_lock_if_owned(&tmp.path);
        assert!(check_offline_split_brain(&tmp.path, false).is_ok());
    }

    #[test]
    fn append_only_board_jsonl_folds_board_ack_without_mutating_lines_and_conflates_watch() {
        let tmp = TempDir::new("board_jsonl");
        let board = BoardService::open(&tmp.path);

        let sub_prompts_only = board.subscribe(TopicMask(TopicMask::PROMPT), None);
        let sub_all = board.subscribe(TopicMask::ALL, None);

        let e1 = board
            .append(
                BoardAuthor::Human,
                BoardMessage::LevelBlockoutPrompt {
                    level_id: "arena_01".into(),
                    prompt_markdown: "Add two flanking towers".into(),
                    target_game_mode: Some("arena".into()),
                    volume_ids: vec!["vol/courtyard".into()],
                    ref_images: vec![],
                },
            )
            .expect("append prompt");
        assert_eq!(e1.seq, 1);

        let raw_line_1 = std::fs::read_to_string(board_file_path(&tmp.path))
            .expect("read board.jsonl")
            .lines()
            .next()
            .unwrap()
            .to_string();

        // Post 300 AgentStatus messages rapidly -> bounded 256-slot ring conflates without blocking!
        for step in 0..300u64 {
            board
                .append(
                    BoardAuthor::CliAgent("codex".into()),
                    BoardMessage::AgentStatus {
                        agent_id: "codex".into(),
                        state: AgentWorkState::Editing,
                        active_seq: Some(1),
                        summary: format!("Step {step}"),
                    },
                )
                .expect("append status");
        }

        // Topic-filtered subscriber ONLY received seq 1 (LevelBlockoutPrompt), zero AgentStatus noise!
        match sub_prompts_only.recv_timeout(Duration::from_millis(20)) {
            WatchPollEvent::Envelope { envelope, .. } => assert_eq!(envelope.seq, 1),
            other => panic!("expected seq 1 prompt event, got {other:?}"),
        }
        assert_eq!(
            sub_prompts_only.recv_timeout(Duration::from_millis(5)),
            WatchPollEvent::Keepalive
        );

        // Unfiltered subscriber receives seq 1 followed by conflated latest AgentStatus (with lagged_seq > 0)
        let first = sub_all.recv_timeout(Duration::from_millis(20));
        assert!(matches!(first, WatchPollEvent::Envelope { envelope, .. } if envelope.seq == 1));
        match sub_all.recv_timeout(Duration::from_millis(20)) {
            WatchPollEvent::Envelope {
                envelope,
                lagged_seq,
            } => {
                assert_eq!(envelope.seq, 301);
                assert!(lagged_seq >= 2);
            }
            other => panic!("expected conflated status, got {other:?}"),
        }

        // Append BoardAck for seq 1 -> line 1 on disk MUST remain 100% byte-identical!
        board
            .ack(BoardAuthor::Human, vec![1], Some("Approved towers".into()))
            .expect("ack seq 1");
        let after_lines: Vec<String> = std::fs::read_to_string(board_file_path(&tmp.path))
            .expect("read board.jsonl after ack")
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(
            after_lines[0], raw_line_1,
            "line 1 in .sag/board.jsonl must never be mutated in-place!"
        );

        // Reload BoardService from disk -> folded acked_by materializes Human!
        let reloaded = BoardService::open(&tmp.path);
        let listed = reloaded.list(None, false, 10);
        let prompt_entry = listed.iter().find(|e| e.seq == 1).expect("seq 1 entry");
        assert_eq!(prompt_entry.acked_by, vec!["Human".to_string()]);
        assert_eq!(reloaded.unread_count(), 0);
    }

    #[test]
    fn v2_bus_ops_archetype_propagate_batch_local_shm_bulk_soa_and_pie_verify() {
        let tmp = TempDir::new("v2_bus_ops");
        let mut rt = ProjectRuntime::new_empty(&tmp.path);

        // 1. UpsertArchetype + SpawnInstance parent/child using BatchLocal + SetEntityLocks
        let default_slot = sag_assets::AssetSlot {
            kind: sag_assets::AssetKind::Mesh3D,
            semantic_role: sag_assets::SemanticRole::Character,
            bounds_local: sag_assets::Aabb::new([-0.7, 0.0, -0.7], [0.7, 2.2, 0.7]),
            pivot: sag_assets::PivotKind::BottomCenter,
            collider: sag_assets::ColliderSpec::Box {
                half_extents: [0.7, 1.1, 0.7],
            },
            proxy_recipe: sag_assets::ProxyRecipe::Cylinder { segments: 12 },
            sockets: Vec::new(),
            budgets: sag_assets::MeshBudget::default(),
            override_policy: sag_assets::OverridePolicy::AllowHumanAndAi,
        };
        let turret_manifest = ObjectBundleManifest::from_legacy_slot(
            "turret_guard",
            "Turret Guard",
            Some("slot://npc/turret_guard".into()),
            &default_slot,
        );
        let barrel_manifest = ObjectBundleManifest::from_legacy_slot(
            "turret_barrel",
            "Turret Barrel",
            None,
            &default_slot,
        );

        let rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("antigravity".into()),
                linked_board_seqs: vec![1],
                reason: "Create turret archetype & prefab hierarchy".into(),
                ops: vec![
                    BusOp::UpsertArchetype {
                        manifest: Box::new(turret_manifest.clone()),
                    },
                    BusOp::UpsertArchetype {
                        manifest: Box::new(barrel_manifest),
                    },
                    BusOp::SpawnInstance {
                        local_ref: Some("base".into()),
                        name: "NorthTurret".into(),
                        archetype_id: "turret_guard".into(),
                        pos: WorldPosSpec::Flat([0.0, 1.1, -12.0]),
                        rotation_ypr_deg: [180.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                        parent: None,
                        volume_id: None,
                        overrides: BTreeMap::new(),
                        tags: vec!["enemy".into()],
                        persistent: true,
                    },
                    BusOp::SpawnInstance {
                        local_ref: Some("barrel".into()),
                        name: "NorthTurretBarrel".into(),
                        archetype_id: "turret_barrel".into(),
                        pos: WorldPosSpec::Flat([0.0, 0.8, 0.4]),
                        rotation_ypr_deg: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                        parent: Some((EntityRef::BatchLocal("base".into()), None)),
                        volume_id: None,
                        overrides: BTreeMap::new(),
                        tags: vec![],
                        persistent: true,
                    },
                ],
                ..CommandBatch::default()
            })
            .expect("v2 prefab batch");
        assert_eq!(rep.spawned_entities.len(), 2);
        let base_eid = EntityId(rep.spawned_entities[0]);
        let barrel_eid = EntityId(rep.spawned_entities[1]);
        assert_eq!(rt.world.parent_of(barrel_eid), Some(base_eid));
        assert!(tmp.path.join("objects/turret_guard/archetype.ron").is_file());

        // Lock transform on base_eid (Human): AI SetTransform must fail, but UpsertArchetype propagates!
        rt.execute_batch(CommandBatch {
            actor: ActorKind::Human,
            reason: "Lock turret placement".into(),
            ops: vec![BusOp::SetEntityLocks {
                entity_id: base_eid.raw(),
                transform_locked: Some(true),
                instance_locked: Some(false),
            }],
            ..CommandBatch::default()
        })
        .expect("set transform lock");

        let lock_err = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("antigravity".into()),
                reason: "Try moving TransformLocked turret".into(),
                ops: vec![BusOp::SetTransform {
                    entity_id: base_eid.raw(),
                    position: [5.0, 1.1, -12.0],
                    rotation_deg: None,
                    scale: None,
                }],
                ..CommandBatch::default()
            })
            .unwrap_err();
        assert_eq!(lock_err[0].code, "SAG_E014_LOCKED_ENTITY");

        // 2. Bulk 50,000-instance SpawnBulkSoA via memmap2 SHM arena!
        let count = 50_000u32;
        let instances: Vec<BulkInstanceTransform> = (0..count)
            .map(|i| {
                BulkInstanceTransform::from_world_pos(
                    [(i % 250) as f32 * 2.0, 0.0, (i / 250) as f32 * 2.0],
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                )
            })
            .collect();
        let raw_pod = encode_bulk_transforms(&instances);
        let shm_ref = rt.shm.write_payload(&raw_pod).expect("write 50k to SHM");
        assert!(matches!(shm_ref, BulkPayloadRef::SharedMem { .. }));

        let bulk_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("scatter-gen".into()),
                reason: "Scatter 50k instances via SHM".into(),
                ops: vec![BusOp::SpawnBulkSoA {
                    archetype_id: "turret_barrel".into(),
                    count,
                    payload: shm_ref,
                }],
                ..CommandBatch::default()
            })
            .expect("SpawnBulkSoA 50k");
        assert_eq!(bulk_rep.spawned_entities.len(), 50_000);
        assert_eq!(rt.world.entity_count(), 50_002);

        // 3. Headless pie_verify_json runs cleanly without mutating EditorAuthored state_hash!
        let hash_before_pie = rt.world.state_hash();
        let pie_rep = rt.pie_verify_json(sag_world::PieLaunchConfig::default(), 10);
        assert_eq!(pie_rep["passed"], true);
        assert_eq!(pie_rep["editor_untouched"], true);
        assert_eq!(rt.world.state_hash(), hash_before_pie);
    }

    #[test]
    fn multi_instance_router_queries_pie_worlds_and_forbids_pie_mutation() {
        let tmp = TempDir::new("instance_router");
        let rt = make_runtime_with_movement_config(&tmp);
        let shared = Arc::new(RwLock::new(rt));
        let mut daemon = BusDaemon::start(Arc::clone(&shared)).expect("start daemon");

        // Publish a secondary PIE client world with 3 entities while editor has 0 entities.
        let editor_view = daemon.router().load(Some("editor")).unwrap();
        let mut pie_world = sag_world::World::new();
        for i in 0..3 {
            let e = pie_world.spawn();
            let _ = pie_world
                .set_local_transform(e, LocalTransform::from_position(Vec3::new(i as f32, 0.0, 0.0)));
        }
        let pie_phys = sag_world::PhysicsWorld::new();
        let pie_view = PublishedWorldView::from_world_instance(
            "pie-client-0",
            &pie_world,
            &pie_phys,
            &editor_view,
        );
        daemon.router().publish_instance("pie-client-0", pie_view);

        let mut client = BusClient::connect_from_project(&tmp.path).expect("connect");
        let ed_status = client.call("status", serde_json::json!({})).unwrap();
        assert_eq!(ed_status["entity_count"], 0);

        client.set_default_instance(Some("pie-client-0".into()));
        let pie_status = client.call("status", serde_json::json!({})).unwrap();
        assert_eq!(pie_status["entity_count"], 3);

        // Attempting world.tx against pie-client-0 MUST fail with SAG_E029_PIE_MUTATION_FORBIDDEN!
        let err = client
            .call(
                "world.tx",
                serde_json::to_value(CommandBatch::default()).unwrap(),
            )
            .expect_err("PIE mutation must be forbidden");
        assert!(err.to_string().contains("SAG_E029_PIE_MUTATION_FORBIDDEN"));

        daemon.stop();
    }

    /// Phase 2C Quantitative Exit Gate (`sagittarius_master_plan.md` §4 & `TDD-002` §5):
    /// At `1,000,000` (`1M`) entities, concurrent CLI query floods add **`< 0.05 ms` (`50 us`)**
    /// to Stage-1 `BusIngest` and execute `--volume` spatial queries in `< 1.5 ms`.
    #[test]
    #[ignore = "1M-entity release benchmark (`cargo test -p sag-bus --release bench_1m_entities_cli_query_flood_bus_ingest -- --ignored --nocapture`)"]
    fn bench_1m_entities_cli_query_flood_bus_ingest() {
        let tmp = TempDir::new("bench_1m_bus");
        let mut rt = ProjectRuntime::new_empty(&tmp.path);

        let courtyard = InformativeVolume {
            id: "vol/courtyard".into(),
            name: "Courtyard".into(),
            shape: VolumeShape::OrientedBox {
                center: [0.0, 2.0, 0.0],
                half_extents: [12.0, 6.0, 12.0],
                yaw_deg: 0.0,
            },
            brief_path: "brief.md".into(),
            ref_images: vec![],
            constraints: VolumeConstraints::default(),
            locked: false,
        };
        rt.volumes.insert(courtyard.id.clone(), courtyard);

        // Spawn 1,000,000 entities: 64 inside vol/courtyard, 999,936 spread across distant cells!
        for i in 0..1_000_000u32 {
            let eid = rt.world.spawn();
            let pos = if i < 64 {
                Vec3::new((i % 8) as f32 * 1.5 - 5.0, 1.0, (i / 8) as f32 * 1.5 - 5.0)
            } else {
                let gx = ((i % 1000) as f32) * 20.0 + 200.0;
                let gz = ((i / 1000) as f32) * 20.0 + 200.0;
                Vec3::new(gx, 0.0, gz)
            };
            let _ = rt
                .world
                .set_local_transform(eid, LocalTransform::from_position(pos));
        }
        assert_eq!(rt.world.entity_count(), 1_000_000);

        let view = PublishedWorldView::from_runtime(&rt, "editor", None);
        // Warm spatial index once (as Stage 7 / background publisher does on world_rev bump).
        let _ = view.spatial_index();
        let router = InstanceRouter::new(view);
        let ingest = BusIngestQueue::new(64);

        // 1. Measure single volume query latency at 1M entities.
        let q_start = Instant::now();
        let q_res = router
            .load(Some("editor"))
            .unwrap()
            .query_world_ext(Some("vol/courtyard"), None, 1500, false, None);
        let single_query_ms = q_start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(q_res["total_matched"], 64);

        // 2. Measure baseline Stage-1 BusIngest drain latency (idle).
        let base_iters = 2_000u32;
        let base_start = Instant::now();
        for _ in 0..base_iters {
            std::hint::black_box(ingest.drain_stage1(
                &mut rt,
                Some(&router),
                Duration::from_micros(250),
            ));
        }
        let baseline_ingest_ms =
            (base_start.elapsed().as_secs_f64() * 1000.0) / f64::from(base_iters);

        // 3. Spawn 6 concurrent CLI query flood threads hammering InstanceRouter continuously!
        let stop_flood = Arc::new(AtomicBool::new(false));
        let total_queries = Arc::new(AtomicU64::new(0));
        let mut flood_threads = Vec::new();
        for _ in 0..6 {
            let r_clone = router.clone();
            let stop_clone = Arc::clone(&stop_flood);
            let cnt_clone = Arc::clone(&total_queries);
            flood_threads.push(std::thread::spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    let snap = r_clone.load(Some("editor")).unwrap();
                    let v = snap.query_world_ext(Some("vol/courtyard"), None, 1200, false, None);
                    std::hint::black_box(v);
                    std::hint::black_box(snap.discover_json());
                    cnt_clone.fetch_add(2, Ordering::Relaxed);
                }
            }));
        }

        // Wait until flood threads are actively executing queries.
        while total_queries.load(Ordering::Relaxed) < 64 {
            std::hint::spin_loop();
        }

        let flood_iters = 2_000u32;
        let flood_start = Instant::now();
        for _ in 0..flood_iters {
            std::hint::black_box(ingest.drain_stage1(
                &mut rt,
                Some(&router),
                Duration::from_micros(250),
            ));
        }
        let flooded_ingest_ms =
            (flood_start.elapsed().as_secs_f64() * 1000.0) / f64::from(flood_iters);

        stop_flood.store(true, Ordering::Relaxed);
        for th in flood_threads {
            let _ = th.join();
        }

        let added_overhead_ms = (flooded_ingest_ms - baseline_ingest_ms).max(0.0);
        println!(
            "[BENCH 1M BUS] entities=1,000,000 | vol_query={:.4} ms | baseline_ingest={:.5} ms | flooded_ingest={:.5} ms | added_overhead={:.5} ms (total_flood_rpcs={})",
            single_query_ms,
            baseline_ingest_ms,
            flooded_ingest_ms,
            added_overhead_ms,
            total_queries.load(Ordering::Relaxed)
        );

        assert!(
            single_query_ms < 1.50,
            "1M-entity volume query took {single_query_ms:.3} ms (target < 1.50 ms)"
        );
        assert!(
            added_overhead_ms < 0.05,
            "Concurrent CLI query flood added {added_overhead_ms:.5} ms to BusIngest (exit gate < 0.05 ms)"
        );
    }

    #[test]
    fn shm_sandbox_path_traversal_and_schema_ron_examples_parse() {
        let tmp = TempDir::new("shm_and_traversal_guard");
        let mut rt = make_runtime_with_movement_config(&tmp);

        // 1. Verify schema RON examples actually parse into real engine structs!
        let arch_schema = rt.schema_json("archetype", "all").expect("archetype schema");
        let arch_ex = arch_schema["example"].as_str().unwrap();
        sag_assets::ObjectBundleManifest::from_ron_str(arch_ex)
            .expect("archetype schema example must parse cleanly");

        let gm_schema = rt.schema_json("gamemode", "all").expect("gamemode schema");
        let gm_ex = gm_schema["example"].as_str().unwrap();
        ron::de::from_str::<sag_world::GameModeRules>(gm_ex)
            .expect("gamemode schema example must parse cleanly");

        for op_name in ["UpsertArchetype", "SetGameMode", "UpsertBlueprint"] {
            let op_schema = bus_op_schema_json(op_name).expect("op schema");
            let op_ex = op_schema["example"].as_str().unwrap();
            let ron_opts = ron::Options::default()
                .with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME);
            ron_opts
                .from_str::<BusOp>(op_ex)
                .unwrap_or_else(|e| panic!("{op_name} example failed to parse as BusOp: {e}"));
        }

        // 2. Verify SHM sandbox rejects outside files even if BLAKE3 hash matches!
        let mut arena = ShmBulkArena::new(&tmp.path, 4096);
        let valid_ref = arena.write_payload(b"valid-shm-bytes").unwrap();
        assert_eq!(
            resolve_bulk_payload(&tmp.path, &valid_ref).unwrap(),
            b"valid-shm-bytes"
        );
        let secret_path = tmp.path.join("secret.txt");
        let secret_bytes = b"do-not-read-outside-shm";
        std::fs::write(&secret_path, secret_bytes).unwrap();
        let digest = *blake3::hash(secret_bytes).as_bytes();

        for bad_name in [
            "secret.txt".to_string(),
            "../secret.txt".to_string(),
            secret_path.display().to_string(),
        ] {
            let escape_ref = BulkPayloadRef::SharedMem {
                shm_name: bad_name.clone(),
                offset: 0,
                byte_len: secret_bytes.len() as u64,
                blake3: digest,
            };
            assert!(
                resolve_bulk_payload(&tmp.path, &escape_ref).is_err(),
                "SHM sandbox must reject '{bad_name}'"
            );
        }

        // 3. Verify DeleteArchetype / UpsertArchetype / DeleteBlueprint reject traversal & respect locks!
        let bad_del = CommandBatch {
            actor: ActorKind::ExternalAgent("cli".into()),
            ops: vec![BusOp::DeleteArchetype {
                archetype_id: "../configs".into(),
                cascade_instances: false,
            }],
            ..CommandBatch::default()
        };
        let errs = rt.execute_batch(bad_del).unwrap_err();
        assert_eq!(errs[0].code, "SAG_E004_INVALID_ARCHETYPE_ID");

        let bad_bp = CommandBatch {
            actor: ActorKind::ExternalAgent("cli".into()),
            ops: vec![BusOp::DeleteBlueprint {
                path: "../project.sag.ron".into(),
            }],
            ..CommandBatch::default()
        };
        let bp_errs = rt.execute_batch(bad_bp).unwrap_err();
        assert_eq!(bp_errs[0].code, "SAG_E008_INVALID_BLUEPRINT_PATH");
    }

    #[test]
    fn upsert_archetype_preserves_components_collider_config_refs_and_reconciles_missing_reviser_ledger() {
        let tmp = TempDir::new("bundle_props_and_reviser_ledger");
        let mut rt = ProjectRuntime::load_project(&tmp.path).expect("load empty project");

        let pillar_ron = r#"
ObjectArchetypeManifest(
    schema_version: 2,
    archetype_id: "stone_obelisk",
    display_name: "Stone Obelisk",
    semantic_role: Cover,
    config_refs: ["destructible_stone", "arena_cover"],
    bounds_local: Aabb(min: (-0.8, 0.0, -0.8), max: (0.8, 3.0, 0.8)),
    pivot: BottomCenter,
    collider: Box(half_extents: (0.8, 1.5, 0.8)),
    components: { "Health": (max: 500.0, current: 350.0) },
    assets: OwnedAssetSlots(
        mesh: MeshSlot(
            proxy_recipe: ChamferedBox(bevel: 0.06, grid_scale_m: 1.0),
        ),
    ),
)
"#;
        let bundle = sag_assets::ObjectBundleManifest::from_ron_str(pillar_ron)
            .expect("parse stone_obelisk RON");

        let report = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("cli".into()),
                reason: "Create stone_obelisk archetype and spawn instance".into(),
                ops: vec![
                    BusOp::UpsertArchetype {
                        manifest: Box::new(bundle),
                    },
                    BusOp::SpawnInstance {
                        local_ref: None,
                        name: "Obelisk_A".into(),
                        archetype_id: "stone_obelisk".into(),
                        pos: WorldPosSpec::CellRelative {
                            cell: [0, 0, 0],
                            local: [4.0, 0.0, -6.0],
                        },
                        rotation_ypr_deg: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                        parent: None,
                        volume_id: None,
                        overrides: std::collections::BTreeMap::new(),
                        tags: Vec::new(),
                        persistent: true,
                    },
                ],
                ..CommandBatch::default()
            })
            .expect("execute UpsertArchetype + SpawnInstance");

        let eid = EntityId(report.spawned_entities[0]);
        let hp = rt.world.get_health(eid).expect("Health attached from bundle");
        assert!((hp.max - 500.0).abs() < 1e-4 && (hp.current - 350.0).abs() < 1e-4);
        let pb = rt
            .world
            .get_physics_body(eid)
            .expect("PhysicsBody attached from bundle.collider");
        assert_eq!(
            pb.collider,
            sag_world::ColliderSpec::Box {
                half_extents: glam::Vec3::new(0.8, 1.5, 0.8)
            }
        );
        let meta = rt.world.get_semantic_meta(eid).expect("SemanticMeta");
        assert_eq!(
            meta.config_refs,
            vec!["destructible_stone".to_string(), "arena_cover".to_string()]
        );

        // Manual human move stamps TransformLocked (and HumanLocked) without InstanceLocked,
        // so subsequent archetype Health updates propagate while keeping the human transform intact!
        rt.set_entity_transform_human(
            eid,
            glam::Vec3::new(10.0, 0.0, -2.0),
            [45.0, 0.0, 0.0],
            glam::Vec3::ONE,
            true,
        )
        .expect("human transform edit");
        assert_ne!(rt.world.flags_u16(eid) & sag_world::FLAG16_TRANSFORM_LOCKED, 0);
        assert_eq!(rt.world.flags_u16(eid) & sag_world::FLAG16_INSTANCE_LOCKED, 0);

        let mut updated_bundle =
            sag_assets::ObjectBundleManifest::from_ron_str(pillar_ron).unwrap();
        updated_bundle.components.insert(
            "Health".to_string(),
            serde_json::json!({ "max": 800.0, "current": 800.0 }),
        );
        rt.execute_batch(CommandBatch {
            actor: ActorKind::ExternalAgent("cli".into()),
            reason: "Buff stone_obelisk Health".into(),
            ops: vec![BusOp::UpsertArchetype {
                manifest: Box::new(updated_bundle),
            }],
            ..CommandBatch::default()
        })
        .expect("propagate updated archetype onto TransformLocked instance");

        assert!((rt.world.get_health(eid).unwrap().max - 800.0).abs() < 1e-4);
        assert!(
            (rt.world.get_local_transform(eid).unwrap().position.x - 10.0).abs() < 1e-4,
            "human-locked position must remain untouched during archetype Health propagation"
        );

        // Save manifest + write a tracked Reviser linked to batch 77, delete `.sag_cache`, and reload:
        // `reconcile_missing_reviser_ledger_entries` must reconstruct batch 77!
        rt.save_world_manifest().expect("save manifest");
        let rev_dir = tmp.path.join("world").join("revisers");
        std::fs::create_dir_all(&rev_dir).unwrap();
        let rev = ReviserTicket {
            id: "rev_0077".to_string(),
            status: ReviserStatus::ReadyForReview,
            target: ReviserTarget::Entity(eid.raw()),
            camera_pose: CameraPose::default(),
            context_hash: String::new(),
            thread: Vec::new(),
            linked_batches: vec![77],
            allow_lock_override: false,
            volume_id: None,
            target_deleted: false,
        };
        save_reviser_to_project(&tmp.path, &rev).expect("save rev_0077");
        let _ = std::fs::remove_dir_all(tmp.path.join(".sag_cache"));

        let reloaded = ProjectRuntime::load_project(&tmp.path).expect("reload without .sag_cache");
        assert!(
            reloaded.ledger.iter().any(|e| e.batch_id == 77),
            "reconcile_missing_reviser_ledger_entries must reconstruct missing batch 77 on clean git checkout"
        );
    }
}
