//! `sag` — Consolidated 16-Verb-Family CLI for Sagittarius Engine v2.0 (`TDD-002` §2).
//!
//! - Authenticates automatically against `.sag_cache/daemon.json` (`session_token` + `90s` renewable lease).
//! - Enforces `.sag_cache/editor.lock` split-brain protection (`SAG_E001_CONNECT_CLOSED` unless `--force-offline`).
//! - Supports `--instance <editor | pie-standalone | pie-server | pie-client-0..3 | mesh-node-0..N>` multi-world routing.

use clap::{Parser, Subcommand};
use sag_assets::AssetRegistry;
use sag_blueprints::{validate_blueprint_ron, CompiledBlueprint};
use sag_bus::{
    check_offline_split_brain, dispatch_rpc, BusClient, BusOp, CommandBatch, ProjectRuntime,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use thiserror::Error;

#[derive(Debug, Error)]
enum CliError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("bus error: {0}")]
    Bus(#[from] sag_bus::BusError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    Message(String),
}

/// Sagittarius Engine v2.0 Control & Build CLI (`sag.exe`).
#[derive(Debug, Parser)]
#[command(name = "sag", version = "2.0.0", about = "Lock-free control, perception, verification & build CLI for Sagittarius Engine")]
struct Cli {
    /// Path to the Sagittarius project root (defaults to current directory).
    #[arg(long, global = true, default_value = ".")]
    project: PathBuf,

    /// Target runtime world instance (`editor`, `pie-standalone`, `pie-server`, `pie-client-0..3`, `mesh-node-0..N`).
    #[arg(long, global = true)]
    instance: Option<String>,

    /// Optional CLI coding agent identifier (e.g. `antigravity`, `claude-code`, `codex`) for 90s lease renewal.
    #[arg(long, global = true)]
    agent: Option<String>,

    /// Optional explicit Open-for-Connect `session_token` override (otherwise read automatically from `.sag_cache/daemon.json`).
    #[arg(long, global = true)]
    token: Option<String>,

    /// Force offline disk execution even when `.sag_cache/editor.lock` shows a live Studio window with Connect Closed.
    #[arg(long, global = true)]
    force_offline: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// [1] Validate `daemon.json` token, open a 90s renewable session lease, and return `world_rev` & unread board count.
    Connect {
        /// Agent identifier override (`--agent` is also accepted globally).
        #[arg(long)]
        agent_id: Option<String>,
    },

    /// [2] Connection lease health, active PIE / Mesh worlds, `world_rev`, and `board_head_seq`.
    Status,

    /// [3] Stream, query, post to, or acknowledge the immutable `.sag/board.jsonl` Engine Message Board.
    Board {
        #[command(subcommand)]
        sub: BoardCommands,
    },

    /// [4] Compact (`< 1 KB`) root capability index: active `GameMode`, archetypes, volumes, configs, open revisers.
    Discover,

    /// [5] Progressive on-demand schema lookup (`component`, `archetype`, `blueprint`, `config`, `gamemode`, `ui`, `volume`, `op`, `slot`).
    Schema {
        kind: String,
        #[arg(default_value = "all")]
        name: String,
    },

    /// [6] Inspect, upsert, or delete Object-Owned `objects/<id>/archetype.ron` bundles.
    Archetype {
        #[command(subcommand)]
        sub: ArchetypeCommands,
    },

    /// [7] Spatial loose-octree world queries (`--volume`, `--cell`, `--cursor`) and speculative CoW atomic transactions.
    World {
        #[command(subcommand)]
        sub: WorldCommands,
    },

    /// [8] Deterministic symbolic spatial probes (`reachability`, `sightline`, `clearance`, `clipping`, `slice`).
    Probe {
        #[command(subcommand)]
        sub: ProbeCommands,
    },

    /// [9] Manage 3D/archetype-slot Reviser tickets (`world/revisers/<id>.ron`).
    Reviser {
        #[command(subcommand)]
        sub: ReviserCommands,
    },

    /// [10] Query, acknowledge (auto-resolving linked Revisers), or revert `CommandBatch` history.
    Ledger {
        #[command(subcommand)]
        sub: LedgerCommands,
    },

    /// [11] Validate (`schema_version: 2`) or compile Tier-1 RON blueprints (`*.bp.ron`) into flat bytecode.
    Blueprint {
        #[command(subcommand)]
        sub: BlueprintCommands,
    },

    /// [12] Scaffold, check (JSON compiler diagnostic translator), or build Tier-2 stateless Rust plugins.
    Plugin {
        #[command(subcommand)]
        sub: PluginCommands,
    },

    /// [13] Run headless CoW PIE invariant verification or launch/stop live Multi-Window PIE.
    Pie {
        #[command(subcommand)]
        sub: PieCommands,
    },

    /// [14] Run deterministic multi-peer `SimNetBus` replication / lockstep verification and post `VerificationReport`.
    Net {
        #[command(subcommand)]
        sub: NetCommands,
    },

    /// [15] Offscreen multi-pass vision capture (`rgb`, `depth`, `semantic_id` / `seg`, `navmesh`) + semantic legend.
    Capture {
        /// Camera pose spec (`x,y,z->tx,ty,tz` or preset name).
        #[arg(long, allow_hyphen_values = true)]
        camera: Option<String>,
        /// Optional volume ID to frame automatically.
        #[arg(long)]
        volume: Option<String>,
        /// Comma-separated passes (`rgb,depth,semantic_id,navmesh`; `seg` is accepted as an alias for `semantic_id`).
        #[arg(long, default_value = "rgb,semantic_id")]
        passes: String,
        /// Write raw framebuffers into `.sag_cache/shm/` and return zero-copy `SharedMem` descriptors.
        #[arg(long)]
        shm: bool,
        /// Optional output directory for PNG files.
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },

    /// [16a] Cook CAS assets into `.sagpak`, bake `BakedConfigTable` `.rodata`, and package standalone project build.
    Build {
        #[arg(long)]
        release: bool,
        #[arg(long)]
        target: Option<String>,
        #[arg(long)]
        strict_no_proxies: bool,
        /// Also stage stripped headless `sag-server` dedicated server alongside game executable
        #[arg(long)]
        server: bool,
    },

    /// [16b] Run project in standalone or development runner mode.
    Run {
        #[arg(long)]
        dev: bool,
        #[arg(long, default_value_t = 60)]
        ticks: u32,
    },

    /// [16c] Static determinism & schema linter (`sag check --determinism`).
    Check {
        #[arg(long)]
        determinism: bool,
    },
}

#[derive(Debug, Subcommand)]
enum BoardCommands {
    /// Stream live NDJSON `board.event` notifications (`5s` keepalive heartbeats).
    Watch {
        /// Comma-separated topic filter (`prompt,reviser,component,volume,status,batch,ack,verify`).
        #[arg(long)]
        topics: Option<String>,
        /// Optional volume filter (`vol/...`).
        #[arg(long)]
        volume: Option<String>,
        /// Optional maximum event count before exiting cleanly.
        #[arg(long)]
        max_events: Option<u64>,
    },
    /// List folded `.sag/board.jsonl` messages.
    #[command(visible_alias = "read")]
    List {
        #[arg(long)]
        since: Option<u64>,
        #[arg(long)]
        unacked: bool,
        #[arg(long, default_value_t = 100)]
        limit: u64,
    },
    /// Append a new message (`AgentStatus`, `LevelBlockoutPrompt`, `ObjectComponentRequest`) to `.sag/board.jsonl`.
    Post {
        #[arg(long, name = "type", default_value = "AgentStatus")]
        msg_type: String,
        #[arg(long, default_value = "Thinking")]
        state: String,
        #[arg(long)]
        message: String,
        #[arg(long)]
        active_seq: Option<u64>,
        #[arg(long)]
        archetype_id: Option<String>,
    },
    /// Append an immutable `BoardAck` line acknowledging one or more sequence numbers.
    Ack {
        /// Comma-separated or space-separated sequence numbers (e.g. `1,2` or `1`).
        #[arg(value_delimiter = ',')]
        seqs: Vec<u64>,
        /// Optional `--seq` flag alias for acknowledging sequence number(s).
        #[arg(long = "seq", value_delimiter = ',')]
        seq_flag: Vec<u64>,
        #[arg(long)]
        note: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ArchetypeCommands {
    /// List all `ObjectArchetype`s (`objects/*/archetype.ron`) and their live instance counts.
    List,
    /// Inspect an `ObjectArchetype` (`objects/<id>/archetype.ron`) and its live instance count.
    Inspect {
        id: String,
    },
    /// Upsert an `ObjectArchetypeManifest` from a `.ron` or `.json` file and propagate non-overridden defaults.
    Upsert {
        #[arg(long)]
        file: PathBuf,
    },
    /// Delete an `ObjectArchetype` and optionally cascade-despawn its instances.
    Delete {
        id: String,
        #[arg(long)]
        cascade: bool,
    },
}

#[derive(Debug, Subcommand)]
enum WorldCommands {
    /// Spatial world query (`O(log N + K)`) with token budget and keyset `--cursor` pagination.
    Query {
        #[arg(long)]
        volume: Option<String>,
        /// Optional `256m` `WorldCell` filter `cx,cy,cz` (e.g. `0,0,0`).
        #[arg(long)]
        cell: Option<String>,
        #[arg(long, default_value = "1500", value_parser = parse_token_budget)]
        budget: usize,
        #[arg(long)]
        cursor: Option<String>,
        #[arg(long)]
        components: bool,
    },
    /// Execute an atomic `CommandBatch` from a RON or JSON file with speculative CoW verification.
    Tx {
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        verify: Option<u32>,
        #[arg(long)]
        check_clipping: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ProbeCommands {
    Reachability {
        #[arg(long)]
        from: String,
        #[arg(long)]
        to: String,
        #[arg(long, default_value_t = 0.4)]
        radius: f32,
    },
    Sightline {
        #[arg(long)]
        from: String,
        #[arg(long)]
        to: String,
    },
    Clearance {
        #[arg(long)]
        point: String,
        #[arg(long, default_value_t = 0.4)]
        radius: f32,
        #[arg(long, default_value_t = 1.8)]
        height: f32,
    },
    Clipping,
    Slice {
        #[arg(long)]
        min_xz: Option<String>,
        #[arg(long)]
        max_xz: Option<String>,
        #[arg(long, default_value_t = 24)]
        res: usize,
        #[arg(long)]
        volume: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ReviserCommands {
    List {
        #[arg(long)]
        open: bool,
    },
    Add {
        #[arg(long)]
        target: String,
        #[arg(long)]
        message: String,
        #[arg(long)]
        allow_lock_override: bool,
    },
    Resolve {
        id: String,
        #[arg(long)]
        reply: Option<String>,
    },
    Delete {
        id: String,
    },
}

#[derive(Debug, Subcommand)]
enum LedgerCommands {
    List,
    Ack {
        batch_id: u64,
    },
    Revert {
        batch_id: u64,
    },
}

#[derive(Debug, Subcommand)]
enum BlueprintCommands {
    Check {
        path: PathBuf,
    },
    Compile {
        path: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
enum PluginCommands {
    Scaffold {
        name: String,
        #[arg(long, default_value = "action")]
        genre: String,
    },
    Check {
        name: String,
    },
    Build {
        name: String,
        #[arg(long)]
        hot: bool,
    },
}

#[derive(Debug, Subcommand)]
enum PieCommands {
    Verify {
        #[arg(long)]
        from_start: bool,
        #[arg(long)]
        from_here: bool,
        #[arg(long, default_value_t = 300)]
        ticks: u32,
        #[arg(long, default_value_t = 1)]
        players: u8,
    },
    Launch {
        #[arg(long, default_value_t = 1)]
        players: u8,
        #[arg(long, default_value = "standalone")]
        net: String,
        #[arg(long)]
        from_here: bool,
    },
    Stop,
    Status,
}

#[derive(Debug, Subcommand)]
enum NetCommands {
    Verify {
        #[arg(long, default_value_t = 4)]
        clients: u16,
        #[arg(long, default_value = "standard")]
        topology: String,
        #[arg(long, default_value_t = 1)]
        nodes: u16,
        #[arg(long, default_value_t = 120)]
        ticks: u32,
        /// Optional wall/sim duration string (e.g. `30s`, `500ms`, `2m`) converted to `60 Hz` ticks
        #[arg(long)]
        duration: Option<String>,
        #[arg(long, default_value_t = 40)]
        rtt_ms: u32,
        #[arg(long, default_value_t = 0)]
        jitter_ms: u32,
        #[arg(long, default_value_t = 0.0)]
        loss: f32,
        #[arg(long, default_value_t = 0.0)]
        reorder: f32,
        #[arg(long)]
        verify_possession_handoffs: bool,
        #[arg(long)]
        verify_cell_handoffs: bool,
        #[arg(long)]
        verify_hot_split: bool,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
    },
}

fn parse_duration_to_ticks_60hz(raw: &str) -> Result<u32, String> {
    let s = raw.trim().to_ascii_lowercase();
    let secs: f64 = if let Some(ms_str) = s.strip_suffix("ms") {
        let ms: f64 = ms_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid --duration '{raw}'"))?;
        ms / 1000.0
    } else if let Some(m_str) = s.strip_suffix('m') {
        let mins: f64 = m_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid --duration '{raw}'"))?;
        mins * 60.0
    } else {
        let sec_str = s.strip_suffix('s').unwrap_or(&s).trim();
        sec_str
            .parse()
            .map_err(|_| format!("invalid --duration '{raw}' (expected e.g. 30s or 500ms)"))?
    };
    if !secs.is_finite() || secs <= 0.0 {
        return Err(format!("--duration '{raw}' must be > 0"));
    }
    Ok(((secs * 60.0).round() as u32).max(1))
}

fn parse_token_budget(s: &str) -> Result<usize, String> {
    let trimmed = s.trim();
    let numeric = trimmed
        .strip_suffix("tok")
        .or_else(|| trimmed.strip_suffix("TOK"))
        .unwrap_or(trimmed);
    numeric
        .parse::<usize>()
        .map_err(|_| format!("invalid token budget '{s}'; expected e.g. 1500 or 1500tok"))
}

/// Normalizes capture pass names (`seg` -> `semantic_id` per `OQ-BUS-02` / `TDD-002` §2).
fn normalize_capture_passes(csv: &str) -> Vec<String> {
    csv.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|p| match p.to_ascii_lowercase().as_str() {
            "seg" | "segmentation" | "semantic" | "semantic_id" => "semantic_id".to_string(),
            "nav" | "navmesh" | "navmesh_wireframe" => "navmesh".to_string(),
            "depth" => "depth".to_string(),
            _ => "rgb".to_string(),
        })
        .collect()
}

fn parse_command_batch_file(path: &Path) -> Result<CommandBatch, CliError> {
    let raw = std::fs::read_to_string(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "json" {
        if let Ok(batch) = serde_json::from_str::<CommandBatch>(&raw) {
            return Ok(batch);
        }
        if let Ok(ops) = serde_json::from_str::<Vec<BusOp>>(&raw) {
            return Ok(CommandBatch {
                reason: format!("CLI patch from {}", path.display()),
                ops,
                ..CommandBatch::default()
            });
        }
        return Err(CliError::Message(format!(
            "failed to parse {} as JSON CommandBatch or Vec<BusOp>",
            path.display()
        )));
    }

    match ron::de::from_str::<CommandBatch>(&raw) {
        Ok(batch) => Ok(batch),
        Err(ron_err) => {
            if let Ok(ops) = ron::de::from_str::<Vec<BusOp>>(&raw) {
                return Ok(CommandBatch {
                    reason: format!("CLI patch from {}", path.display()),
                    ops,
                    ..CommandBatch::default()
                });
            }
            if let Ok(batch) = serde_json::from_str::<CommandBatch>(&raw) {
                return Ok(batch);
            }
            Err(CliError::Message(format!(
                "failed to parse {}: {ron_err}",
                path.display()
            )))
        }
    }
}

fn resolve_project_file(project: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() || path.exists() {
        path.to_path_buf()
    } else {
        project.join(path)
    }
}

fn build_rpc_call(
    cli: &Cli,
) -> Result<Option<(String, serde_json::Value, bool)>, CliError> {
    let project = &cli.project;
    let call = match &cli.command {
        Commands::Connect { agent_id } => {
            let aid = agent_id
                .as_deref()
                .or(cli.agent.as_deref())
                .unwrap_or("cli-agent");
            (
                "connect".to_string(),
                serde_json::json!({ "agent_id": aid }),
                false,
            )
        }
        Commands::Status => ("status".to_string(), serde_json::json!({}), false),

        Commands::Board { sub } => match sub {
            BoardCommands::Watch { .. } => return Ok(None),
            BoardCommands::List {
                since,
                unacked,
                limit,
            } => (
                "board.list".to_string(),
                serde_json::json!({
                    "since": since,
                    "unacked": unacked,
                    "limit": limit,
                }),
                false,
            ),
            BoardCommands::Post {
                msg_type,
                state,
                message,
                active_seq,
                archetype_id,
            } => (
                "board.post".to_string(),
                serde_json::json!({
                    "type": msg_type,
                    "state": state,
                    "message": message,
                    "active_seq": active_seq,
                    "archetype_id": archetype_id,
                    "agent_id": cli.agent.as_deref().unwrap_or("cli"),
                }),
                false,
            ),
            BoardCommands::Ack {
                seqs,
                seq_flag,
                note,
            } => {
                let mut combined = seqs.clone();
                combined.extend_from_slice(seq_flag);
                if combined.is_empty() {
                    return Err(CliError::Message(
                        "sag board ack requires at least one sequence number (e.g. `sag board ack 1` or `--seq 1`)"
                            .to_string(),
                    ));
                }
                (
                    "board.ack".to_string(),
                    serde_json::json!({
                        "target_seqs": combined,
                        "note": note,
                        "agent_id": cli.agent,
                    }),
                    false,
                )
            }
        },

        Commands::Discover => ("discover".to_string(), serde_json::json!({}), false),

        Commands::Schema { kind, name } => (
            "schema".to_string(),
            serde_json::json!({ "kind": kind, "name": name }),
            false,
        ),

        Commands::Archetype { sub } => match sub {
            ArchetypeCommands::List => ("archetype.list".to_string(), serde_json::json!({}), false),
            ArchetypeCommands::Inspect { id } => (
                "archetype.inspect".to_string(),
                serde_json::json!({ "id": id }),
                false,
            ),
            ArchetypeCommands::Upsert { file } => {
                let resolved = resolve_project_file(project, file);
                let raw = std::fs::read_to_string(&resolved)?;
                let params = if resolved
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("json"))
                {
                    let v: serde_json::Value = serde_json::from_str(&raw)?;
                    serde_json::json!({ "manifest": v })
                } else {
                    serde_json::json!({ "ron_source": raw })
                };
                ("archetype.upsert".to_string(), params, true)
            }
            ArchetypeCommands::Delete { id, cascade } => (
                "archetype.delete".to_string(),
                serde_json::json!({ "id": id, "cascade_instances": cascade }),
                true,
            ),
        },

        Commands::World { sub } => match sub {
            WorldCommands::Query {
                volume,
                cell,
                budget,
                cursor,
                components,
            } => (
                "world.query".to_string(),
                serde_json::json!({
                    "volume": volume,
                    "cell": cell,
                    "budget_tokens": budget,
                    "cursor": cursor,
                    "include_components": components,
                }),
                false,
            ),
            WorldCommands::Tx {
                file,
                verify,
                check_clipping,
            } => {
                let resolved = resolve_project_file(project, file);
                let mut batch = parse_command_batch_file(&resolved)?;
                if let Some(ref aid) = cli.agent {
                    batch.actor = sag_bus::ActorKind::ExternalAgent(aid.clone());
                }
                if let Some(ticks) = verify {
                    batch.verify.ticks = *ticks;
                }
                if *check_clipping {
                    batch.verify.check_clipping = true;
                }
                ("world.tx".to_string(), serde_json::to_value(batch)?, true)
            }
        },

        Commands::Probe { sub } => {
            let params = match sub {
                ProbeCommands::Reachability { from, to, radius } => serde_json::json!({
                    "kind": "reachability",
                    "from": from,
                    "to": to,
                    "radius": radius,
                }),
                ProbeCommands::Sightline { from, to } => serde_json::json!({
                    "kind": "sightline",
                    "from": from,
                    "to": to,
                }),
                ProbeCommands::Clearance {
                    point,
                    radius,
                    height,
                } => serde_json::json!({
                    "kind": "clearance",
                    "point": point,
                    "radius": radius,
                    "height": height,
                }),
                ProbeCommands::Clipping => serde_json::json!({ "kind": "clipping" }),
                ProbeCommands::Slice {
                    min_xz,
                    max_xz,
                    res,
                    volume,
                } => serde_json::json!({
                    "kind": "slice",
                    "min_xz": min_xz,
                    "max_xz": max_xz,
                    "grid_res": res,
                    "volume": volume,
                }),
            };
            ("probe".to_string(), params, false)
        }

        Commands::Reviser { sub } => match sub {
            ReviserCommands::List { open } => (
                "reviser.list".to_string(),
                serde_json::json!({ "open_only": open }),
                false,
            ),
            ReviserCommands::Add {
                target,
                message,
                allow_lock_override,
            } => (
                "reviser.add".to_string(),
                serde_json::json!({
                    "target": target,
                    "message": message,
                    "allow_lock_override": allow_lock_override,
                }),
                true,
            ),
            ReviserCommands::Resolve { id, reply } => (
                "reviser.resolve".to_string(),
                serde_json::json!({ "id": id, "reply": reply }),
                true,
            ),
            ReviserCommands::Delete { id } => (
                "reviser.delete".to_string(),
                serde_json::json!({ "id": id }),
                true,
            ),
        },

        Commands::Ledger { sub } => match sub {
            LedgerCommands::List => ("ledger.list".to_string(), serde_json::json!({}), false),
            LedgerCommands::Ack { batch_id } => (
                "ledger.acknowledge".to_string(),
                serde_json::json!({ "batch_id": batch_id }),
                true,
            ),
            LedgerCommands::Revert { batch_id } => (
                "ledger.revert".to_string(),
                serde_json::json!({ "batch_id": batch_id }),
                true,
            ),
        },

        Commands::Blueprint { sub } => match sub {
            BlueprintCommands::Check { path } => {
                let resolved = resolve_project_file(project, path);
                let source = std::fs::read_to_string(&resolved)?;
                (
                    "blueprint.check".to_string(),
                    serde_json::json!({ "source": source, "path": resolved.display().to_string() }),
                    false,
                )
            }
            BlueprintCommands::Compile { path } => {
                let resolved = resolve_project_file(project, path);
                let source = std::fs::read_to_string(&resolved)?;
                (
                    "blueprint.compile".to_string(),
                    serde_json::json!({ "source": source, "path": resolved.display().to_string() }),
                    false,
                )
            }
        },

        Commands::Plugin { sub } => match sub {
            PluginCommands::Build { name, hot } => (
                "plugin.build".to_string(),
                serde_json::json!({ "name": name, "hot": hot }),
                false,
            ),
            PluginCommands::Scaffold { .. } | PluginCommands::Check { .. } => return Ok(None),
        },

        Commands::Pie { sub } => match sub {
            PieCommands::Verify {
                from_start: _,
                from_here,
                ticks,
                players,
            } => (
                "pie.verify".to_string(),
                serde_json::json!({
                    "from_here": from_here,
                    "ticks": ticks,
                    "players": players,
                }),
                false,
            ),
            PieCommands::Launch {
                players,
                net,
                from_here,
            } => (
                "pie.launch".to_string(),
                serde_json::json!({
                    "players": players,
                    "net": net,
                    "from_here": from_here,
                }),
                false,
            ),
            PieCommands::Stop => ("pie.stop".to_string(), serde_json::json!({}), false),
            PieCommands::Status => ("pie.status".to_string(), serde_json::json!({}), false),
        },

        Commands::Net {
            sub:
                NetCommands::Verify {
                    clients,
                    topology,
                    nodes,
                    ticks,
                    duration,
                    rtt_ms,
                    jitter_ms,
                    loss,
                    reorder,
                    verify_possession_handoffs,
                    verify_cell_handoffs,
                    verify_hot_split,
                    seed,
                },
        } => {
            let resolved_ticks = if let Some(ref dur) = duration {
                parse_duration_to_ticks_60hz(dur).map_err(CliError::Message)?
            } else {
                *ticks
            };
            (
                "net.verify".to_string(),
                serde_json::json!({
                    "clients": clients,
                    "topology": topology,
                    "nodes": nodes,
                    "ticks": resolved_ticks,
                    "rtt_ms": rtt_ms,
                    "jitter_ms": jitter_ms,
                    "loss": loss,
                    "reorder": reorder,
                    "verify_possession_handoffs": verify_possession_handoffs,
                    "verify_cell_handoffs": verify_cell_handoffs,
                    "verify_hot_split": verify_hot_split,
                    "seed": seed,
                }),
                false,
            )
        }

        Commands::Capture {
            camera,
            volume,
            passes,
            shm,
            out_dir,
        } => (
            "capture".to_string(),
            serde_json::json!({
                "camera": camera,
                "volume": volume,
                "passes": normalize_capture_passes(passes),
                "shm": shm,
                "out_dir": out_dir.as_ref().map(|p| p.display().to_string()),
            }),
            false,
        ),

        Commands::Build { .. } | Commands::Run { .. } | Commands::Check { .. } => return Ok(None),
    };

    Ok(Some(call))
}

fn execute_local_toolchain_command(cli: &Cli) -> Result<serde_json::Value, CliError> {
    match &cli.command {
        Commands::Plugin {
            sub: PluginCommands::Scaffold { name, genre },
        } => scaffold_plugin(&cli.project, name, genre),

        Commands::Plugin {
            sub: PluginCommands::Check { name },
        } => check_plugin_diagnostics(&cli.project, name),

        Commands::Build {
            release,
            target,
            strict_no_proxies,
            server,
        } => cook_and_build_project(
            &cli.project,
            *release,
            target.as_deref(),
            *strict_no_proxies,
            *server,
        ),

        Commands::Run { dev, ticks } => {
            let rt = ProjectRuntime::load_project(&cli.project)?;
            let mut rep = rt.pie_verify_json(sag_world::PieLaunchConfig::default(), *ticks);
            rep["mode"] = serde_json::json!(if *dev { "dev" } else { "standalone" });
            Ok(rep)
        }

        Commands::Check { determinism } => run_determinism_check(&cli.project, *determinism),

        _ => Err(CliError::Message("unhandled local toolchain verb".to_string())),
    }
}

fn scaffold_plugin(project: &Path, name: &str, genre: &str) -> Result<serde_json::Value, CliError> {
    let safe_name: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    let plugin_dir = project.join("plugins").join(&safe_name);
    let src_dir = plugin_dir.join("src");
    std::fs::create_dir_all(&src_dir)?;

    let sdk_path_opt = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.join("sag-sdk"))
        .filter(|p| p.join("Cargo.toml").is_file());

    let (cargo_toml, lib_rs) = if let Some(sdk_path) = sdk_path_opt {
        let sdk_slash = sdk_path.to_string_lossy().replace('\\', "/");
        let toml = format!(
            "[package]\nname = \"{safe_name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\ncrate-type = [\"cdylib\", \"rlib\"]\n\n# Genre kit: {genre}\n[dependencies]\nsag-sdk = {{ path = \"{sdk_slash}\" }}\n"
        );
        let rs = format!(
            r#"//! Stateless v2.0 Tier-2 gameplay plugin `{safe_name}` (genre: `{genre}`, `TDD-004` §5).
//! Maintain 100% state inside `#[repr(C)] Pod` ECS components for CoW rollback & server meshing.

use sag_sdk::prelude::*;

#[sag_component(version = 1, replicate = "OwnerPredicted")]
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct PluginTimerState {{
    pub elapsed_sec: f32,
}}

#[sag_system(
    group = "FixedSimPlugins",
    reads = [PawnInputState],
    writes = [PluginTimerState]
)]
pub fn exec_{safe_name}_v2(
    ctx: &mut SagSystemCtx<'_>,
    _inputs: &[PawnInputState],
    timers: &mut [PluginTimerState],
) {{
    let dt = if ctx.fixed_dt().is_finite() && ctx.fixed_dt() > 0.0 {{
        ctx.fixed_dt()
    }} else {{
        0.0
    }};
    for timer in timers.iter_mut().take(ctx.len()) {{
        timer.elapsed_sec += dt;
    }}
}}

#[sag_plugin(name = "{safe_name}", version = "0.1.0")]
#[derive(Default)]
pub struct ScaffoldedPlugin;

impl SagPlugin for ScaffoldedPlugin {{
    fn manifest() -> PluginManifestDto {{
        PluginManifestDto {{
            abi_version: sag_sdk::SAG_ABI_VERSION,
            plugin_name: Self::PLUGIN_NAME.to_string(),
            plugin_version: Self::PLUGIN_VERSION.to_string(),
            components: vec![PluginComponentDecl::of::<PluginTimerState>()],
            configs: Vec::new(),
            systems: vec![PluginSystemDecl::from_dag(exec_{safe_name}_v2_dag_descriptor())],
        }}
    }}

    fn exec_system(system_idx: usize, ctx: &mut SagSystemCtx<'_>, cols: &mut [RawColBorrow]) {{
        if system_idx == 0 {{
            exec_{safe_name}_v2_exec_columns(ctx, cols);
        }}
    }}
}}

impl SagBatchPlugin for ScaffoldedPlugin {{
    fn name(&self) -> &'static str {{
        Self::PLUGIN_NAME
    }}

    fn tick_batch(&mut self, _rows: &mut [EntityBatchRow]) {{}}
}}

export_sag_plugin!(ScaffoldedPlugin);
export_wasm_plugin!(ScaffoldedPlugin);
"#
        );
        (toml, rs)
    } else {
        let toml = format!(
            "[package]\nname = \"{safe_name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\ncrate-type = [\"cdylib\", \"rlib\"]\n\n# Genre kit: {genre}\n[dependencies]\n"
        );
        let rs = format!(
            "//! Stateless v2.0 Tier-2 gameplay plugin `{safe_name}` (genre: `{genre}`).\n//! Maintain 100% state inside `#[repr(C)] Pod` ECS components for CoW rollback & server meshing.\n\n#[no_mangle]\npub extern \"C\" fn sag_plugin_abi_version() -> u32 {{\n    0x0002_0000\n}}\n"
        );
        (toml, rs)
    };
    std::fs::write(plugin_dir.join("Cargo.toml"), cargo_toml)?;
    std::fs::write(src_dir.join("lib.rs"), lib_rs)?;

    Ok(serde_json::json!({
        "scaffolded": true,
        "abi_version": "2.0",
        "plugin": safe_name,
        "genre": genre,
        "path": plugin_dir.display().to_string(),
    }))
}

fn check_plugin_diagnostics(project: &Path, name: &str) -> Result<serde_json::Value, CliError> {
    let plugin_dir = project.join("plugins").join(name);
    let manifest_path = plugin_dir.join("Cargo.toml");
    if !manifest_path.is_file() {
        return Err(CliError::Message(format!(
            "[SAG_E038_PLUGIN_NOT_FOUND] Plugin manifest not found at {}",
            manifest_path.display()
        )));
    }

    let check_cache = project.join(".sag_cache").join("plugin_check");
    std::fs::create_dir_all(&check_cache)?;
    let effective_manifest = sag_plugins::builder::ensure_standalone_plugin_manifest(
        &plugin_dir,
        &manifest_path,
        &check_cache,
    )?;

    let mut cmd = Command::new("cargo");
    cmd.args([
        "check",
        "--manifest-path",
        &effective_manifest.display().to_string(),
        "--message-format=json",
        "--offline",
    ]);
    #[cfg(target_os = "windows")]
    sag_plugins::builder::apply_windows_msvc_env(&mut cmd);
    let output = cmd.output()?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut diagnostics = Vec::new();
    for line in stdout.lines() {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if val.get("reason").and_then(|r| r.as_str()) != Some("compiler-message") {
            continue;
        }
        if let Some(msg) = val.get("message") {
            let level = msg.get("level").and_then(|l| l.as_str()).unwrap_or("info");
            if level == "error" || level == "warning" {
                let primary_span = msg
                    .get("spans")
                    .and_then(|s| s.as_array())
                    .and_then(|arr| arr.first());
                diagnostics.push(serde_json::json!({
                    "level": level,
                    "code": msg.get("code").and_then(|c| c.get("code")),
                    "message": msg.get("message"),
                    "file": primary_span.and_then(|s| s.get("file_name")),
                    "line": primary_span.and_then(|s| s.get("line_start")),
                    "column": primary_span.and_then(|s| s.get("column_start")),
                }));
            }
        }
    }

    Ok(serde_json::json!({
        "plugin": name,
        "passed": output.status.success(),
        "diagnostics": diagnostics,
    }))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    if !src.is_dir() {
        return Ok(());
    }
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &target)?;
        } else if p.is_file() {
            let _ = std::fs::copy(&p, &target)?;
        }
    }
    Ok(())
}

fn locate_engine_binary(bin_stem: &str, prefer_release: bool, with_net: bool) -> Option<PathBuf> {
    let ext = std::env::consts::EXE_EXTENSION;
    let file_name = if ext.is_empty() {
        bin_stem.to_string()
    } else {
        format!("{bin_stem}.{ext}")
    };

    let ws_root_opt = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent);

    // 1. When `prefer_release` is true and workspace `Cargo.toml` is available, let Cargo verify/build the exact feature profile (`shipping-mp` vs `shipping-static`) first!
    if prefer_release {
        if let Some(ws_root) = ws_root_opt {
            let rel_cand = ws_root.join("target").join("release").join(&file_name);
            if !cfg!(test) && ws_root.join("Cargo.toml").is_file() {
                let mut cmd = Command::new("cargo");
                cmd.current_dir(ws_root).arg("build").arg("--release");
                if bin_stem == "sag-app" {
                    cmd.arg("-p")
                        .arg("sag-app")
                        .arg("--no-default-features")
                        .arg("--features")
                        .arg(if with_net {
                            "shipping-mp"
                        } else {
                            "shipping-static"
                        })
                        .arg("--bin")
                        .arg("sag-app");
                } else if bin_stem == "sag-server" {
                    cmd.arg("-p")
                        .arg("sag-server")
                        .arg("--bin")
                        .arg("sag-server");
                } else {
                    cmd.arg("--bin").arg(bin_stem);
                }
                cmd.arg("--offline").arg("-j").arg("4");
                #[cfg(target_os = "windows")]
                sag_plugins::builder::apply_windows_msvc_env(&mut cmd);
                let _ = cmd.output();
                if rel_cand.is_file() {
                    return Some(rel_cand);
                }
            }
        }
    }

    // 2. Sibling of currently executing `sag` binary (e.g. installed SDK `bin/` or matching profile `target/<prof>/`)
    if let Ok(cur_exe) = std::env::current_exe() {
        if let Some(dir) = cur_exe.parent() {
            let sibling = dir.join(&file_name);
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }

    // 3. Fallback across workspace `target/release` and `target/debug`
    let ws_root = ws_root_opt?;
    let profiles: &[&str] = if prefer_release {
        &["release", "debug"]
    } else {
        &["debug", "release"]
    };
    for prof in profiles {
        let cand = ws_root.join("target").join(prof).join(&file_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn cook_and_build_project(
    project: &Path,
    release: bool,
    target: Option<&str>,
    strict_no_proxies: bool,
    stage_server: bool,
) -> Result<serde_json::Value, CliError> {
    let mut assets = AssetRegistry::new(project);
    if assets.slots_path().is_file() || project.join("objects").is_dir() {
        assets
            .load_all()
            .map_err(|e| CliError::Bus(sag_bus::BusError::Asset(e)))?;
    }

    if strict_no_proxies {
        let mut proxy_archetypes = Vec::new();
        for (slug, bundle) in assets.bundles() {
            if bundle.assets.mesh.override_file.is_none()
                && !project
                    .join("objects")
                    .join(slug)
                    .join("overrides")
                    .join("mesh.glb")
                    .is_file()
            {
                proxy_archetypes.push(slug.clone());
            }
        }
        if !proxy_archetypes.is_empty() {
            return Err(CliError::Message(format!(
                "[SAG_E040_PROXY_FORBIDDEN] `--strict-no-proxies` rejected {} greybox proxy archetype(s): {}",
                proxy_archetypes.len(),
                proxy_archetypes.join(", ")
            )));
        }
    }

    if project.join("objects").is_dir() {
        let _ = assets.load_object_bundles(true);
    }

    // Ensure every registered slot mesh is cooked into CAS so `.sagpak` contains all cooked `.sagmesh` blobs!
    let slot_ids: Vec<String> = assets.manifest().slots.keys().cloned().collect();
    for slot_id in slot_ids {
        if let Some(mesh_data) = assets.get_mesh(&slot_id) {
            if let Ok(cooked) = sag_assets::cook_mesh_data(mesh_data) {
                let _ = assets.cas().put_mesh(cooked, false);
            }
        }
    }

    let dist_dir = project.join("dist");
    std::fs::create_dir_all(&dist_dir)?;
    let proj_name = project
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && *s != ".")
        .unwrap_or("game");

    // 1. Pack 64-byte aligned Content-Addressed `.sagpak`
    let pak_path = dist_dir.join(format!("{proj_name}.sagpak"));
    let packed_entries = assets
        .cas()
        .pack_sagpak(&pak_path)
        .map_err(|e| CliError::Bus(sag_bus::BusError::Asset(e)))?;

    // 2. Bake `BakedConfigTable` `.rodata` (`dist/configs.sagcfg`) & verify roundtrip hash!
    let mut cfg_store = sag_config::ConfigStore::new(project.join("configs"));
    let _ = cfg_store.load_dir();
    let baked_tbl = cfg_store.build_canonical_baked_table();
    let rodata_bytes = baked_tbl.encode_rodata_bytes();
    let verified_baked = sag_config::BakedConfigTable::from_rodata_bytes(&rodata_bytes)
        .map_err(|e| CliError::Message(format!("BakedConfigTable verification failed: {e}")))?;
    let sagcfg_path = dist_dir.join("configs.sagcfg");
    std::fs::write(&sagcfg_path, &rodata_bytes)?;

    // 3. Stage standalone runtime project files into `dist/`
    if project.join("project.sag.ron").is_file() {
        let _ = std::fs::copy(
            project.join("project.sag.ron"),
            dist_dir.join("project.sag.ron"),
        )?;
    }
    for rel_dir in [
        "configs",
        "levels",
        "world",
        "blueprints",
        "objects",
        "assets",
        "ui",
    ] {
        let src = project.join(rel_dir);
        if src.is_dir() {
            let _ = copy_dir_recursive(&src, &dist_dir.join(rel_dir));
        }
    }
    let terrain_cache = project.join(".sag_cache").join("terrain");
    if terrain_cache.is_dir() {
        let _ = copy_dir_recursive(
            &terrain_cache,
            &dist_dir.join(".sag_cache").join("terrain"),
        );
    }

    // 4. Compile any external/project Tier-2 Rust plugins (`<project>/plugins/*`) with workspace-isolation rewrite!
    let mut compiled_plugins: Vec<String> = Vec::new();
    let plugins_dir = project.join("plugins");
    if release && plugins_dir.is_dir() {
        let plugin_cache = project.join(".sag_cache").join("release_plugin_build");
        std::fs::create_dir_all(&plugin_cache)?;
        // Reuse warm workspace `target` deps when available so standalone plugin builds finish in < 2s!
        let shared_target_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .map(|ws| ws.join("target").join("standalone_plugins"))
            .unwrap_or_else(|| plugin_cache.join("target"));
        std::fs::create_dir_all(&shared_target_dir)?;

        let mut plugin_entries: Vec<PathBuf> = std::fs::read_dir(&plugins_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.join("Cargo.toml").is_file())
            .collect();
        plugin_entries.sort();

        for p_dir in plugin_entries {
            let orig_manifest = p_dir.join("Cargo.toml");
            let standalone_manifest = sag_plugins::builder::ensure_standalone_plugin_manifest(
                &p_dir,
                &orig_manifest,
                &plugin_cache,
            )?;
            let mut cmd = Command::new("cargo");
            cmd.arg("build")
                .arg("--manifest-path")
                .arg(&standalone_manifest)
                .arg("--release")
                .arg("--target-dir")
                .arg(&shared_target_dir)
                .arg("--offline")
                .arg("-j")
                .arg("4");
            #[cfg(target_os = "windows")]
            sag_plugins::builder::apply_windows_msvc_env(&mut cmd);

            let out = cmd.output()?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(CliError::Message(format!(
                    "[SAG_E042_PLUGIN_BUILD] Failed to compile plugin at '{}': {stderr}",
                    p_dir.display()
                )));
            }
            let p_name = p_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("plugin")
                .to_string();
            let dist_plugins = dist_dir.join("plugins");
            std::fs::create_dir_all(&dist_plugins)?;
            let dll_ext = if cfg!(target_os = "windows") {
                "dll"
            } else if cfg!(target_os = "macos") {
                "dylib"
            } else {
                "so"
            };
            let lib_stem = p_name.replace('-', "_");
            let built_cdylib = shared_target_dir
                .join("release")
                .join(format!("{lib_stem}.{dll_ext}"));
            if built_cdylib.is_file() {
                let _ = std::fs::copy(
                    &built_cdylib,
                    dist_plugins.join(format!("{lib_stem}.{dll_ext}")),
                );
            }
            compiled_plugins.push(p_name);
        }
    }

    // 5. Stage standalone shipping game executable (`dist/<proj_name>.exe`) & optional `dist/sag-server.exe`!
    let exe_suffix = if std::env::consts::EXE_EXTENSION.is_empty() {
        String::new()
    } else {
        format!(".{}", std::env::consts::EXE_EXTENSION)
    };
    let project_declares_net = std::fs::read_to_string(project.join("project.sag.ron"))
        .ok()
        .is_some_and(|s| s.contains("sag-net-standard") || s.contains("sag-net-mesh"));
    let with_net = stage_server || project_declares_net;

    let mut staged_game_exe: Option<String> = None;
    if let Some(app_bin) = locate_engine_binary("sag-app", release, with_net) {
        let dst_exe = dist_dir.join(format!("{proj_name}{exe_suffix}"));
        if std::fs::copy(&app_bin, &dst_exe).is_ok() {
            staged_game_exe = Some(dst_exe.display().to_string());
        }
    }

    let mut staged_server_exe: Option<String> = None;
    if with_net {
        if let Some(srv_bin) = locate_engine_binary("sag-server", release, true) {
            let dst_srv = dist_dir.join(format!("sag-server{exe_suffix}"));
            if std::fs::copy(&srv_bin, &dst_srv).is_ok() {
                staged_server_exe = Some(dst_srv.display().to_string());
            }
        }
    }

    let launch_manifest = serde_json::json!({
        "project": proj_name,
        "profile": if release { "release" } else { "dev" },
        "sagpak": pak_path.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
        "baked_configs": "configs.sagcfg",
        "config_bake_hash": format!("0x{:016x}", verified_baked.bake_hash()),
        "cas_blobs_packed": packed_entries,
        "compiled_plugins": compiled_plugins,
        "executable": staged_game_exe,
        "server_executable": staged_server_exe,
    });
    std::fs::write(
        dist_dir.join("launch_manifest.json"),
        serde_json::to_string_pretty(&launch_manifest).unwrap_or_default(),
    )?;

    Ok(serde_json::json!({
        "built": true,
        "profile": if release { "release" } else { "dev" },
        "target": target.unwrap_or(std::env::consts::ARCH),
        "strict_no_proxies": strict_no_proxies,
        "dist_dir": dist_dir.display().to_string(),
        "sagpak": pak_path.display().to_string(),
        "baked_configs": sagcfg_path.display().to_string(),
        "config_bake_hash": format!("0x{:016x}", verified_baked.bake_hash()),
        "cas_blobs_packed": packed_entries,
        "compiled_plugins": compiled_plugins,
        "executable": staged_game_exe,
        "server_executable": staged_server_exe,
    }))
}

fn run_determinism_check(project: &Path, check_det: bool) -> Result<serde_json::Value, CliError> {
    let mut violations = Vec::new();
    let plugins_dir = project.join("plugins");
    if check_det && plugins_dir.is_dir() {
        let banned = [
            ("std::collections::HashMap", "Use BTreeMap or deterministic index for iteration order"),
            ("SystemTime::now", "Read simulation time from FixedClock / PluginContext::dt"),
            ("Instant::now", "Wall-clock timers break deterministic replay & lockstep"),
            ("thread_rng", "Use deterministic seeded RNG stored in an ECS Pod component"),
        ];
        visit_rs_files(&plugins_dir, &mut |file_path, content| {
            for (line_idx, line) in content.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.starts_with("//") {
                    continue;
                }
                for &(pat, hint) in &banned {
                    if trimmed.contains(pat) {
                        violations.push(serde_json::json!({
                            "file": file_path.display().to_string(),
                            "line": line_idx + 1,
                            "pattern": pat,
                            "hint": hint,
                        }));
                    }
                }
            }
        });
    }

    // Also run 30-tick dual-timeline state_hash parity check on the project!
    let rt = ProjectRuntime::load_project(project)?;
    let net_parity = rt.net_verify_json(2, "standard", 1, 30, 0, 0.0);
    let parity_ok = net_parity["passed"].as_bool().unwrap_or(false);

    Ok(serde_json::json!({
        "passed": violations.is_empty() && parity_ok,
        "static_violations": violations,
        "sim_parity": net_parity,
    }))
}

fn visit_rs_files(dir: &Path, cb: &mut dyn FnMut(&Path, &str)) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && path.file_name().and_then(|s| s.to_str()) != Some("target") {
            visit_rs_files(&path, cb);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                cb(&path, &raw);
            }
        }
    }
}

fn execute_cli(cli: Cli) -> Result<serde_json::Value, CliError> {
    // Handle streaming `sag board watch` directly over BusClient.
    if let Commands::Board {
        sub:
            BoardCommands::Watch {
                ref topics,
                ref volume,
                max_events,
            },
    } = cli.command
    {
        let mut client =
            BusClient::connect_from_project_with_token(&cli.project, cli.token.clone())?;
        if let Some(ref aid) = cli.agent {
            client.set_agent_id(aid.clone());
        }
        let mut events = Vec::new();
        client.watch_board(
            topics.as_deref(),
            volume.as_deref(),
            max_events,
            |ev| {
                if max_events.is_some() {
                    events.push(ev.clone());
                } else if let Ok(s) = serde_json::to_string(ev) {
                    println!("{s}");
                }
                true
            },
        )?;
        return Ok(serde_json::json!({
            "watched": true,
            "events": events,
        }));
    }

    let Some((method, mut params, mutates_world)) = build_rpc_call(&cli)? else {
        return execute_local_toolchain_command(&cli);
    };

    if let Some(ref inst) = cli.instance {
        if let Some(obj) = params.as_object_mut() {
            obj.entry("instance")
                .or_insert_with(|| serde_json::Value::String(inst.clone()));
        }
    }

    // 1. Try live authenticated BusDaemon via `<project>/.sag_cache/daemon.json` first.
    if let Ok(mut client) =
        BusClient::connect_from_project_with_token(&cli.project, cli.token.clone())
    {
        if let Some(ref aid) = cli.agent {
            client.set_agent_id(aid.clone());
        }
        client.set_default_instance(cli.instance.clone());
        return client.call(&method, params).map_err(CliError::from);
    }

    // 2. Fast-path stateless blueprint check/compile without loading full world.
    if method == "blueprint.check" || method == "blueprint.compile" {
        if let Some(source) = params.get("source").and_then(|v| v.as_str()) {
            return match validate_blueprint_ron(source) {
                Ok((doc, warnings)) => {
                    let mut out = serde_json::json!({
                        "valid": true,
                        "id": doc.id,
                        "schema_version": doc.schema_version,
                        "target_archetype": doc.target_archetype,
                        "initial_state": doc.state_machine.initial,
                        "states": doc.state_machine.states.keys().collect::<Vec<_>>(),
                        "warnings": warnings,
                    });
                    if method == "blueprint.compile" {
                        let compiled = CompiledBlueprint::compile(&doc);
                        out["instruction_count"] = serde_json::json!(compiled.instructions.len());
                    }
                    Ok(out)
                }
                Err(diagnostics) => Ok(serde_json::json!({
                    "valid": false,
                    "diagnostics": diagnostics,
                })),
            };
        }
    }

    // 3. Enforce `.sag_cache/editor.lock` split-brain protection before offline disk fallback!
    if let Err(diag) = check_offline_split_brain(&cli.project, cli.force_offline) {
        return Err(CliError::Bus(sag_bus::BusError::Rpc {
            code: -32001,
            message: format!("[{}] {}", diag.code, diag.message),
            data: Some(serde_json::to_value(diag).unwrap_or_default()),
        }));
    }

    // Offline `sag capture` delegates directly to `sag-app --capture-out` for full Phase 3 GPU rendering!
    if method == "capture" {
        if let Some(app_bin) = locate_engine_binary("sag-app", false, false) {
            let out_dir = params
                .get("out_dir")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    cli.project
                        .join(".sag_cache")
                        .join("captures")
                        .join("offline")
                });
            let passes_csv = params
                .get("passes")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str())
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_else(|| "rgb,semantic_id".to_string());

            let mut cmd = std::process::Command::new(app_bin);
            cmd.arg("--project")
                .arg(&cli.project)
                .arg("--capture-out")
                .arg(&out_dir)
                .arg("--capture-passes")
                .arg(&passes_csv);
            if let Some(cam) = params
                .get("camera")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
            {
                cmd.arg(format!("--capture-camera={cam}"));
            }
            if let Some(vol) = params
                .get("volume")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
            {
                cmd.arg("--capture-volume").arg(vol);
            }
            if let Ok(output) = cmd.output() {
                if output.status.success() {
                    let json_slice = output
                        .stdout
                        .iter()
                        .position(|&b| b == b'{')
                        .map(|idx| &output.stdout[idx..])
                        .unwrap_or(&output.stdout);
                    if let Ok(mut val) = serde_json::from_slice::<serde_json::Value>(json_slice) {
                        if params.get("shm").and_then(|v| v.as_bool()).unwrap_or(false) {
                            let mut runtime = ProjectRuntime::load_project(&cli.project)?;
                            let mut shm_map = serde_json::Map::new();
                            if let Some(files_obj) =
                                val.get("files").and_then(|f| f.as_object()).cloned()
                            {
                                for (k, fp) in files_obj {
                                    if let Some(fp_str) = fp.as_str() {
                                        if let Ok(bytes) = std::fs::read(fp_str) {
                                            if let Ok(desc) = runtime.shm.write_payload(&bytes) {
                                                if let Ok(dv) = serde_json::to_value(desc) {
                                                    shm_map.insert(k, dv);
                                                }
                                            }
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
                        return Ok(val);
                    }
                } else {
                    let err_txt = String::from_utf8_lossy(&output.stderr);
                    return Err(CliError::Message(format!(
                        "offline Phase 3 capture failed: {}",
                        err_txt.trim()
                    )));
                }
            }
        }
    }

    if method == "plugin.build" {
        let name = params
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let plugin_dir = cli.project.join("plugins").join(name);
        if !plugin_dir.join("Cargo.toml").is_file() {
            return Err(CliError::Message(format!(
                "[SAG_E038_PLUGIN_NOT_FOUND] Plugin manifest not found at {}",
                plugin_dir.join("Cargo.toml").display()
            )));
        }
        let cache_dir = cli.project.join(".sag_cache").join("plugin_build");
        let built = sag_plugins::IncrementalWasmBuilder::new(&cache_dir)
            .build_plugin(&plugin_dir)
            .map_err(|e| CliError::Message(format!("WASM plugin build failed: {e}")))?;
        let out_dir = cli.project.join(".sag_cache").join("plugins");
        std::fs::create_dir_all(&out_dir)?;
        let out_wasm = out_dir.join(format!("{name}.wasm"));
        std::fs::write(&out_wasm, &built.wasm_bytes)?;
        return Ok(serde_json::json!({
            "built": true,
            "mode": "offline",
            "plugin": name,
            "wasm_path": out_wasm.display().to_string(),
            "wasm_bytes": built.wasm_bytes.len(),
            "elapsed_ms": built.elapsed_ms,
        }));
    }

    let mut runtime = ProjectRuntime::load_project(&cli.project)?;
    let value = dispatch_rpc(&mut runtime, &method, params, None).map_err(|rpc_err| {
        CliError::Bus(sag_bus::BusError::Rpc {
            code: rpc_err.code,
            message: rpc_err.message,
            data: rpc_err.data,
        })
    })?;

    if mutates_world
        && matches!(
            method.as_str(),
            "world.tx" | "archetype.upsert" | "archetype.delete" | "ledger.revert" | "ledger.acknowledge"
        )
    {
        let _ = runtime.save_world_manifest();
    }

    Ok(value)
}

fn main() {
    let cli = Cli::parse();
    match execute_cli(cli) {
        Ok(value) => {
            let pretty =
                serde_json::to_string_pretty(&value).unwrap_or_else(|_| value.to_string());
            println!("{pretty}");
            if value.get("passed") == Some(&serde_json::Value::Bool(false)) {
                std::process::exit(1);
            }
        }
        Err(err) => {
            let err_json = match &err {
                CliError::Bus(sag_bus::BusError::Rpc {
                    code,
                    message,
                    data,
                }) => serde_json::json!({
                    "error": true,
                    "code": code,
                    "message": message,
                    "diagnostics": data,
                }),
                other => serde_json::json!({
                    "error": true,
                    "message": other.to_string(),
                }),
            };
            eprintln!(
                "{}",
                serde_json::to_string_pretty(&err_json).unwrap_or_else(|_| err.to_string())
            );
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sag_bus::{remove_editor_lock_if_owned, write_editor_lock};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sag_cli_test_{label}_{}_{}",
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

    fn base_cli(project: PathBuf, command: Commands) -> Cli {
        Cli {
            project,
            instance: None,
            agent: None,
            token: None,
            force_offline: false,
            command,
        }
    }

    #[test]
    fn parses_all_16_cli_verb_families_token_budgets_and_capture_pass_aliases() {
        assert_eq!(parse_token_budget("1500").unwrap(), 1500);
        assert_eq!(parse_token_budget("1500tok").unwrap(), 1500);
        assert!(parse_token_budget("abc").is_err());
        assert_eq!(
            normalize_capture_passes("rgb,depth,seg,navmesh"),
            vec!["rgb", "depth", "semantic_id", "navmesh"]
        );

        let cases: &[&[&str]] = &[
            &["sag", "connect", "--agent", "antigravity"],
            &["sag", "connect", "--token", "sag_sess_demo", "--agent", "codex"],
            &["sag", "--instance", "pie-client-1", "status"],
            &["sag", "board", "list", "--since", "2", "--unacked"],
            &["sag", "board", "read", "--unacked"],
            &["sag", "board", "ack", "1,2", "--note", "Looks good"],
            &["sag", "board", "ack", "--seq", "1", "--note", "Done"],
            &["sag", "discover"],
            &["sag", "schema", "archetype", "turret_guard"],
            &["sag", "archetype", "list"],
            &["sag", "archetype", "inspect", "turret_guard"],
            &[
                "sag",
                "world",
                "query",
                "--volume",
                "vol/sunken_courtyard",
                "--budget",
                "1200tok",
                "--cursor",
                "1:0:4294967296",
                "--components",
            ],
            &["sag", "probe", "reachability", "--from", "0,0,0", "--to", "5,0,-10"],
            &["sag", "reviser", "delete", "rev_0001"],
            &["sag", "ledger", "ack", "1"],
            &["sag", "blueprint", "compile", "blueprints/turret.bp.ron"],
            &["sag", "plugin", "scaffold", "combat_mod", "--genre", "arena"],
            &["sag", "pie", "verify", "--from-start", "--ticks", "120"],
            &[
                "sag",
                "net",
                "verify",
                "--topology",
                "standard",
                "--clients",
                "16",
                "--duration",
                "30s",
                "--rtt-ms",
                "120",
                "--jitter-ms",
                "25",
                "--loss",
                "0.08",
                "--reorder",
                "0.02",
                "--verify-possession-handoffs",
            ],
            &[
                "sag",
                "net",
                "verify",
                "--topology",
                "mesh",
                "--nodes",
                "4",
                "--clients",
                "64",
                "--duration",
                "30s",
                "--rtt-ms",
                "60",
                "--loss",
                "0.03",
                "--verify-cell-handoffs",
                "--verify-hot-split",
            ],
            &["sag", "capture", "--passes", "rgb,depth,seg", "--shm"],
            &["sag", "build", "--release", "--strict-no-proxies", "--server"],
            &["sag", "run", "--dev"],
            &["sag", "check", "--determinism"],
        ];

        for args in cases {
            Cli::try_parse_from(*args)
                .unwrap_or_else(|e| panic!("failed to parse {args:?}: {e}"));
        }
    }

    #[test]
    fn offline_cli_fallback_split_brain_guard_board_pie_net_and_build_work() {
        let tmp = TempDir::new("offline_v2_flow");

        // 1. Split-brain guard blocks unforced offline fallback when editor.lock has connect_open=false!
        write_editor_lock(&tmp.path, false).expect("write closed editor.lock");
        let blocked = execute_cli(base_cli(tmp.path.clone(), Commands::Discover))
            .expect_err("must block split-brain offline fallback");
        assert!(blocked.to_string().contains("SAG_E001_CONNECT_CLOSED"));

        // `--force-offline` bypasses explicitly when intended
        let mut forced = base_cli(tmp.path.clone(), Commands::Discover);
        forced.force_offline = true;
        let disc = execute_cli(forced).expect("forced offline discover");
        assert_eq!(disc["entities"], 0);
        remove_editor_lock_if_owned(&tmp.path);

        // 2. Offline board post -> list -> ack
        let posted = execute_cli(base_cli(
            tmp.path.clone(),
            Commands::Board {
                sub: BoardCommands::Post {
                    msg_type: "LevelBlockoutPrompt".into(),
                    state: "Thinking".into(),
                    message: "Create courtyard pillars".into(),
                    active_seq: None,
                    archetype_id: None,
                },
            },
        ))
        .expect("board post");
        assert_eq!(posted["seq"], 1);

        execute_cli(base_cli(
            tmp.path.clone(),
            Commands::Board {
                sub: BoardCommands::Ack {
                    seqs: vec![1],
                    seq_flag: Vec::new(),
                    note: Some("Done".into()),
                },
            },
        ))
        .expect("board ack");

        let unacked = execute_cli(base_cli(
            tmp.path.clone(),
            Commands::Board {
                sub: BoardCommands::List {
                    since: None,
                    unacked: true,
                    limit: 50,
                },
            },
        ))
        .expect("board list unacked");
        assert_eq!(unacked["count"], 0);

        // 3. Offline world tx + query + blueprint compile + pie verify + net verify + build
        let patch_path = tmp.path.join("patch.ron");
        std::fs::write(
            &patch_path,
            r#"
CommandBatch(
    reason: "Spawn floor & crate offline",
    ops: [
        SpawnEntity(
            name: "Floor",
            role: "floor",
            slot_id: "slot://env/floor",
            position: (0.0, -0.5, 0.0),
            scale: (20.0, 1.0, 20.0),
        ),
        SpawnEntity(
            name: "OfflineCrate",
            role: "cover",
            slot_id: "slot://env/crate",
            position: (2.0, 0.5, -4.0),
        ),
    ],
)
"#,
        )
        .unwrap();

        let tx = execute_cli(base_cli(
            tmp.path.clone(),
            Commands::World {
                sub: WorldCommands::Tx {
                    file: patch_path,
                    verify: Some(5),
                    check_clipping: true,
                },
            },
        ))
        .expect("offline world tx");
        assert_eq!(tx["committed"], true);

        let bp_path = tmp.path.join("simple.bp.ron");
        std::fs::write(
            &bp_path,
            r#"
Blueprint(
    id: "bp/simple",
    schema_version: 2,
    target_archetype: "turret_guard",
    state_machine: StateMachine(
        initial: "Idle",
        states: {
            "Idle": State(on_tick: []),
        },
    ),
)
"#,
        )
        .unwrap();
        let bp_res = execute_cli(base_cli(
            tmp.path.clone(),
            Commands::Blueprint {
                sub: BlueprintCommands::Compile { path: bp_path },
            },
        ))
        .expect("offline blueprint compile");
        assert_eq!(bp_res["valid"], true);
        assert_eq!(bp_res["schema_version"], 2);

        let pie_res = execute_cli(base_cli(
            tmp.path.clone(),
            Commands::Pie {
                sub: PieCommands::Verify {
                    from_start: true,
                    from_here: false,
                    ticks: 10,
                    players: 1,
                },
            },
        ))
        .expect("offline pie verify");
        assert_eq!(pie_res["passed"], true);

        let net_res = execute_cli(base_cli(
            tmp.path.clone(),
            Commands::Net {
                sub: NetCommands::Verify {
                    clients: 2,
                    topology: "standard".into(),
                    nodes: 1,
                    ticks: 36,
                    duration: None,
                    rtt_ms: 20,
                    jitter_ms: 0,
                    loss: 0.0,
                    reorder: 0.0,
                    verify_possession_handoffs: false,
                    verify_cell_handoffs: false,
                    verify_hot_split: false,
                    seed: 2026,
                },
            },
        ))
        .expect("offline net verify");
        assert_eq!(net_res["passed"], true);
        assert_eq!(net_res["desyncs"], 0);

        let scaf = execute_cli(base_cli(
            tmp.path.clone(),
            Commands::Plugin {
                sub: PluginCommands::Scaffold {
                    name: "arena_rules".into(),
                    genre: "arena".into(),
                },
            },
        ))
        .expect("plugin scaffold");
        assert_eq!(scaf["scaffolded"], true);

        let det = execute_cli(base_cli(
            tmp.path.clone(),
            Commands::Check { determinism: true },
        ))
        .expect("determinism check");
        assert_eq!(det["passed"], true);

        let built = execute_cli(base_cli(
            tmp.path.clone(),
            Commands::Build {
                release: true,
                target: None,
                strict_no_proxies: false,
                server: false,
            },
        ))
        .expect("sag build");
        assert_eq!(built["built"], true);
    }
}
