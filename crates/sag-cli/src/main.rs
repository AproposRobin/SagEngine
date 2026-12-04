//! `sag` — Terse, zero-MCP CLI for operating Sagittarius Engine projects over `sag-bus`
//! (connects automatically to a running `BusDaemon` via `.sag_cache/daemon.json`, or falls
//! back seamlessly to direct offline execution against `--project` on disk).

use clap::{Parser, Subcommand};
use sag_blueprints::validate_blueprint_ron;
use sag_bus::{dispatch_rpc, BusClient, BusOp, CommandBatch, ProjectRuntime};
use std::path::{Path, PathBuf};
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

/// Sagittarius Engine AI & Developer Control CLI (`sag-bus`).
#[derive(Debug, Parser)]
#[command(name = "sag", version, about = "AI-first control CLI for Sagittarius Engine")]
struct Cli {
    /// Path to the Sagittarius project root (defaults to current directory).
    #[arg(long, global = true, default_value = ".")]
    project: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Returns compact (< 1 KB) capability index, volumes, configs, plugins, and open revisers.
    Discover,

    /// Progressive on-demand schema lookup (`component`, `config`, `blueprint`, `volume`, `op`, `slot`).
    Schema {
        /// Schema category (component, config, blueprint, volume, op, slot).
        kind: String,
        /// Target schema name (e.g. LocalTransform, movement, SpawnProjectile).
        name: String,
    },

    /// Inspect or atomically mutate the ECS world.
    World {
        #[command(subcommand)]
        sub: WorldCommands,
    },

    /// Run deterministic symbolic spatial probes (`reachability`, `sightline`, `clearance`, `clipping`, `slice`).
    Probe {
        #[command(subcommand)]
        sub: ProbeCommands,
    },

    /// Validate Tier-1 declarative logic blueprints (`*.bp.ron`).
    Blueprint {
        #[command(subcommand)]
        sub: BlueprintCommands,
    },

    /// Inspect, create, or resolve human-to-AI Viewport Reviser tickets.
    Reviser {
        #[command(subcommand)]
        sub: ReviserCommands,
    },

    /// Print live or offline project runtime status digest.
    Status,
}

#[derive(Debug, Subcommand)]
enum WorldCommands {
    /// Token-budgeted semantic summary of entities inside the world or a specific volume.
    Query {
        /// Optional InformativeVolume ID or slug (e.g. `vol/sunken_courtyard` or `sunken_courtyard`).
        #[arg(long)]
        volume: Option<String>,
        /// Maximum response token budget (accepts `1500` or `1500tok`).
        #[arg(long, default_value = "1500", value_parser = parse_token_budget)]
        budget: usize,
        /// Include non-default component diffs per entity.
        #[arg(long)]
        components: bool,
    },

    /// Execute an atomic CommandBatch patch from a RON or JSON file with optional headless verification.
    Tx {
        /// Path to a RON or JSON `CommandBatch` (or list of `BusOp`s) patch file.
        #[arg(long)]
        file: PathBuf,
        /// Override number of headless fixed-step verification ticks before committing.
        #[arg(long)]
        verify: Option<u32>,
        /// Enable collider clipping check during verification.
        #[arg(long)]
        check_clipping: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ProbeCommands {
    /// Deterministic 2.5D A* reachability check between two points, entities, or volume portals.
    Reachability {
        #[arg(long)]
        from: String,
        #[arg(long)]
        to: String,
        #[arg(long, default_value_t = 0.4)]
        radius: f32,
    },

    /// Unobstructed line-of-sight raycast between two points, entities, or portals.
    Sightline {
        #[arg(long)]
        from: String,
        #[arg(long)]
        to: String,
    },

    /// Upright capsule clearance test at a world point, entity, or portal.
    Clearance {
        #[arg(long)]
        point: String,
        #[arg(long, default_value_t = 0.4)]
        radius: f32,
        #[arg(long, default_value_t = 1.8)]
        height: f32,
    },

    /// Detect interpenetrating collider pairs across the level.
    Clipping,

    /// Generate a compact top-down ASCII elevation heightmap slice for text-only LLMs.
    Slice {
        /// Minimum XZ corner as `x,z`.
        #[arg(long)]
        min_xz: Option<String>,
        /// Maximum XZ corner as `x,z`.
        #[arg(long)]
        max_xz: Option<String>,
        /// Grid resolution per axis (1..=64).
        #[arg(long, default_value_t = 24)]
        res: usize,
        /// Optional volume ID/slug to derive bounds automatically.
        #[arg(long)]
        volume: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum BlueprintCommands {
    /// Validate a Tier-1 RON blueprint file against schema in `< 1 ms`.
    Check {
        /// Path to the `.bp.ron` or `.ron` blueprint file.
        path: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
enum ReviserCommands {
    /// List Reviser tickets in the project.
    List {
        /// Show only open (non-Resolved) Revisers.
        #[arg(long)]
        open: bool,
    },

    /// Attach a new Reviser note to an entity, volume, asset slot, or world point.
    Add {
        /// Target spec: `entity:<id>`, `volume:<id>`, `vol/<id>`, `slot://<path>`, or `point:<x>,<y>,<z>`.
        #[arg(long)]
        target: String,
        /// Directive or note message body.
        #[arg(long)]
        message: String,
        /// Explicitly authorize AI lock override for this Reviser target.
        #[arg(long)]
        allow_lock_override: bool,
    },

    /// Mark an existing Reviser ticket as `Resolved`.
    Resolve {
        /// Reviser ticket ID (e.g. `rev_0001`).
        id: String,
        /// Optional resolution note appended to the thread.
        #[arg(long)]
        reply: Option<String>,
    },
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

    // Default to RON, falling back to JSON if needed.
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

fn build_rpc_call(
    project: &Path,
    command: &Commands,
) -> Result<(String, serde_json::Value, bool), CliError> {
    match command {
        Commands::Discover => Ok(("discover".to_string(), serde_json::json!({}), false)),

        Commands::Schema { kind, name } => Ok((
            "schema".to_string(),
            serde_json::json!({ "kind": kind, "name": name }),
            false,
        )),

        Commands::World { sub } => match sub {
            WorldCommands::Query {
                volume,
                budget,
                components,
            } => Ok((
                "world.query".to_string(),
                serde_json::json!({
                    "volume": volume,
                    "budget_tokens": budget,
                    "include_components": components,
                }),
                false,
            )),
            WorldCommands::Tx {
                file,
                verify,
                check_clipping,
            } => {
                let resolved = if file.is_absolute() || file.exists() {
                    file.clone()
                } else {
                    project.join(file)
                };
                let mut batch = parse_command_batch_file(&resolved)?;
                if let Some(ticks) = verify {
                    batch.verify.ticks = *ticks;
                }
                if *check_clipping {
                    batch.verify.check_clipping = true;
                }
                Ok(("world.tx".to_string(), serde_json::to_value(batch)?, true))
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
                ProbeCommands::Clipping => serde_json::json!({
                    "kind": "clipping",
                }),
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
            Ok(("probe".to_string(), params, false))
        }

        Commands::Blueprint {
            sub: BlueprintCommands::Check { path },
        } => {
            let resolved = if path.is_absolute() || path.exists() {
                path.clone()
            } else {
                project.join(path)
            };
            let source = std::fs::read_to_string(&resolved)?;
            Ok((
                "blueprint.check".to_string(),
                serde_json::json!({ "source": source, "path": resolved.display().to_string() }),
                false,
            ))
        }

        Commands::Reviser { sub } => match sub {
            ReviserCommands::List { open } => Ok((
                "reviser.list".to_string(),
                serde_json::json!({ "open_only": open }),
                false,
            )),
            ReviserCommands::Add {
                target,
                message,
                allow_lock_override,
            } => Ok((
                "reviser.add".to_string(),
                serde_json::json!({
                    "target": target,
                    "message": message,
                    "allow_lock_override": allow_lock_override,
                }),
                true,
            )),
            ReviserCommands::Resolve { id, reply } => Ok((
                "reviser.resolve".to_string(),
                serde_json::json!({
                    "id": id,
                    "reply": reply,
                }),
                true,
            )),
        },

        Commands::Status => Ok(("status".to_string(), serde_json::json!({}), false)),
    }
}

fn execute_cli(cli: Cli) -> Result<serde_json::Value, CliError> {
    // Fast-path `blueprint check` offline directly if no daemon is needed/running, or via daemon if connected.
    let (method, params, mutates_world) = build_rpc_call(&cli.project, &cli.command)?;

    // 1. Try live BusDaemon via `<project>/.sag_cache/daemon.json` first.
    if let Ok(mut client) = BusClient::connect_from_project(&cli.project) {
        return client.call(&method, params).map_err(CliError::from);
    }

    // 2. Seamless direct offline fallback against `--project` on disk.
    if method == "blueprint.check" {
        if let Some(source) = params.get("source").and_then(|v| v.as_str()) {
            return match validate_blueprint_ron(source) {
                Ok((doc, warnings)) => Ok(serde_json::json!({
                    "valid": true,
                    "id": doc.id,
                    "schema_version": doc.schema_version,
                    "initial_state": doc.state_machine.initial,
                    "states": doc.state_machine.states.keys().collect::<Vec<_>>(),
                    "warnings": warnings,
                })),
                Err(diagnostics) => Ok(serde_json::json!({
                    "valid": false,
                    "diagnostics": diagnostics,
                })),
            };
        }
    }

    let mut runtime = ProjectRuntime::load_project(&cli.project)?;
    let value = dispatch_rpc(&mut runtime, &method, params, None).map_err(|rpc_err| {
        CliError::Bus(sag_bus::BusError::Rpc {
            code: rpc_err.code,
            message: rpc_err.message,
            data: rpc_err.data,
        })
    })?;

    if mutates_world && method == "world.tx" {
        let _ = runtime.save_world_manifest();
    }

    Ok(value)
}

fn main() {
    let cli = Cli::parse();
    match execute_cli(cli) {
        Ok(value) => {
            let pretty = serde_json::to_string_pretty(&value)
                .unwrap_or_else(|_| value.to_string());
            println!("{pretty}");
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

    #[test]
    fn parses_all_cli_subcommands_and_token_budgets() {
        assert_eq!(parse_token_budget("1500").unwrap(), 1500);
        assert_eq!(parse_token_budget("1500tok").unwrap(), 1500);
        assert!(parse_token_budget("abc").is_err());

        let parsed = Cli::try_parse_from([
            "sag",
            "--project",
            "samples/arena_proving_ground",
            "world",
            "query",
            "--volume",
            "vol/sunken_courtyard",
            "--budget",
            "1200tok",
            "--components",
        ])
        .expect("parse world query");
        assert_eq!(parsed.project, PathBuf::from("samples/arena_proving_ground"));
        match parsed.command {
            Commands::World {
                sub:
                    WorldCommands::Query {
                        volume,
                        budget,
                        components,
                    },
            } => {
                assert_eq!(volume.as_deref(), Some("vol/sunken_courtyard"));
                assert_eq!(budget, 1200);
                assert!(components);
            }
            _ => panic!("expected World::Query"),
        }

        let probe_cli = Cli::try_parse_from([
            "sag",
            "probe",
            "reachability",
            "--from",
            "0,0,0",
            "--to",
            "5,0,-10",
            "--radius",
            "0.45",
        ])
        .expect("parse probe reachability");
        assert!(matches!(
            probe_cli.command,
            Commands::Probe {
                sub: ProbeCommands::Reachability { .. }
            }
        ));
    }

    #[test]
    fn offline_cli_fallback_runs_discover_schema_tx_reviser_and_blueprint_check() {
        let tmp = TempDir::new("offline_flow");

        // 1. Offline discover
        let disc = execute_cli(Cli {
            project: tmp.path.clone(),
            command: Commands::Discover,
        })
        .expect("offline discover");
        assert_eq!(disc["entities"], 0);

        // 2. Offline schema
        let sch = execute_cli(Cli {
            project: tmp.path.clone(),
            command: Commands::Schema {
                kind: "component".into(),
                name: "LocalTransform".into(),
            },
        })
        .expect("offline schema");
        assert_eq!(sch["name"], "LocalTransform");

        // 3. Offline world tx from RON patch file
        let patch_path = tmp.path.join("patch.ron");
        std::fs::write(
            &patch_path,
            r#"
CommandBatch(
    reason: "Spawn test crate offline",
    ops: [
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

        let tx = execute_cli(Cli {
            project: tmp.path.clone(),
            command: Commands::World {
                sub: WorldCommands::Tx {
                    file: patch_path,
                    verify: Some(5),
                    check_clipping: true,
                },
            },
        })
        .expect("offline world tx");
        assert_eq!(tx["committed"], true);

        // Reloading via offline world query sees the persisted entity!
        let query = execute_cli(Cli {
            project: tmp.path.clone(),
            command: Commands::World {
                sub: WorldCommands::Query {
                    volume: None,
                    budget: 1500,
                    components: false,
                },
            },
        })
        .expect("offline world query");
        assert_eq!(query["returned_count"], 1);
        assert_eq!(query["entities"][0]["name"], "OfflineCrate");

        // 4. Offline blueprint check
        let bp_path = tmp.path.join("simple.bp.ron");
        std::fs::write(
            &bp_path,
            r#"
Blueprint(
    id: "bp/simple",
    schema_version: 1,
    target_archetype: ["Transform"],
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
        let bp_res = execute_cli(Cli {
            project: tmp.path.clone(),
            command: Commands::Blueprint {
                sub: BlueprintCommands::Check { path: bp_path },
            },
        })
        .expect("offline blueprint check");
        assert_eq!(bp_res["valid"], true);

        // 5. Offline reviser add -> list -> resolve
        let added = execute_cli(Cli {
            project: tmp.path.clone(),
            command: Commands::Reviser {
                sub: ReviserCommands::Add {
                    target: "point:2.0,0.5,-4.0".into(),
                    message: "Raise cover height slightly".into(),
                    allow_lock_override: false,
                },
            },
        })
        .expect("offline reviser add");
        let rev_id = added["reviser_id"].as_str().unwrap().to_string();

        let open_list = execute_cli(Cli {
            project: tmp.path.clone(),
            command: Commands::Reviser {
                sub: ReviserCommands::List { open: true },
            },
        })
        .expect("offline reviser list");
        assert_eq!(open_list["count"], 1);

        let resolved = execute_cli(Cli {
            project: tmp.path.clone(),
            command: Commands::Reviser {
                sub: ReviserCommands::Resolve {
                    id: rev_id,
                    reply: Some("Done".into()),
                },
            },
        })
        .expect("offline reviser resolve");
        assert_eq!(resolved["resolved"], true);
    }
}
