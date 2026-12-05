//! `sag-server` — Stripped Headless Dedicated Server & Server-Mesh Worker Binary (`TDD-006` §2, §5, §6).
//!
//! Zero `wgpu`, `winit`, `egui`, or `kira` dependencies (`< 64 MB` release binary!).
//! Supports both `sag-net-standard` (`2–250p` Direct Authoritative MP) and `sag-net-mesh`
//! (`--mesh-worker`, `1,000+p` Seamless Dynamic Server Meshing worker node).

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use parking_lot::RwLock;
use sag_config::{BakedConfigTable, ConfigStore};
use sag_kernel::{FixedClock, JobPool};
use sag_net::{
    LoopbackNetHub, NetTopologyDriver, NetTransport, PeerId, QuicDevCertificate, QuicNetTransport,
    UdpNetTransport,
};
use sag_net_mesh::{worker_peer_id, MeshPartitionOrchestrator, MeshWorkerDriver};
use sag_net_standard::StandardServerDriver;
use sag_world::{
    load_level_ron, EmbeddedWalPersistence, SchemaRegistry, World, WorldInstance, WorldInstanceId,
};
use serde::Serialize;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum ServerTopologyArg {
    Standard,
    Mesh,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum TransportKindArg {
    Quic,
    Udp,
    Loopback,
}

#[derive(Parser, Debug)]
#[command(
    name = "sag-server",
    version,
    about = "Sagittarius Engine Headless Authoritative Dedicated Server & Server-Mesh Worker"
)]
struct ServerCli {
    /// Network topology plugin (`standard` for 2–250p direct MP, `mesh` for 1,000+p server-mesh worker)
    #[arg(long, value_enum, default_value_t = ServerTopologyArg::Standard)]
    topology: ServerTopologyArg,

    /// Convenience alias forcing `--topology mesh` worker mode
    #[arg(long, default_value_t = false)]
    mesh_worker: bool,

    /// Mesh worker node index (`0..total-nodes`, used when `--topology mesh` or `--mesh-worker`)
    #[arg(long, default_value_t = 0)]
    node_id: u16,

    /// Total mesh worker nodes in the cluster
    #[arg(long, default_value_t = 4)]
    total_nodes: u16,

    /// Upstream `sag-gateway` intra-cluster address when running as `--mesh-worker`
    #[arg(long, default_value = "127.0.0.1:7790")]
    gateway_addr: SocketAddr,

    /// Bind socket address (`0.0.0.0:7777` or `127.0.0.1:7777`)
    #[arg(long, default_value = "127.0.0.1:7777")]
    bind: SocketAddr,

    /// Wire transport backend (`quic` RFC 9221, `udp` ChaCha20-Poly1305, or `loopback`)
    #[arg(long, value_enum, default_value_t = TransportKindArg::Quic)]
    transport: TransportKindArg,

    /// Project root directory (or packaged `dist/` directory) containing levels & configs
    #[arg(long)]
    project: Option<PathBuf>,

    /// Explicit `.ron` level file to load (overrides automatic `<project>/levels/*.ron` discovery)
    #[arg(long)]
    level: Option<PathBuf>,

    /// Directory for crash-resilient `.sag_state` `EmbeddedWalPersistence`
    #[arg(long)]
    state_dir: Option<PathBuf>,

    /// Maximum concurrent client sessions (`standard` mode)
    #[arg(long, default_value_t = 64)]
    max_clients: u16,

    /// Fixed simulation tick frequency in Hz
    #[arg(long, default_value_t = 60)]
    tick_hz: u16,

    /// Deterministic tick limit (`0` = run continuously; `> 0` = run exact tick count and exit)
    #[arg(long, default_value_t = 0)]
    ticks: u64,

    /// Deterministic world seed
    #[arg(long, default_value_t = 2026)]
    seed: u64,

    /// Emit structured JSON summary on exit
    #[arg(long, default_value_t = false)]
    metrics_json: bool,
}

#[derive(Serialize)]
struct ServerExitMetrics {
    status: &'static str,
    topology: String,
    transport: String,
    bound_addr: String,
    ticks_executed: u64,
    elapsed_ms: f64,
    entity_count: usize,
    authority_epoch: u64,
    schema_hash: String,
    config_bake_hash: String,
    state_hash_prefix: String,
    downstream_kbps: f32,
}

fn load_project_world_and_hashes(
    project_opt: Option<&Path>,
    explicit_level: Option<&Path>,
) -> Result<(World, u64, u64), String> {
    #[derive(serde::Deserialize)]
    struct ServerProjectManifest {
        #[serde(default)]
        start_level: String,
    }

    let mut world = World::new();
    let mut loaded_level = false;

    if let Some(lvl_path) = explicit_level {
        world = load_level_ron(lvl_path).map_err(|e| format!("failed to load level: {e}"))?;
        loaded_level = true;
    } else if let Some(proj) = project_opt {
        let proj_ron = proj.join("project.sag.ron");
        if proj_ron.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&proj_ron) {
                if let Ok(pm) = ron::de::from_str::<ServerProjectManifest>(&raw) {
                    if !pm.start_level.is_empty() {
                        let start_lvl = proj.join(&pm.start_level);
                        if start_lvl.is_file() {
                            world = load_level_ron(&start_lvl).map_err(|e| {
                                format!("failed to load {}: {e}", start_lvl.display())
                            })?;
                            loaded_level = true;
                        }
                    }
                }
            }
        }
        if !loaded_level {
            for rel in ["world/levels", "levels"] {
                let levels_dir = proj.join(rel);
                if levels_dir.is_dir() {
                    let mut candidates: Vec<PathBuf> = std::fs::read_dir(&levels_dir)
                        .map_err(|e| e.to_string())?
                        .filter_map(|e| e.ok().map(|d| d.path()))
                        .filter(|p| p.extension().is_some_and(|ext| ext == "ron"))
                        .collect();
                    candidates.sort();
                    if let Some(first_lvl) = candidates.first() {
                        world = load_level_ron(first_lvl)
                            .map_err(|e| format!("failed to load {}: {e}", first_lvl.display()))?;
                        loaded_level = true;
                        break;
                    }
                }
            }
        }
    }

    if !loaded_level {
        world.rebuild_physics();
    } else {
        world.rebuild_physics();
        world.sync_hierarchy();
    }

    // Resolve `BakedConfigTable` hash (preferring cooked `configs.sagcfg` if present, else `configs/`)
    let mut config_bake_hash = BakedConfigTable::new().bake_hash();
    if let Some(proj) = project_opt {
        let cooked_cfg = proj.join("configs.sagcfg");
        let dist_cfg = proj.join("dist").join("configs.sagcfg");
        if cooked_cfg.is_file() {
            if let Ok(bytes) = std::fs::read(&cooked_cfg) {
                if let Ok(tbl) = BakedConfigTable::from_rodata_bytes(&bytes) {
                    config_bake_hash = tbl.bake_hash();
                }
            }
        } else if dist_cfg.is_file() {
            if let Ok(bytes) = std::fs::read(&dist_cfg) {
                if let Ok(tbl) = BakedConfigTable::from_rodata_bytes(&bytes) {
                    config_bake_hash = tbl.bake_hash();
                }
            }
        } else {
            let cfg_dir = proj.join("configs");
            if cfg_dir.is_dir() {
                let mut store = ConfigStore::new(&cfg_dir);
                if store.load_dir().is_ok() {
                    config_bake_hash = store.canonical_bake_hash();
                }
            }
        }
    }

    let schema_hash = SchemaRegistry::with_core_schemas().registry_hash();
    Ok((world, schema_hash, config_bake_hash))
}

fn build_transport(
    kind: TransportKindArg,
    bind: SocketAddr,
    is_mesh_worker: bool,
    node_id: u16,
    gateway_addr: SocketAddr,
    seed: u64,
) -> Result<(Box<dyn NetTransport>, String), String> {
    match kind {
        TransportKindArg::Quic => {
            if is_mesh_worker {
                let peer = worker_peer_id(node_id);
                let cli = QuicNetTransport::connect_client(peer, gateway_addr, None)
                    .map_err(|e| format!("QUIC mesh worker connect failed: {e}"))?;
                let addr = cli.bound_addr().to_string();
                Ok((Box::new(cli), addr))
            } else {
                let cert = QuicDevCertificate::generate_self_signed("localhost")
                    .map_err(|e| e.to_string())?;
                let srv = QuicNetTransport::bind_server(bind, cert)
                    .map_err(|e| format!("QUIC bind_server({bind}) failed: {e}"))?;
                let addr = srv.bound_addr().to_string();
                Ok((Box::new(srv), addr))
            }
        }
        TransportKindArg::Udp => {
            let domain = if is_mesh_worker {
                "sag-net::mesh-cluster-udp"
            } else {
                "sag-net::client-udp"
            };
            let key = *blake3::hash(format!("{domain}::{seed}").as_bytes()).as_bytes();
            let local_peer = if is_mesh_worker {
                worker_peer_id(node_id)
            } else {
                PeerId::SERVER
            };
            let mut udp =
                UdpNetTransport::bind(local_peer, bind, &key).map_err(|e| e.to_string())?;
            if is_mesh_worker {
                udp.register_peer_addr(PeerId::SERVER, gateway_addr);
            }
            let addr = udp
                .local_addr()
                .map_or_else(|_| bind.to_string(), |a| a.to_string());
            Ok((Box::new(udp), addr))
        }
        TransportKindArg::Loopback => {
            let hub = LoopbackNetHub::new(None);
            let peer = if is_mesh_worker {
                worker_peer_id(node_id)
            } else {
                PeerId::SERVER
            };
            let ep = hub.create_transport(peer);
            Ok((Box::new(ep), "loopback://0".to_string()))
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = ServerCli::parse();
    let metrics_json = cli.metrics_json;
    let out = run_server(cli)?;
    if metrics_json {
        println!("{}", serde_json::to_string_pretty(&out)?);
    }
    Ok(())
}

fn run_server(cli: ServerCli) -> Result<ServerExitMetrics, Box<dyn std::error::Error>> {
    if !cli.metrics_json {
        let _ = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .with_target(false)
            .try_init();
    }

    let is_mesh = cli.mesh_worker || cli.topology == ServerTopologyArg::Mesh;
    let (world, schema_hash, config_bake_hash) =
        load_project_world_and_hashes(cli.project.as_deref(), cli.level.as_deref())?;

    let wal_opt = if let Some(ref dir) = cli.state_dir {
        Some(Arc::new(EmbeddedWalPersistence::open(dir)?))
    } else if let Some(ref proj) = cli.project {
        Some(Arc::new(EmbeddedWalPersistence::open(
            proj.join(".sag_state"),
        )?))
    } else {
        None
    };

    let (mut transport, bound_addr) = build_transport(
        cli.transport,
        cli.bind,
        is_mesh,
        cli.node_id,
        cli.gateway_addr,
        cli.seed,
    )?;

    let mut driver: Box<dyn NetTopologyDriver> = if is_mesh {
        let orch = Arc::new(RwLock::new(MeshPartitionOrchestrator::new(
            cli.total_nodes.max(1),
        )));
        let mut w = MeshWorkerDriver::new(cli.node_id, cli.total_nodes.max(1), orch);
        if let Some(wal) = wal_opt {
            w = w.with_persistence(wal);
        }
        Box::new(w)
    } else {
        let mut s = StandardServerDriver::new(
            schema_hash,
            config_bake_hash,
            cli.seed,
            cli.max_clients.max(1),
        );
        if let Some(wal) = wal_opt {
            s = s.with_persistence(wal);
        }
        Box::new(s)
    };

    let mut world_inst = WorldInstance {
        id: if is_mesh {
            WorldInstanceId::MeshNode(cli.node_id.min(255) as u8)
        } else {
            WorldInstanceId::PieServer
        },
        world,
    };

    let tick_hz = cli.tick_hz.clamp(10, 240);
    let dt = 1.0 / (tick_hz as f32);
    let step_ns = 1_000_000_000u64 / (tick_hz as u64);
    let mut clock = FixedClock::from_step_ns(step_ns);
    let pool = JobPool::global();

    if !cli.metrics_json {
        tracing::info!(
            "sag-server online | topology={} transport={:?} bind={} tick_hz={}",
            if is_mesh { "mesh-worker" } else { "standard" },
            cli.transport,
            bound_addr,
            tick_hz
        );
    }

    let start_wall = Instant::now();
    let mut last_frame = Instant::now();
    let mut executed: u64 = 0;

    loop {
        if cli.ticks > 0 {
            // Deterministic fast-tick execution when `--ticks N` is specified
            driver.ingest_stage1(&mut world_inst, transport.as_mut());
            world_inst.world.step_simulation_parallel(dt, pool);
            world_inst.world.step_kcc_pawns(dt, 22.0);
            driver.post_sim_handoffs(&mut world_inst, transport.as_mut());
            driver.replicate_stage7(&world_inst, pool, transport.as_mut());
            executed += 1;
            if executed >= cli.ticks {
                break;
            }
        } else {
            let now = Instant::now();
            let frame_ns = now.duration_since(last_frame).as_nanos() as u64;
            last_frame = now;
            let steps = clock.advance_ns_clamped(frame_ns, 4);
            if steps == 0 {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            for _ in 0..steps {
                driver.ingest_stage1(&mut world_inst, transport.as_mut());
                world_inst.world.step_simulation_parallel(dt, pool);
                world_inst.world.step_kcc_pawns(dt, 22.0);
                driver.post_sim_handoffs(&mut world_inst, transport.as_mut());
                driver.replicate_stage7(&world_inst, pool, transport.as_mut());
                executed += 1;
            }
        }
    }

    let elapsed_ms = start_wall.elapsed().as_secs_f64() * 1000.0;
    let hash = world_inst.world.state_hash_with_pool(pool);
    let hash_prefix = format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        hash[0], hash[1], hash[2], hash[3], hash[4], hash[5], hash[6], hash[7]
    );
    let tel = driver.telemetry();

    Ok(ServerExitMetrics {
        status: "ok",
        topology: if is_mesh {
            format!("mesh-worker-{}", cli.node_id)
        } else {
            "standard".into()
        },
        transport: format!("{:?}", cli.transport).to_lowercase(),
        bound_addr,
        ticks_executed: executed,
        elapsed_ms,
        entity_count: world_inst.world.entity_count(),
        authority_epoch: driver.authority_epoch([0, 0, 0]),
        schema_hash: format!("0x{schema_hash:016x}"),
        config_bake_hash: format!("0x{config_bake_hash:016x}"),
        state_hash_prefix: hash_prefix,
        downstream_kbps: tel.downstream_kbps_per_client,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_server_runs_standard_and_mesh_worker_topologies_deterministically() {
        let tmp = std::env::temp_dir().join(format!("sag_srv_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let cli_std = ServerCli::parse_from([
            "sag-server",
            "--topology",
            "standard",
            "--transport",
            "loopback",
            "--ticks",
            "15",
            "--state-dir",
            tmp.to_str().unwrap(),
            "--metrics-json",
        ]);
        let res_std = run_server(cli_std).expect("run standard server");
        assert_eq!(res_std.status, "ok");
        assert_eq!(res_std.topology, "standard");
        assert_eq!(res_std.ticks_executed, 15);

        let cli_mesh = ServerCli::parse_from([
            "sag-server",
            "--mesh-worker",
            "--node-id",
            "1",
            "--total-nodes",
            "4",
            "--transport",
            "loopback",
            "--ticks",
            "15",
            "--metrics-json",
        ]);
        let res_mesh = run_server(cli_mesh).expect("run mesh-worker server");
        assert_eq!(res_mesh.status, "ok");
        assert_eq!(res_mesh.topology, "mesh-worker-1");
        assert_eq!(res_mesh.ticks_executed, 15);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
