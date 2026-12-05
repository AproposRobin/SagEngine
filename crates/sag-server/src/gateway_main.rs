//! `sag-gateway` — Persistent Server-Mesh Edge Router & Decoupled `MeshReplicationGraph`
//! Fan-Out Binary (`TDD-006` §2, §4, §5).
//!
//! Terminates external QUIC / Encrypted-UDP client sessions (`0` socket reconnects across server
//! borders!) and routes client `InputBundle`s + fenced `MeshReplicationGraph` AOI snapshots across
//! `1..M` `sag-server --mesh-worker` nodes with `0 MB` GUI/GPU/Audio dependencies.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use parking_lot::RwLock;
use sag_config::{BakedConfigTable, ConfigStore};
use sag_kernel::{FixedClock, JobPool};
use sag_net::{
    LoopbackNetHub, NetTransport, PeerId, QuicDevCertificate, QuicNetTransport, UdpNetTransport,
};
use sag_net_mesh::{MeshGatewayRouter, MeshPartitionOrchestrator};
use sag_world::SchemaRegistry;
use serde::Serialize;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum GatewayTransportArg {
    Quic,
    Udp,
    Loopback,
}

#[derive(Parser, Debug)]
#[command(
    name = "sag-gateway",
    version,
    about = "Sagittarius Engine Server-Mesh Edge Router & Replication Graph Gateway"
)]
struct GatewayCli {
    /// External client-facing bind address
    #[arg(long, default_value = "127.0.0.1:7777")]
    bind: SocketAddr,

    /// Internal mesh-worker cluster bind address
    #[arg(long, default_value = "127.0.0.1:7790")]
    worker_bind: SocketAddr,

    /// Wire transport backend (`quic`, `udp`, or `loopback`)
    #[arg(long, value_enum, default_value_t = GatewayTransportArg::Quic)]
    transport: GatewayTransportArg,

    /// Optional project root directory (or packaged `dist/` directory) to sync `configs.sagcfg` hash
    #[arg(long)]
    project: Option<PathBuf>,

    /// Number of mesh worker nodes managed by this gateway
    #[arg(long, default_value_t = 4)]
    total_nodes: u16,

    /// Maximum concurrent persistent client sessions
    #[arg(long, default_value_t = 1024)]
    max_clients: u16,

    /// Gateway fan-out cadence in Hz
    #[arg(long, default_value_t = 60)]
    tick_hz: u16,

    /// Deterministic tick limit (`0` = run continuously; `> 0` = run exact ticks and exit)
    #[arg(long, default_value_t = 0)]
    ticks: u64,

    /// Cluster session seed
    #[arg(long, default_value_t = 2026)]
    seed: u64,

    /// Emit structured JSON summary on exit
    #[arg(long, default_value_t = false)]
    metrics_json: bool,
}

#[derive(Serialize)]
struct GatewayExitMetrics {
    status: &'static str,
    client_bind: String,
    worker_bind: String,
    ticks_executed: u64,
    elapsed_ms: f64,
    total_nodes: u16,
    connected_clients: usize,
    fenced_route_switches: u64,
    stale_epoch_ops_rejected: u64,
    avg_downstream_kbps: f32,
}

fn resolve_gateway_config_hash(project_opt: Option<&Path>) -> u64 {
    let mut config_bake_hash = BakedConfigTable::new().bake_hash();
    if let Some(proj) = project_opt {
        let cooked_cfg = proj.join("configs.sagcfg");
        let dist_cfg = proj.join("dist").join("configs.sagcfg");
        if cooked_cfg.is_file() {
            if let Ok(bytes) = std::fs::read(&cooked_cfg) {
                if let Ok(tbl) = BakedConfigTable::from_rodata_bytes(&bytes) {
                    return tbl.bake_hash();
                }
            }
        } else if dist_cfg.is_file() {
            if let Ok(bytes) = std::fs::read(&dist_cfg) {
                if let Ok(tbl) = BakedConfigTable::from_rodata_bytes(&bytes) {
                    return tbl.bake_hash();
                }
            }
        }
        let cfg_dir = proj.join("configs");
        if cfg_dir.is_dir() {
            let mut store = ConfigStore::new(&cfg_dir);
            if store.load_dir().is_ok() {
                config_bake_hash = store.canonical_bake_hash();
            }
        }
    }
    config_bake_hash
}

fn open_endpoint(
    kind: GatewayTransportArg,
    bind: SocketAddr,
    domain: &str,
    seed: u64,
) -> Result<(Box<dyn NetTransport>, String), String> {
    match kind {
        GatewayTransportArg::Quic => {
            let cert =
                QuicDevCertificate::generate_self_signed("localhost").map_err(|e| e.to_string())?;
            let ep = QuicNetTransport::bind_server(bind, cert).map_err(|e| e.to_string())?;
            let addr = ep.bound_addr().to_string();
            Ok((Box::new(ep), addr))
        }
        GatewayTransportArg::Udp => {
            let key = *blake3::hash(format!("{domain}::{seed}").as_bytes()).as_bytes();
            let ep = UdpNetTransport::bind(PeerId::SERVER, bind, &key).map_err(|e| e.to_string())?;
            let addr = ep
                .local_addr()
                .map_or_else(|_| bind.to_string(), |a| a.to_string());
            Ok((Box::new(ep), addr))
        }
        GatewayTransportArg::Loopback => {
            let hub = LoopbackNetHub::new(None);
            Ok((
                Box::new(hub.create_transport(PeerId::SERVER)),
                "loopback://gateway".to_string(),
            ))
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = GatewayCli::parse();
    let metrics_json = cli.metrics_json;
    let out = run_gateway(cli)?;
    if metrics_json {
        println!("{}", serde_json::to_string_pretty(&out)?);
    }
    Ok(())
}

fn run_gateway(cli: GatewayCli) -> Result<GatewayExitMetrics, Box<dyn std::error::Error>> {
    if !cli.metrics_json {
        let _ = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .with_target(false)
            .try_init();
    }

    let (mut client_tp, client_addr) =
        open_endpoint(cli.transport, cli.bind, "sag-net::client-udp", cli.seed)?;
    let (mut worker_tp, worker_addr) = open_endpoint(
        cli.transport,
        cli.worker_bind,
        "sag-net::mesh-cluster-udp",
        cli.seed,
    )?;

    let schema_hash = SchemaRegistry::with_core_schemas().registry_hash();
    let config_hash = resolve_gateway_config_hash(cli.project.as_deref());
    let orchestrator = Arc::new(RwLock::new(MeshPartitionOrchestrator::new(
        cli.total_nodes.max(1),
    )));
    let mut router = MeshGatewayRouter::new(
        cli.total_nodes.max(1),
        schema_hash,
        config_hash,
        cli.seed,
        cli.max_clients.max(1),
        orchestrator,
    );

    let tick_hz = cli.tick_hz.clamp(10, 240);
    let step_ns = 1_000_000_000u64 / (tick_hz as u64);
    let mut clock = FixedClock::from_step_ns(step_ns);
    let pool = JobPool::global();

    if !cli.metrics_json {
        tracing::info!(
            "sag-gateway online | client_bind={} worker_bind={} nodes={}",
            client_addr,
            worker_addr,
            cli.total_nodes
        );
    }

    let start_wall = Instant::now();
    let mut last_frame = Instant::now();
    let mut executed = 0u64;

    loop {
        if cli.ticks > 0 {
            router.step_gateway_tick(pool, client_tp.as_mut(), worker_tp.as_mut());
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
                router.step_gateway_tick(pool, client_tp.as_mut(), worker_tp.as_mut());
                executed += 1;
            }
        }
    }

    let elapsed_ms = start_wall.elapsed().as_secs_f64() * 1000.0;
    let snap = router.inspector_snapshot();

    Ok(GatewayExitMetrics {
        status: "ok",
        client_bind: client_addr,
        worker_bind: worker_addr,
        ticks_executed: executed,
        elapsed_ms,
        total_nodes: snap.total_nodes,
        connected_clients: router.connected_client_count(),
        fenced_route_switches: snap.total_fenced_handoffs,
        stale_epoch_ops_rejected: snap.rejected_stale_epoch_ops,
        avg_downstream_kbps: router.avg_downstream_kbps(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_gateway_router_steps_loopback_cleanly() {
        let cli = GatewayCli::parse_from([
            "sag-gateway",
            "--transport",
            "loopback",
            "--total-nodes",
            "4",
            "--ticks",
            "15",
            "--metrics-json",
        ]);
        let res = run_gateway(cli).expect("run gateway");
        assert_eq!(res.status, "ok");
        assert_eq!(res.total_nodes, 4);
        assert_eq!(res.ticks_executed, 15);
    }
}
