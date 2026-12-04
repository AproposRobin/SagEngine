//! `sag-app` — Unified Sagittarius Engine Phase 1 Application Runner (CLI / headless / shipping).
//!
//! Supports three cleanly gated execution profiles from one binary:
//! - **Dev Windowed (`--dev`, default features)**: `winit 0.30` window + `wgpu 23` Forward+ PBR
//!   renderer + `sag-director` (`egui 0.30`) Startup Project Launcher & Viewport Information Bridge
//!   + loopback `BusDaemon` + hot-reload watchers + sandboxed `wasmtime` Tier-2 plugins.
//! - **Headless / Daemon Test (`--headless`, `--daemon-test`)**: machine-speed deterministic 60 Hz
//!   simulation verification with optional `BusDaemon` IPC round-trip and JSON perf/hash output.
//! - **Stripped Shipping (`--no-default-features --features shipping-static`)**: statically linked
//!   native Tier-2 plugins (`player_dash::create_plugin()`) with zero `sag-director`, `sag-bus`,
//!   or `wasmtime` dependencies compiled in.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use sag_app::headless::{self, HeadlessConfig};
use sag_app::project_scaffold;
use tracing_subscriber::EnvFilter;

/// Sagittarius Engine Phase 1 unified runtime CLI.
#[derive(Debug, Parser)]
#[command(
    name = "sag-app",
    version,
    about = "Sagittarius Engine Phase 1 unified runtime (dev Viewport Bridge, headless verifier, and static shipping builds)"
)]
struct Cli {
    /// Path to the Sagittarius project root directory (omit in dev windowed mode to open the Project Launcher).
    #[arg(long)]
    project: Option<PathBuf>,

    /// Run headless deterministic 60 Hz simulation without opening a window.
    #[arg(long)]
    headless: bool,

    /// Boot headless engine + BusDaemon, verify arena level loads, run fixed ticks, print state hash & perf digest, exit 0.
    #[arg(long)]
    daemon_test: bool,

    /// Number of fixed simulation ticks to execute in headless or daemon-test mode (default: 120).
    #[arg(long)]
    ticks: Option<u64>,

    /// Enable developer Viewport Information Bridge & background BusDaemon in windowed mode.
    #[arg(long)]
    dev: bool,

    /// Initial viewport width in pixels (windowed mode).
    #[arg(long, default_value_t = 1280)]
    width: u32,

    /// Initial viewport height in pixels (windowed mode).
    #[arg(long, default_value_t = 720)]
    height: u32,
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn resolve_headless_project(project: Option<PathBuf>) -> PathBuf {
    project.unwrap_or_else(|| {
        project_scaffold::locate_bundled_sample()
            .unwrap_or_else(|| PathBuf::from("samples/arena_proving_ground"))
    })
}

fn main() -> ExitCode {
    init_tracing();
    let cli = Cli::parse();

    if cli.headless || cli.daemon_test {
        let project_root = resolve_headless_project(cli.project);
        let cfg = HeadlessConfig {
            project_root: &project_root,
            ticks: cli.ticks.unwrap_or(120),
            daemon_test: cli.daemon_test,
        };
        return match headless::run_headless(&cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("sag-app error: {err}");
                ExitCode::FAILURE
            }
        };
    }

    #[cfg(feature = "render")]
    {
        let dev_enabled = cli.dev || cfg!(feature = "director") || cfg!(feature = "bus");
        let win_cfg = sag_app::windowed::WindowedConfig {
            project_root: cli.project,
            width: cli.width.max(320),
            height: cli.height.max(240),
            dev_mode: dev_enabled,
        };
        match sag_app::windowed::run_windowed(win_cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("sag-app windowed error: {err}");
                ExitCode::FAILURE
            }
        }
    }

    #[cfg(not(feature = "render"))]
    {
        tracing::info!("render feature disabled; falling back to headless simulation");
        let project_root = resolve_headless_project(cli.project);
        let cfg = HeadlessConfig {
            project_root: &project_root,
            ticks: cli.ticks.unwrap_or(120),
            daemon_test: false,
        };
        match headless::run_headless(&cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("sag-app error: {err}");
                ExitCode::FAILURE
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sag_app::engine::{format_hash_hex, EngineRunner, InputFrame};
    use sag_kernel::DEFAULT_FIXED_DT;

    #[test]
    fn cli_parses_all_required_flags() {
        let parsed = Cli::try_parse_from([
            "sag-app",
            "--project",
            "samples/arena_proving_ground",
            "--headless",
            "--daemon-test",
            "--ticks",
            "120",
        ])
        .expect("CLI parse must succeed");
        assert_eq!(
            parsed.project,
            Some(PathBuf::from("samples/arena_proving_ground"))
        );
        assert!(parsed.headless);
        assert!(parsed.daemon_test);
        assert_eq!(parsed.ticks, Some(120));
    }

    #[test]
    fn cli_allows_omitting_project_for_launcher() {
        let parsed = Cli::try_parse_from(["sag-app"]).expect("CLI parse without --project");
        assert_eq!(parsed.project, None);
        assert!(!parsed.headless);
    }

    #[test]
    fn headless_simulation_is_bit_deterministic_across_runs() {
        let project = PathBuf::from("samples/arena_proving_ground");
        let mut a = EngineRunner::load(&project, false).expect("load arena run A");
        let mut b = EngineRunner::load(&project, false).expect("load arena run B");

        assert!(a.entity_count() > 0, "arena_01.ron must populate entities");
        assert_eq!(a.tick_dag().len(), 8);

        let idle = InputFrame::default();
        for _ in 0..60 {
            a.step_fixed(&idle, DEFAULT_FIXED_DT, false);
            b.step_fixed(&idle, DEFAULT_FIXED_DT, false);
        }

        assert_eq!(a.tick(), 60);
        assert_eq!(b.tick(), 60);
        assert_eq!(
            format_hash_hex(a.state_hash()),
            format_hash_hex(b.state_hash())
        );
        assert_eq!(a.last_perf().systems.len(), 7);
    }
}
