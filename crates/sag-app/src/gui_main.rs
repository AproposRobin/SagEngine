//! `Sagittarius` — Double-clickable Windows/Desktop GUI binary for Sagittarius Engine.
//!
//! Built with `windows_subsystem = "windows"` on Windows so launching `Sagittarius.exe` from
//! Explorer opens straight into the dark-studio Project Launcher without a black console window.

#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use tracing_subscriber::EnvFilter;

/// Desktop GUI entry arguments (optional — omitting `--project` opens the Startup Project Launcher).
#[derive(Debug, Parser)]
#[command(
    name = "Sagittarius",
    version,
    about = "Sagittarius Engine Desktop Studio (Startup Project Launcher + Viewport Information Bridge)"
)]
struct GuiCli {
    /// Optional path to a Sagittarius project folder to open directly.
    #[arg(long)]
    project: Option<PathBuf>,

    /// Optional positional project folder (e.g. drag-and-drop onto Sagittarius.exe).
    project_pos: Option<PathBuf>,

    /// Initial window width in pixels.
    #[arg(long, default_value_t = 1440)]
    width: u32,

    /// Initial window height in pixels.
    #[arg(long, default_value_t = 900)]
    height: u32,
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn main() -> ExitCode {
    init_tracing();
    let cli = GuiCli::parse();
    let requested_project = cli.project.or(cli.project_pos);

    #[cfg(feature = "render")]
    {
        let dev_enabled = cfg!(feature = "director") && cfg!(feature = "bus");
        let win_cfg = sag_app::windowed::WindowedConfig {
            project_root: requested_project,
            width: cli.width.max(320),
            height: cli.height.max(240),
            dev_mode: dev_enabled,
        };
        match sag_app::windowed::run_windowed(win_cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                tracing::error!(error = %err, "Sagittarius exited with fatal error");
                ExitCode::FAILURE
            }
        }
    }

    #[cfg(not(feature = "render"))]
    {
        let _ = requested_project;
        tracing::error!("Sagittarius GUI binary requires the `render` feature");
        ExitCode::FAILURE
    }
}
