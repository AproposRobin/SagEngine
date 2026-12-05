//! Headless simulation and `--daemon-test` verification harness for `sag-app`.

use std::path::Path;
use std::time::Instant;

use sag_kernel::DEFAULT_FIXED_DT;

use crate::engine::{format_hash_hex, AppError, EngineRunner, InputFrame};

/// Configuration for headless execution (`--headless` or `--daemon-test`).
#[derive(Clone, Debug)]
pub struct HeadlessConfig<'a> {
    pub project_root: &'a Path,
    pub ticks: u64,
    pub daemon_test: bool,
}

/// Runs the deterministic 60 Hz simulation headlessly, optionally booting and verifying
/// the loopback `BusDaemon` (`--daemon-test`), printing the final BLAKE3 state hash and
/// `FramePerfDigest` JSON.
pub fn run_headless(cfg: &HeadlessConfig<'_>) -> Result<(), AppError> {
    let mut engine = EngineRunner::load(cfg.project_root, cfg.daemon_test)?;

    let project_name = engine.project_name();
    let start_level = engine.start_level();
    let initial_entities = engine.entity_count();
    let initial_bodies = engine.physics_body_count();
    let active_plugins = engine.active_plugin_names();

    tracing::info!(
        project = %project_name,
        start_level = %start_level,
        entities = initial_entities,
        physics_bodies = initial_bodies,
        plugins = ?active_plugins,
        "Loaded Sagittarius project in headless mode"
    );

    if cfg.daemon_test {
        let level_path = engine.project_root().join(&start_level);
        if !level_path.is_file() {
            return Err(AppError::Message(format!(
                "daemon-test failed: start level '{}' not found at {}",
                start_level,
                level_path.display()
            )));
        }
        if initial_entities == 0 {
            return Err(AppError::Message(format!(
                "daemon-test failed: start level '{}' loaded 0 entities",
                start_level
            )));
        }
    }

    #[cfg(feature = "bus")]
    let mut daemon_verified = false;
    #[cfg(feature = "bus")]
    let (daemon_addr, daemon_token) = if cfg.daemon_test {
        let addr = engine.start_bus_daemon()?;
        let token = engine.daemon_session_token();
        let mut client = sag_bus::BusClient::connect_with_token(&addr.to_string(), token.clone())?;
        let discover = client.call("discover", serde_json::json!({}))?;
        let status = client.call("status", serde_json::json!({}))?;
        let reported_entities = status
            .get("entity_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        if reported_entities != initial_entities {
            engine.stop_bus_daemon();
            return Err(AppError::Message(format!(
                "daemon-test IPC mismatch: status reported {reported_entities} entities, expected {initial_entities}"
            )));
        }
        tracing::info!(
            addr = %addr,
            protocol_version = %discover
                .get("ver")
                .or_else(|| discover.get("protocol_version"))
                .and_then(|v| v.as_str())
                .unwrap_or("2.0.0"),
            "BusDaemon loopback JSON-RPC verified"
        );
        daemon_verified = true;
        (Some(addr), token)
    } else {
        (None, None)
    };

    let start = Instant::now();
    let input = InputFrame::default();
    let commit_every_tick = cfg.ticks <= 256;

    for _ in 0..cfg.ticks {
        let _report = engine.step_fixed(&input, DEFAULT_FIXED_DT, commit_every_tick);
    }

    let elapsed = start.elapsed();
    let elapsed_secs = elapsed.as_secs_f64().max(1e-9);
    let ticks_per_sec = (cfg.ticks as f64) / elapsed_secs;
    let state_hash_hex = format_hash_hex(engine.state_hash());
    let perf = engine.last_perf();

    #[cfg(feature = "bus")]
    if cfg.daemon_test {
        // Confirm daemon responds with the stepped tick before shutting down.
        if let Some(addr) = daemon_addr {
            let mut client =
                sag_bus::BusClient::connect_with_token(&addr.to_string(), daemon_token)?;
            let post_status = client.call("status", serde_json::json!({}))?;
            let remote_tick = post_status.get("tick").and_then(|v| v.as_u64()).unwrap_or(0);
            if remote_tick != engine.tick() {
                engine.stop_bus_daemon();
                return Err(AppError::Message(format!(
                    "daemon-test tick mismatch: IPC reported {remote_tick}, expected {}",
                    engine.tick()
                )));
            }
        }
        engine.stop_bus_daemon();
        sag_bus::remove_editor_lock_if_owned(&engine.project_root());
    }

    let summary = serde_json::json!({
        "mode": if cfg.daemon_test { "daemon-test" } else { "headless" },
        "project": project_name,
        "start_level": start_level,
        "ticks_executed": cfg.ticks,
        "final_tick": engine.tick(),
        "entity_count": engine.entity_count(),
        "physics_bodies": engine.physics_body_count(),
        "active_plugins": active_plugins,
        "elapsed_ms": (elapsed_secs * 1000.0 * 100.0).round() / 100.0,
        "ticks_per_sec": (ticks_per_sec * 10.0).round() / 10.0,
        "state_hash": state_hash_hex,
        "perf_digest": perf,
    });

    #[cfg(feature = "bus")]
    let summary = {
        let mut val = summary;
        if let Some(obj) = val.as_object_mut() {
            obj.insert(
                "daemon_verified".to_string(),
                serde_json::Value::Bool(daemon_verified),
            );
            if let Some(addr) = daemon_addr {
                obj.insert(
                    "daemon_addr".to_string(),
                    serde_json::Value::String(addr.to_string()),
                );
            }
        }
        val
    };

    println!(
        "{}",
        serde_json::to_string_pretty(&summary)
            .map_err(|e| AppError::Message(format!("failed to serialize headless summary: {e}")))?
    );

    Ok(())
}
