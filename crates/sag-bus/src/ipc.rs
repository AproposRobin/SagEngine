//! Loopback-only (`127.0.0.1:0`) threaded TCP JSON-RPC 2.0 daemon and client.
//!
//! Writes `<project_root>/.sag_cache/daemon.json` with `{ "addr": "127.0.0.1:PORT", "pid": PID }`
//! so `sag-cli` and external AI agents can discover and connect to the running engine automatically.

use crate::protocol::{
    ActorKind, BusError, BusOp, BusRequest, BusResponse, CommandBatch, RpcError,
    StructuredDiagnostic,
};
use crate::revisers::{parse_reviser_target, ReviserStatus};
use crate::state::ProjectRuntime;
use parking_lot::RwLock;
use sag_blueprints::validate_blueprint_ron;
use sag_world::EntityId;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Extension hook allowing `sag-app` to plug in decoupled handlers (e.g., `"capture"` via
/// `sag-render` or `"plugin.build"` via `sag-plugins`) without adding crate dependencies to `sag-bus`.
pub type CustomRpcHandler = Arc<
    dyn Fn(&str, serde_json::Value, &mut ProjectRuntime) -> Option<Result<serde_json::Value, StructuredDiagnostic>>
        + Send
        + Sync,
>;

/// Discovery metadata written to `<project_root>/.sag_cache/daemon.json`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DaemonInfo {
    pub addr: String,
    pub pid: u32,
}

/// Returns `<project_root>/.sag_cache/daemon.json`.
pub fn daemon_info_path(project_dir: &Path) -> PathBuf {
    project_dir.join(".sag_cache").join("daemon.json")
}

/// Loopback-only threaded TCP JSON-RPC 2.0 server serving a live [`ProjectRuntime`].
pub struct BusDaemon {
    addr: SocketAddr,
    daemon_file: PathBuf,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl BusDaemon {
    /// Binds `127.0.0.1:0`, writes `.sag_cache/daemon.json`, and spawns the IPC accept thread.
    pub fn start(runtime: Arc<RwLock<ProjectRuntime>>) -> Result<Self, BusError> {
        Self::start_with_handler(runtime, None)
    }

    /// Binds `127.0.0.1:0` with an optional custom RPC hook for host-provided verbs
    /// (such as offscreen vision captures or WASM plugin hot-rebuilds).
    pub fn start_with_handler(
        runtime: Arc<RwLock<ProjectRuntime>>,
        custom_handler: Option<CustomRpcHandler>,
    ) -> Result<Self, BusError> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;

        let project_root = runtime.read().project_root.clone();
        let daemon_file = daemon_info_path(&project_root);
        if let Some(parent) = daemon_file.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let info = DaemonInfo {
            addr: addr.to_string(),
            pid: std::process::id(),
        };
        std::fs::write(&daemon_file, serde_json::to_string_pretty(&info)?)?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::clone(&shutdown);
        let runtime_ref = Arc::clone(&runtime);

        let handle = thread::Builder::new()
            .name("sag-bus-ipc".to_string())
            .spawn(move || {
                while !shutdown_flag.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            if shutdown_flag.load(Ordering::Acquire) {
                                break;
                            }
                            let rt = Arc::clone(&runtime_ref);
                            let handler = custom_handler.clone();
                            let _ = thread::Builder::new()
                                .name("sag-bus-conn".to_string())
                                .spawn(move || handle_connection(stream, rt, handler));
                        }
                        Err(err) => {
                            if !shutdown_flag.load(Ordering::Acquire) {
                                tracing::warn!(error = %err, "sag-bus accept error");
                            }
                            break;
                        }
                    }
                }
            })?;

        tracing::info!(addr = %addr, file = %daemon_file.display(), "sag-bus daemon listening");

        Ok(Self {
            addr,
            daemon_file,
            shutdown,
            accept_thread: Some(handle),
        })
    }

    /// Bound loopback socket address (`127.0.0.1:<port>`).
    #[inline]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Path to `.sag_cache/daemon.json` written by this daemon.
    #[inline]
    pub fn daemon_file_path(&self) -> &Path {
        &self.daemon_file
    }

    /// Gracefully stops the IPC listener and removes `.sag_cache/daemon.json` if still owned.
    pub fn stop(&mut self) {
        if !self.shutdown.swap(true, Ordering::AcqRel) {
            // Wake blocking `TcpListener::accept()` via a loopback ping.
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(100));
        }
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        if let Ok(raw) = std::fs::read_to_string(&self.daemon_file) {
            if let Ok(info) = serde_json::from_str::<DaemonInfo>(&raw) {
                if info.addr == self.addr.to_string() {
                    let _ = std::fs::remove_file(&self.daemon_file);
                }
            }
        }
    }
}

impl Drop for BusDaemon {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle_connection(
    stream: TcpStream,
    runtime: Arc<RwLock<ProjectRuntime>>,
    custom_handler: Option<CustomRpcHandler>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let Ok(writer_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let mut writer = writer_stream;
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break, // EOF
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let response = match serde_json::from_str::<BusRequest>(trimmed) {
                    Ok(req) => {
                        let id = req.id.clone();
                        match dispatch_rpc_locked(&runtime, &req.method, req.params, custom_handler.as_ref()) {
                            Ok(val) => BusResponse::ok(id, val),
                            Err(rpc_err) => BusResponse::err(id, rpc_err),
                        }
                    }
                    Err(err) => BusResponse::err(
                        serde_json::Value::Null,
                        RpcError {
                            code: -32700,
                            message: format!("Parse error: {err}"),
                            data: None,
                        },
                    ),
                };

                if let Ok(encoded) = serde_json::to_string(&response) {
                    if writeln!(writer, "{encoded}").is_err() || writer.flush().is_err() {
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }
}

fn dispatch_rpc_locked(
    runtime: &Arc<RwLock<ProjectRuntime>>,
    method: &str,
    params: serde_json::Value,
    custom_handler: Option<&CustomRpcHandler>,
) -> Result<serde_json::Value, RpcError> {
    // Fast read-only path for stateless queries so render/playtest loops experience minimal contention.
    match method {
        "discover" | "schema" | "world.query" | "probe" | "blueprint.check" | "reviser.list"
        | "ledger.list" | "status" => {
            let guard = runtime.read();
            dispatch_read_only(&guard, method, params)
        }
        _ => {
            let mut guard = runtime.write();
            dispatch_rpc(&mut guard, method, params, custom_handler)
        }
    }
}

fn dispatch_read_only(
    runtime: &ProjectRuntime,
    method: &str,
    params: serde_json::Value,
) -> Result<serde_json::Value, RpcError> {
    match method {
        "discover" => Ok(runtime.discover_json()),

        "schema" => {
            let kind = params
                .get("kind")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing required string field 'kind'"))?;
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            runtime.schema_json(kind, name).map_err(diag_to_rpc_error)
        }

        "world.query" => {
            let volume = params.get("volume").and_then(|v| v.as_str());
            let budget = params
                .get("budget_tokens")
                .or_else(|| params.get("budget"))
                .and_then(|v| v.as_u64())
                .unwrap_or(1500) as usize;
            let include_components = params
                .get("include_components")
                .or_else(|| params.get("components"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Ok(runtime.query_world(volume, budget, include_components))
        }

        "probe" => {
            let kind = params
                .get("kind")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| invalid_params("missing required string field 'kind'"))?;
            let inner = params.get("params").cloned().unwrap_or(params);
            runtime.run_probe(&kind, inner).map_err(diag_to_rpc_error)
        }

        "blueprint.check" => {
            let raw = if let Some(src) = params.get("source").and_then(|v| v.as_str()) {
                src.to_string()
            } else if let Some(path_str) = params.get("path").and_then(|v| v.as_str()) {
                let p = Path::new(path_str);
                let resolved = if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    runtime.project_root.join(p)
                };
                std::fs::read_to_string(&resolved).map_err(|e| RpcError {
                    code: -32001,
                    message: format!("failed to read {}: {e}", resolved.display()),
                    data: None,
                })?
            } else {
                return Err(invalid_params("expected 'source' or 'path' parameter"));
            };

            match validate_blueprint_ron(&raw) {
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
            }
        }

        "reviser.list" => {
            let open_only = params
                .get("open_only")
                .or_else(|| params.get("open"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let tickets: Vec<_> = runtime
                .revisers
                .values()
                .filter(|r| !open_only || r.status.is_open())
                .collect();
            Ok(serde_json::json!({
                "count": tickets.len(),
                "revisers": tickets,
            }))
        }

        "ledger.list" => Ok(serde_json::json!({
            "count": runtime.ledger.len(),
            "entries": runtime.ledger,
        })),

        "status" => Ok(runtime.status_json()),

        _ => Err(RpcError {
            code: -32601,
            message: format!("Method not found: '{method}'"),
            data: None,
        }),
    }
}

/// Dispatches any `sag-bus` JSON-RPC method against a mutable [`ProjectRuntime`].
/// Shared between [`BusDaemon`] and offline `sag-cli` execution.
pub fn dispatch_rpc(
    runtime: &mut ProjectRuntime,
    method: &str,
    params: serde_json::Value,
    custom_handler: Option<&CustomRpcHandler>,
) -> Result<serde_json::Value, RpcError> {
    match method {
        "discover" | "schema" | "world.query" | "probe" | "blueprint.check" | "reviser.list"
        | "ledger.list" | "status" => dispatch_read_only(runtime, method, params),

        "world.tx" => {
            let batch: CommandBatch = serde_json::from_value(params)
                .map_err(|e| invalid_params(&format!("invalid CommandBatch payload: {e}")))?;
            match runtime.execute_batch(batch) {
                Ok(report) => Ok(serde_json::to_value(report).unwrap_or_default()),
                Err(diags) => Err(RpcError {
                    code: -32010,
                    message: diags
                        .first()
                        .map(|d| format!("[{}] {}", d.code, d.message))
                        .unwrap_or_else(|| "CommandBatch failed".to_string()),
                    data: Some(serde_json::to_value(diags).unwrap_or_default()),
                }),
            }
        }

        "reviser.add" => {
            let target_val = params
                .get("target")
                .ok_or_else(|| invalid_params("missing 'target'"))?;
            let target = if let Some(s) = target_val.as_str() {
                parse_reviser_target(s).map_err(|e| invalid_params(&e))?
            } else {
                serde_json::from_value(target_val.clone())
                    .map_err(|e| invalid_params(&format!("invalid target: {e}")))?
            };
            let message = params
                .get("message")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing string 'message'"))?
                .to_string();
            let author = params
                .get("author")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let allow_lock_override = params
                .get("allow_lock_override")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            let batch = CommandBatch {
                actor: ActorKind::Human,
                reason: "Create Reviser ticket".to_string(),
                ops: vec![BusOp::CreateReviser {
                    target,
                    message,
                    author,
                    allow_lock_override,
                    camera_pose: None,
                }],
                ..CommandBatch::default()
            };
            match runtime.execute_batch(batch) {
                Ok(report) => {
                    let rev_id = report.created_revisers.first().cloned();
                    let ticket = rev_id.as_deref().and_then(|id| runtime.revisers.get(id));
                    Ok(serde_json::json!({
                        "reviser_id": rev_id,
                        "ticket": ticket,
                    }))
                }
                Err(diags) => Err(RpcError {
                    code: -32010,
                    message: "Failed to create reviser".to_string(),
                    data: Some(serde_json::to_value(diags).unwrap_or_default()),
                }),
            }
        }

        "reviser.resolve" => {
            let id = params
                .get("id")
                .or_else(|| params.get("reviser_id"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing string 'id'"))?
                .to_string();
            let reply = params
                .get("reply")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let batch = CommandBatch {
                actor: ActorKind::Human,
                reason: format!("Resolve reviser {id}"),
                ops: vec![BusOp::UpdateReviserStatus {
                    reviser_id: id.clone(),
                    status: ReviserStatus::Resolved,
                    reply,
                }],
                ..CommandBatch::default()
            };
            match runtime.execute_batch(batch) {
                Ok(_) => Ok(serde_json::json!({
                    "resolved": true,
                    "ticket": runtime.revisers.get(&id),
                })),
                Err(diags) => Err(RpcError {
                    code: -32010,
                    message: diags
                        .first()
                        .map(|d| d.message.clone())
                        .unwrap_or_else(|| "Failed to resolve reviser".to_string()),
                    data: Some(serde_json::to_value(diags).unwrap_or_default()),
                }),
            }
        }

        "ledger.acknowledge" => {
            let batch_id = params
                .get("batch_id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| invalid_params("missing u64 'batch_id'"))?;
            runtime
                .acknowledge_batch(batch_id)
                .map_err(diag_to_rpc_error)?;
            Ok(serde_json::json!({ "acknowledged": true, "batch_id": batch_id }))
        }

        "ledger.revert" => {
            let batch_id = params
                .get("batch_id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| invalid_params("missing u64 'batch_id'"))?;
            runtime.revert_batch(batch_id).map_err(diag_to_rpc_error)?;
            Ok(serde_json::json!({ "reverted": true, "batch_id": batch_id, "world_rev": runtime.world_rev }))
        }

        "entity.lock" => {
            let entity_id = params
                .get("entity_id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| invalid_params("missing u64 'entity_id'"))?;
            let locked = params
                .get("locked")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let updated = runtime
                .set_entity_lock(EntityId(entity_id), locked)
                .map_err(diag_to_rpc_error)?;
            Ok(serde_json::json!({
                "entity_id": updated.raw(),
                "locked": locked,
                "world_rev": runtime.world_rev,
            }))
        }

        other => {
            if let Some(handler) = custom_handler {
                if let Some(result) = handler(other, params, runtime) {
                    return result.map_err(diag_to_rpc_error);
                }
            }
            Err(RpcError {
                code: -32601,
                message: format!("Method not found: '{other}'"),
                data: None,
            })
        }
    }
}

fn invalid_params(msg: &str) -> RpcError {
    RpcError {
        code: -32602,
        message: msg.to_string(),
        data: None,
    }
}

fn diag_to_rpc_error(diag: StructuredDiagnostic) -> RpcError {
    RpcError {
        code: -32000,
        message: format!("[{}] {}", diag.code, diag.message),
        data: Some(serde_json::to_value(diag).unwrap_or_default()),
    }
}

/// Synchronous TCP JSON-RPC 2.0 client connecting to a running [`BusDaemon`].
pub struct BusClient {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    next_id: AtomicU64,
}

impl BusClient {
    /// Connects directly to a loopback daemon address (`127.0.0.1:PORT`).
    pub fn connect(addr: &str) -> Result<Self, BusError> {
        let sock_addr: SocketAddr = addr
            .parse()
            .map_err(|e| BusError::DaemonUnavailable(format!("invalid addr '{addr}': {e}")))?;
        let stream = TcpStream::connect_timeout(&sock_addr, Duration::from_millis(500))
            .map_err(|e| BusError::DaemonUnavailable(format!("connect {addr}: {e}")))?;
        stream.set_read_timeout(Some(Duration::from_secs(30)))?;
        stream.set_write_timeout(Some(Duration::from_secs(30)))?;
        let writer = stream.try_clone()?;
        Ok(Self {
            reader: BufReader::new(stream),
            writer,
            next_id: AtomicU64::new(1),
        })
    }

    /// Reads `<project_dir>/.sag_cache/daemon.json` and connects to the running [`BusDaemon`].
    pub fn connect_from_project(project_dir: &Path) -> Result<Self, BusError> {
        let path = daemon_info_path(project_dir);
        let raw = std::fs::read_to_string(&path).map_err(|e| {
            BusError::DaemonUnavailable(format!("cannot read {}: {e}", path.display()))
        })?;
        let info: DaemonInfo = serde_json::from_str(&raw).map_err(|e| {
            BusError::DaemonUnavailable(format!("invalid {}: {e}", path.display()))
        })?;
        Self::connect(&info.addr)
    }

    /// Sends a JSON-RPC 2.0 request and awaits the matching response.
    pub fn call(
        &mut self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, BusError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = BusRequest::new(serde_json::json!(id), method, params);
        let line = serde_json::to_string(&req)?;
        writeln!(self.writer, "{line}")?;
        self.writer.flush()?;

        let mut resp_line = String::new();
        let n = self.reader.read_line(&mut resp_line)?;
        if n == 0 {
            return Err(BusError::DaemonUnavailable(
                "daemon closed connection unexpectedly".to_string(),
            ));
        }

        let resp: BusResponse = serde_json::from_str(resp_line.trim())?;
        if let Some(err) = resp.error {
            return Err(BusError::Rpc {
                code: err.code,
                message: err.message,
                data: err.data,
            });
        }
        Ok(resp.result.unwrap_or(serde_json::Value::Null))
    }
}
