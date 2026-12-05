//! Loopback-only (`127.0.0.1:0`) authenticated TCP JSON-RPC 2.0 daemon and client (`TDD-002`).
//!
//! - Enforces constant-time `session_token` authentication + `90s` renewable CLI session leases.
//! - Serves all read/perception RPCs **100% wait-free** from `InstanceRouter` (`ArcSwap<PublishedWorldView>`).
//! - Streams bounded topic-filtered NDJSON events + `5s` keepalives on `board.watch`.
//! - Persists committed IPC `world.tx` mutations via `AsyncPersistenceWorker` (`temp` + `rename` + flush on drop).

use crate::board::{
    AgentWorkState, BoardAuthor, BoardEnvelope, BoardMessage, BoardService, ComponentReqKind,
    TopicMask, WatchPollEvent,
};
use crate::connect::{
    constant_time_eq, generate_session_token, write_editor_lock, DaemonInfo, SessionLeaseRegistry,
};
use crate::protocol::{
    ActorKind, BusError, BusOp, BusRequest, BusResponse, CommandBatch, DiagnosticTarget, RpcError,
    StructuredDiagnostic,
};
use crate::published::{AsyncPersistenceWorker, BusIngestQueue, InstanceRouter, PublishedWorldView};
use crate::revisers::{parse_reviser_target, ReviserStatus};
use crate::state::ProjectRuntime;
use parking_lot::RwLock;
use sag_assets::ObjectBundleManifest;
use sag_blueprints::{ validate_blueprint_ron, CompiledBlueprint };
use sag_world::{EntityId, PieLaunchConfig, PieNetMode, PieSpawnOrigin};
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Maximum concurrent local CLI/watch TCP sessions (`TDD-002` §3 & §5).
pub const MAX_CONCURRENT_IPC_SESSIONS: usize = 16;

/// Extension hook allowing `sag-app` to plug in host-provided handlers (`"capture"`, `"plugin.build"`,
/// `"pie.launch"`, `"pie.stop"`) without adding `wgpu` or `wasmtime` dependencies to `sag-bus`.
pub type CustomRpcHandler = Arc<
    dyn Fn(&str, serde_json::Value, &mut ProjectRuntime) -> Option<Result<serde_json::Value, StructuredDiagnostic>>
        + Send
        + Sync,
>;

/// Returns `<project_root>/.sag_cache/daemon.json`.
pub fn daemon_info_path(project_dir: &Path) -> PathBuf {
    project_dir.join(".sag_cache").join("daemon.json")
}

struct SharedDaemonContext {
    session_token: String,
    project_root: PathBuf,
    daemon_file: PathBuf,
    shm_slab_rel: String,
    addr_str: String,
    runtime: Arc<RwLock<ProjectRuntime>>,
    router: InstanceRouter,
    board: BoardService,
    leases: Arc<SessionLeaseRegistry>,
    ingest_queue: BusIngestQueue,
    use_stage1_ingest: AtomicBool,
    persister: MutexPersister,
    custom_handler: Option<CustomRpcHandler>,
    active_sessions: AtomicUsize,
    shutdown: Arc<AtomicBool>,
}

struct MutexPersister(parking_lot::Mutex<Option<AsyncPersistenceWorker>>);

impl MutexPersister {
    fn enqueue_world(&self, level_path: PathBuf, world: &sag_world::World) {
        if let Some(ref w) = *self.0.lock() {
            w.enqueue_world_save(level_path, world);
        }
    }

    fn flush_and_stop(&self) {
        if let Some(mut w) = self.0.lock().take() {
            w.flush_and_stop();
        }
    }
}

/// Loopback-only authenticated TCP JSON-RPC 2.0 server serving a live [`ProjectRuntime`].
pub struct BusDaemon {
    addr: SocketAddr,
    daemon_file: PathBuf,
    ctx: Arc<SharedDaemonContext>,
    accept_thread: Option<JoinHandle<()>>,
}

impl BusDaemon {
    /// Binds `127.0.0.1:0`, writes `.sag_cache/daemon.json` & `.sag_cache/editor.lock`,
    /// publishes the initial wait-free `PublishedWorldView`, and spawns the bounded accept loop.
    pub fn start(runtime: Arc<RwLock<ProjectRuntime>>) -> Result<Self, BusError> {
        Self::start_with_handler(runtime, None)
    }

    /// Binds `127.0.0.1:0` with an optional custom RPC hook for host-provided verbs.
    pub fn start_with_handler(
        runtime: Arc<RwLock<ProjectRuntime>>,
        custom_handler: Option<CustomRpcHandler>,
    ) -> Result<Self, BusError> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let addr_str = addr.to_string();

        let (project_root, shm_slab_rel, board, initial_view) = {
            let guard = runtime.read();
            let root = guard.project_root.clone();
            let shm_rel = guard.shm.relative_name().to_string();
            let board = guard.board.clone();
            let view = PublishedWorldView::from_runtime(&guard, "editor", None);
            (root, shm_rel, board, view)
        };

        let daemon_file = daemon_info_path(&project_root);
        if let Some(parent) = daemon_file.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let session_token = generate_session_token();
        let info = DaemonInfo {
            protocol_version: 2,
            addr: addr_str.clone(),
            pid: std::process::id(),
            session_token: session_token.clone(),
            project_root: project_root.display().to_string(),
            connect_open: true,
            shm_slab: Some(shm_slab_rel.clone()),
            active_leases: Vec::new(),
        };
        write_daemon_info_atomic(&daemon_file, &info)?;
        let _ = write_editor_lock(&project_root, true);

        let shutdown = Arc::new(AtomicBool::new(false));
        let ctx = Arc::new(SharedDaemonContext {
            session_token,
            project_root,
            daemon_file: daemon_file.clone(),
            shm_slab_rel,
            addr_str,
            runtime,
            router: InstanceRouter::new(initial_view),
            board,
            leases: Arc::new(SessionLeaseRegistry::default()),
            ingest_queue: BusIngestQueue::new(64),
            use_stage1_ingest: AtomicBool::new(false),
            persister: MutexPersister(parking_lot::Mutex::new(Some(AsyncPersistenceWorker::new(
                Duration::from_millis(250),
            )))),
            custom_handler,
            active_sessions: AtomicUsize::new(0),
            shutdown: Arc::clone(&shutdown),
        });

        let ctx_accept = Arc::clone(&ctx);
        let handle = thread::Builder::new()
            .name("sag-bus-ipc".to_string())
            .spawn(move || {
                let mut workers: Vec<JoinHandle<()>> = Vec::new();
                while !ctx_accept.shutdown.load(Ordering::Acquire) {
                    workers.retain(|h| !h.is_finished());
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            if ctx_accept.shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            let _ = stream.set_nonblocking(false);
                            let prev = ctx_accept.active_sessions.fetch_add(1, Ordering::AcqRel);
                            if prev >= MAX_CONCURRENT_IPC_SESSIONS {
                                ctx_accept.active_sessions.fetch_sub(1, Ordering::AcqRel);
                                reject_over_capacity(stream);
                                continue;
                            }
                            let conn_ctx = Arc::clone(&ctx_accept);
                            if let Ok(jh) = thread::Builder::new()
                                .name("sag-bus-conn".to_string())
                                .spawn(move || {
                                    handle_connection(stream, &conn_ctx);
                                    conn_ctx.active_sessions.fetch_sub(1, Ordering::AcqRel);
                                })
                            {
                                workers.push(jh);
                            } else {
                                ctx_accept.active_sessions.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(err) => {
                            if !ctx_accept.shutdown.load(Ordering::Acquire) {
                                tracing::warn!(error = %err, "sag-bus accept error");
                            }
                            break;
                        }
                    }
                }
                for jh in workers {
                    let _ = jh.join();
                }
            })?;

        tracing::info!(addr = %addr, file = %daemon_file.display(), "sag-bus v2 daemon listening");

        Ok(Self {
            addr,
            daemon_file,
            ctx,
            accept_thread: Some(handle),
        })
    }

    /// Bound loopback socket address (`127.0.0.1:<port>`).
    #[inline]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Per-session authentication bearer token written to `.sag_cache/daemon.json`.
    #[inline]
    pub fn session_token(&self) -> &str {
        &self.ctx.session_token
    }

    /// Path to `.sag_cache/daemon.json` written by this daemon.
    #[inline]
    pub fn daemon_file_path(&self) -> &Path {
        &self.daemon_file
    }

    /// Wait-free `InstanceRouter` (`ArcSwap<PublishedWorldView>`) shared with the engine tick loop.
    #[inline]
    pub fn router(&self) -> &InstanceRouter {
        &self.ctx.router
    }

    /// Session lease registry (`90s` CLI leases + `5s`/`15s` watch keepalives).
    #[inline]
    pub fn leases(&self) -> &Arc<SessionLeaseRegistry> {
        &self.ctx.leases
    }

    /// Stage-1 `BusIngest` commit queue (`<= 0.25 ms` drain).
    #[inline]
    pub fn ingest_queue(&self) -> &BusIngestQueue {
        &self.ctx.ingest_queue
    }

    /// Enables or disables routing `world.tx` through the Stage-1 `BusIngestQueue` drained by `EngineRunner`.
    pub fn set_stage1_ingest_mode(&self, enabled: bool) {
        self.ctx.use_stage1_ingest.store(enabled, Ordering::Release);
    }

    /// Publishes the latest `editor` [`PublishedWorldView`] from `runtime`.
    pub fn sync_published_editor(&self, runtime: &ProjectRuntime) {
        self.ctx.router.publish_editor(runtime);
    }

    /// Gracefully stops the IPC listener, flushes any pending level manifest saves,
    /// updates `editor.lock` (`connect_open = false`), and removes `.sag_cache/daemon.json`.
    pub fn stop(&mut self) {
        if !self.ctx.shutdown.swap(true, Ordering::AcqRel) {
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(50));
        }
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        self.ctx.persister.flush_and_stop();
        if self.ctx.project_root.is_dir() {
            let _ = write_editor_lock(&self.ctx.project_root, false);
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

fn write_daemon_info_atomic(daemon_file: &Path, info: &DaemonInfo) -> std::io::Result<()> {
    let tmp = daemon_file.with_extension("json.tmp");
    let encoded = serde_json::to_string_pretty(info).map_err(std::io::Error::other)?;
    std::fs::write(&tmp, encoded)?;
    std::fs::rename(&tmp, daemon_file)?;
    Ok(())
}

fn refresh_daemon_leases_on_disk(ctx: &SharedDaemonContext) {
    if !ctx.project_root.is_dir() {
        return;
    }
    let info = DaemonInfo {
        protocol_version: 2,
        addr: ctx.addr_str.clone(),
        pid: std::process::id(),
        session_token: ctx.session_token.clone(),
        project_root: ctx.project_root.display().to_string(),
        connect_open: true,
        shm_slab: Some(ctx.shm_slab_rel.clone()),
        active_leases: ctx.leases.active_leases(),
    };
    let _ = write_daemon_info_atomic(&ctx.daemon_file, &info);
}

fn reject_over_capacity(mut stream: TcpStream) {
    let resp = BusResponse::err(
        serde_json::Value::Null,
        RpcError {
            code: -32003,
            message: "[SAG_E003_MAX_SESSIONS] Maximum 16 concurrent local IPC sessions exceeded".to_string(),
            data: None,
        },
    );
    if let Ok(line) = serde_json::to_string(&resp) {
        let _ = writeln!(stream, "{line}");
        let _ = stream.flush();
    }
}

fn verify_request_auth(ctx: &SharedDaemonContext, req: &BusRequest) -> Result<(), RpcError> {
    let supplied = req
        .auth
        .as_deref()
        .or_else(|| req.params.get("_token").and_then(|v| v.as_str()));
    match supplied {
        Some(tok) if constant_time_eq(tok, &ctx.session_token) => {
            if let Some(agent) = req
                .agent_id
                .as_deref()
                .or_else(|| req.params.get("agent_id").and_then(|v| v.as_str()))
            {
                ctx.leases.touch_command(agent);
            }
            Ok(())
        }
        _ => {
            let diag = StructuredDiagnostic::error(
                "SAG_E002_UNAUTHORIZED",
                DiagnosticTarget::Protocol("auth".to_string()),
                "Missing or invalid session_token on JSON-RPC request",
            )
            .with_suggested_fix(
                "Read `.sag_cache/daemon.json` via `sag connect` and pass `BusRequest.auth`.",
            );
            Err(RpcError {
                code: -32002,
                message: format!("[{}] {}", diag.code, diag.message),
                data: Some(serde_json::to_value(diag).unwrap_or_default()),
            })
        }
    }
}

fn handle_connection(stream: TcpStream, ctx: &Arc<SharedDaemonContext>) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let Ok(writer_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let mut writer = writer_stream;
    let mut line = String::new();
    let mut idle_since = std::time::Instant::now();

    while !ctx.shutdown.load(Ordering::Acquire) {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                idle_since = std::time::Instant::now();
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let req = match serde_json::from_str::<BusRequest>(trimmed) {
                    Ok(r) => r,
                    Err(err) => {
                        let resp = BusResponse::err(
                            serde_json::Value::Null,
                            RpcError {
                                code: -32700,
                                message: format!("Parse error: {err}"),
                                data: None,
                            },
                        );
                        if let Ok(encoded) = serde_json::to_string(&resp) {
                            let _ = writeln!(writer, "{encoded}");
                            let _ = writer.flush();
                        }
                        continue;
                    }
                };

                if let Err(auth_err) = verify_request_auth(ctx, &req) {
                    let resp = BusResponse::err(req.id, auth_err);
                    if let Ok(encoded) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{encoded}");
                        let _ = writer.flush();
                    }
                    continue;
                }

                if req.method == "board.watch" {
                    stream_board_watch(req, &mut reader, &mut writer, ctx);
                    break;
                }

                let id = req.id.clone();
                let response = match dispatch_daemon_rpc(ctx, req) {
                    Ok(val) => BusResponse::ok(id, val),
                    Err(rpc_err) => BusResponse::err(id, rpc_err),
                };
                if let Ok(encoded) = serde_json::to_string(&response) {
                    if writeln!(writer, "{encoded}").is_err() || writer.flush().is_err() {
                        break;
                    }
                }
            }
            Err(ref e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if idle_since.elapsed() > Duration::from_secs(30) {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

fn stream_board_watch(
    req: BusRequest,
    reader: &mut BufReader<TcpStream>,
    writer: &mut TcpStream,
    ctx: &Arc<SharedDaemonContext>,
) {
    let agent_id = req
        .agent_id
        .as_deref()
        .or_else(|| req.params.get("agent_id").and_then(|v| v.as_str()))
        .unwrap_or("watch-client")
        .to_string();
    let topics_csv = req.params.get("topics").and_then(|v| v.as_str());
    let vol_filter = req
        .params
        .get("volume")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let max_events = req.params.get("max_events").and_then(|v| v.as_u64());

    let lease = ctx.leases.register_or_renew(&agent_id, true);
    refresh_daemon_leases_on_disk(ctx);
    let sub = ctx
        .board
        .subscribe(TopicMask::from_csv(topics_csv), vol_filter);

    let ack = BusResponse::ok(
        req.id,
        serde_json::json!({
            "watching": true,
            "agent_id": lease.agent_id,
            "board_head_seq": ctx.board.head_seq(),
        }),
    );
    if let Ok(encoded) = serde_json::to_string(&ack) {
        if writeln!(writer, "{encoded}").is_err() || writer.flush().is_err() {
            ctx.leases.close_watch_stream(&agent_id);
            return;
        }
    }

    let _ = reader
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(5)));
    let mut ping_buf = String::new();
    let mut delivered = 0u64;
    let mut last_keepalive = std::time::Instant::now();

    while !ctx.shutdown.load(Ordering::Acquire) {
        if let Some(limit) = max_events {
            if delivered >= limit {
                break;
            }
        }
        match sub.recv_timeout(Duration::from_millis(100)) {
            WatchPollEvent::Envelope {
                envelope,
                lagged_seq,
            } => {
                let notif = serde_json::json!({
                    "jsonrpc": "2.0",
                    "method": "board.event",
                    "params": {
                        "envelope": envelope,
                        "lagged_seq": lagged_seq,
                    }
                });
                if let Ok(line) = serde_json::to_string(&notif) {
                    if writeln!(writer, "{line}").is_err() || writer.flush().is_err() {
                        break;
                    }
                }
                ctx.leases.touch_watch_heartbeat(&agent_id);
                last_keepalive = std::time::Instant::now();
                delivered += 1;
            }
            WatchPollEvent::Keepalive => {
                // Drain any optional client heartbeat line cleanly.
                ping_buf.clear();
                match reader.read_line(&mut ping_buf) {
                    Ok(0) => break, // peer closed socket
                    Ok(_) => {
                        ctx.leases.touch_watch_heartbeat(&agent_id);
                    }
                    Err(ref e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut => {}
                    Err(_) => break,
                }
                if last_keepalive.elapsed() >= Duration::from_secs(5) {
                    let ka = serde_json::json!({
                        "jsonrpc": "2.0",
                        "method": "board.keepalive",
                        "params": { "board_head_seq": ctx.board.head_seq() }
                    });
                    if let Ok(line) = serde_json::to_string(&ka) {
                        if writeln!(writer, "{line}").is_err() || writer.flush().is_err() {
                            break;
                        }
                    }
                    ctx.leases.touch_watch_heartbeat(&agent_id);
                    last_keepalive = std::time::Instant::now();
                }
            }
            WatchPollEvent::Closed => break,
        }
    }

    ctx.leases.close_watch_stream(&agent_id);
    refresh_daemon_leases_on_disk(ctx);
}

fn resolve_instance_param<'a>(req_instance: Option<&'a str>, params: &'a serde_json::Value) -> Option<&'a str> {
    req_instance.or_else(|| params.get("instance").and_then(|v| v.as_str()))
}

fn ensure_editor_mutation_target(instance: Option<&str>) -> Result<(), RpcError> {
    if let Some(inst) = instance.map(str::trim).filter(|s| !s.is_empty()) {
        if inst != "editor" && inst != "EditorAuthored" {
            return Err(diag_to_rpc_error(
                StructuredDiagnostic::error(
                    "SAG_E029_PIE_MUTATION_FORBIDDEN",
                    DiagnosticTarget::Protocol(inst.to_string()),
                    format!(
                        "Authoring mutations cannot target transient PIE/Mesh world '{inst}'; mutations must target 'editor'"
                    ),
                )
                .with_suggested_fix("Omit `--instance` or pass `--instance editor` for write commands."),
            ));
        }
    }
    Ok(())
}

fn dispatch_daemon_rpc(
    ctx: &Arc<SharedDaemonContext>,
    req: BusRequest,
) -> Result<serde_json::Value, RpcError> {
    let instance = resolve_instance_param(req.instance.as_deref(), &req.params).map(str::to_string);
    let method = req.method.as_str();
    let params = req.params;

    match method {
        // -----------------------------------------------------------------
        // 100% Wait-Free Read & Board RPCs (0.00 ms ProjectRuntime lock!)
        // -----------------------------------------------------------------
        "connect" => {
            let agent = req
                .agent_id
                .as_deref()
                .or_else(|| params.get("agent_id").and_then(|v| v.as_str()))
                .or_else(|| params.get("agent").and_then(|v| v.as_str()))
                .unwrap_or("cli-agent");
            let lease = ctx.leases.register_or_renew(agent, false);
            refresh_daemon_leases_on_disk(ctx);
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            Ok(serde_json::json!({
                "connected": true,
                "protocol_version": 2,
                "agent_id": lease.agent_id,
                "lease_expires_utc": lease.lease_expires_utc,
                "world_rev": view.world_rev,
                "board_head_seq": ctx.board.head_seq(),
                "unread_board_count": ctx.board.unread_count(),
                "active_instances": ctx.router.active_instance_ids(),
            }))
        }

        "discover" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            Ok(view.discover_json())
        }

        "schema" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            let kind = params
                .get("kind")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing required string field 'kind'"))?;
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            view.schema_json(kind, name).map_err(diag_to_rpc_error)
        }

        "archetype.list" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            Ok(view.list_archetypes_json())
        }

        "archetype.inspect" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            let id = params
                .get("id")
                .or_else(|| params.get("archetype_id"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing string 'id'"))?;
            view.inspect_archetype_json(id).map_err(diag_to_rpc_error)
        }

        "world.query" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            let volume = params.get("volume").and_then(|v| v.as_str());
            let cell = parse_cell3_opt(params.get("cell"));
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
            let cursor = params.get("cursor").and_then(|v| v.as_str());
            Ok(view.query_world_ext(volume, cell, budget, include_components, cursor))
        }

        "probe" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            let kind = params
                .get("kind")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| invalid_params("missing required string field 'kind'"))?;
            let inner = params.get("params").cloned().unwrap_or(params);
            view.run_probe(&kind, inner).map_err(diag_to_rpc_error)
        }

        "blueprint.check" | "blueprint.compile" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            dispatch_blueprint_check_or_compile(&view.project_root, method, &params)
        }

        "reviser.list" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            let open_only = params
                .get("open_only")
                .or_else(|| params.get("open"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let tickets: Vec<_> = view
                .revisers
                .values()
                .filter(|r| !open_only || r.status.is_open())
                .collect();
            Ok(serde_json::json!({
                "count": tickets.len(),
                "revisers": tickets,
            }))
        }

        "ledger.list" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            Ok(serde_json::json!({
                "count": view.ledger.len(),
                "entries": *view.ledger,
            }))
        }

        "status" => {
            let view = ctx.router.load(instance.as_deref()).map_err(diag_to_rpc_error)?;
            let active_instances = ctx.router.active_instance_ids();
            let active_leases = ctx.leases.active_leases();
            Ok(view.status_json(ctx.board.head_seq(), &active_instances, &active_leases))
        }

        "board.list" => dispatch_board_list(&ctx.board, &params),
        "board.post" => dispatch_board_post(&ctx.board, &params),
        "board.ack" => dispatch_board_ack(&ctx.board, &params),

        "pie.status" => Ok(serde_json::json!({
            "active_instances": ctx.router.active_instance_ids(),
            "pie_running": ctx.router.active_instance_ids().iter().any(|i| i.starts_with("pie-")),
        })),

        // -----------------------------------------------------------------
        // Mutating / Verification RPCs (publish view + async atomic save!)
        // -----------------------------------------------------------------
        _ => {
            ensure_editor_mutation_target(instance.as_deref())?;

            if method == "world.tx" && ctx.use_stage1_ingest.load(Ordering::Acquire) {
                let batch: CommandBatch = serde_json::from_value(params)
                    .map_err(|e| invalid_params(&format!("invalid CommandBatch payload: {e}")))?;
                return match ctx
                    .ingest_queue
                    .submit_and_wait(batch, Duration::from_secs(5))
                {
                    Ok(rep) => {
                        let view = ctx.router.load(Some("editor")).map_err(diag_to_rpc_error)?;
                        if view.project_root.is_dir() && !view.start_level.is_empty() {
                            let level_path = view.project_root.join(&view.start_level);
                            ctx.persister.enqueue_world(level_path, &view.world);
                        }
                        Ok(serde_json::to_value(rep).unwrap_or_default())
                    }
                    Err(diags) => Err(diags_to_rpc_error(diags)),
                };
            }

            let mut guard = ctx.runtime.write();
            let prev_rev = guard.world_rev;
            let res = dispatch_rpc(&mut guard, method, params, ctx.custom_handler.as_ref());
            if res.is_ok() && guard.world_rev != prev_rev {
                ctx.router.publish_editor(&guard);
                if guard.project_root.is_dir() {
                    let level_path = guard.project_root.join(&guard.start_level);
                    ctx.persister.enqueue_world(level_path, &guard.world);
                }
            }
            res
        }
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
    let instance = params.get("instance").and_then(|v| v.as_str());

    match method {
        "connect" => Ok(serde_json::json!({
            "connected": true,
            "mode": "offline",
            "protocol_version": 2,
            "world_rev": runtime.world_rev,
            "board_head_seq": runtime.board.head_seq(),
            "unread_board_count": runtime.board.unread_count(),
            "active_instances": ["editor"],
        })),

        "discover" => Ok(runtime.discover_json()),

        "schema" => {
            let kind = params
                .get("kind")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing required string field 'kind'"))?;
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            runtime.schema_json(kind, name).map_err(diag_to_rpc_error)
        }

        "archetype.list" => Ok(runtime.list_archetypes_json()),

        "archetype.inspect" => {
            let id = params
                .get("id")
                .or_else(|| params.get("archetype_id"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing string 'id'"))?;
            runtime.inspect_archetype_json(id).map_err(diag_to_rpc_error)
        }

        "archetype.upsert" => {
            ensure_editor_mutation_target(instance)?;
            let manifest: ObjectBundleManifest = if let Some(ron_src) =
                params.get("ron_source").and_then(|v| v.as_str())
            {
                ObjectBundleManifest::from_ron_str(ron_src)
                    .map_err(|e| invalid_params(&format!("invalid ObjectArchetypeManifest RON: {e}")))?
            } else if let Some(m_val) = params.get("manifest") {
                serde_json::from_value(m_val.clone())
                    .map_err(|e| invalid_params(&format!("invalid ObjectArchetypeManifest JSON: {e}")))?
            } else {
                serde_json::from_value(params)
                    .map_err(|e| invalid_params(&format!("invalid archetype.upsert payload: {e}")))?
            };
            let arch_id = manifest.archetype_id.clone();
            let batch = CommandBatch {
                actor: ActorKind::ExternalAgent("cli".to_string()),
                reason: format!("Upsert ObjectArchetype '{arch_id}'"),
                ops: vec![BusOp::UpsertArchetype {
                    manifest: Box::new(manifest),
                }],
                ..CommandBatch::default()
            };
            match runtime.execute_batch(batch) {
                Ok(rep) => Ok(serde_json::json!({
                    "upserted": true,
                    "archetype_id": arch_id,
                    "batch_id": rep.batch_id,
                    "world_rev": rep.world_rev,
                })),
                Err(diags) => Err(diags_to_rpc_error(diags)),
            }
        }

        "archetype.delete" => {
            ensure_editor_mutation_target(instance)?;
            let id = params
                .get("id")
                .or_else(|| params.get("archetype_id"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing string 'id'"))?
                .to_string();
            let cascade = params
                .get("cascade_instances")
                .or_else(|| params.get("cascade"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let batch = CommandBatch {
                actor: ActorKind::ExternalAgent("cli".to_string()),
                reason: format!("Delete ObjectArchetype '{id}'"),
                ops: vec![BusOp::DeleteArchetype {
                    archetype_id: id.clone(),
                    cascade_instances: cascade,
                }],
                ..CommandBatch::default()
            };
            match runtime.execute_batch(batch) {
                Ok(rep) => Ok(serde_json::json!({
                    "deleted": true,
                    "archetype_id": id,
                    "batch_id": rep.batch_id,
                })),
                Err(diags) => Err(diags_to_rpc_error(diags)),
            }
        }

        "world.query" => {
            let volume = params.get("volume").and_then(|v| v.as_str());
            let cell = parse_cell3_opt(params.get("cell"));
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
            let cursor = params.get("cursor").and_then(|v| v.as_str());
            Ok(runtime.query_world_ext(volume, cell, budget, include_components, cursor))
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

        "blueprint.check" | "blueprint.compile" => {
            dispatch_blueprint_check_or_compile(&runtime.project_root, method, &params)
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

        "status" => {
            let mut v = runtime.status_json();
            v["board_head_seq"] = serde_json::json!(runtime.board.head_seq());
            v["active_instances"] = serde_json::json!(["editor"]);
            Ok(v)
        }

        "board.list" => dispatch_board_list(&runtime.board, &params),
        "board.post" => dispatch_board_post(&runtime.board, &params),
        "board.ack" => dispatch_board_ack(&runtime.board, &params),

        "world.tx" => {
            ensure_editor_mutation_target(instance)?;
            let batch: CommandBatch = serde_json::from_value(params)
                .map_err(|e| invalid_params(&format!("invalid CommandBatch payload: {e}")))?;
            match runtime.execute_batch(batch) {
                Ok(report) => Ok(serde_json::to_value(report).unwrap_or_default()),
                Err(diags) => Err(diags_to_rpc_error(diags)),
            }
        }

        "reviser.add" => {
            ensure_editor_mutation_target(instance)?;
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
                Err(diags) => Err(diags_to_rpc_error(diags)),
            }
        }

        "reviser.resolve" => {
            ensure_editor_mutation_target(instance)?;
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
                Err(diags) => Err(diags_to_rpc_error(diags)),
            }
        }

        "reviser.delete" => {
            ensure_editor_mutation_target(instance)?;
            let id = params
                .get("id")
                .or_else(|| params.get("reviser_id"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing string 'id'"))?;
            runtime.delete_reviser(id).map_err(diag_to_rpc_error)?;
            Ok(serde_json::json!({ "deleted": true, "reviser_id": id }))
        }

        "ledger.acknowledge" | "ledger.ack" => {
            ensure_editor_mutation_target(instance)?;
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
            ensure_editor_mutation_target(instance)?;
            let batch_id = params
                .get("batch_id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| invalid_params("missing u64 'batch_id'"))?;
            runtime.revert_batch(batch_id).map_err(diag_to_rpc_error)?;
            Ok(serde_json::json!({ "reverted": true, "batch_id": batch_id, "world_rev": runtime.world_rev }))
        }

        "entity.lock" => {
            ensure_editor_mutation_target(instance)?;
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

        "pie.verify" => {
            let ticks = params.get("ticks").and_then(|v| v.as_u64()).unwrap_or(300) as u32;
            let players = params.get("players").and_then(|v| v.as_u64()).unwrap_or(1) as u8;
            let from_here = params
                .get("from_here")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let cfg = PieLaunchConfig {
                player_count: players.clamp(1, 4),
                net_mode: PieNetMode::Standalone,
                spawn_origin: if from_here {
                    PieSpawnOrigin::CameraHere
                } else {
                    PieSpawnOrigin::PlayerStart
                },
                camera_here_pose: None,
                ..PieLaunchConfig::default()
            };
            Ok(runtime.pie_verify_json(cfg, ticks))
        }

        "pie.status" => Ok(serde_json::json!({
            "active_instances": ["editor"],
            "pie_running": false,
        })),

        "net.verify" => {
            let clients = params.get("clients").and_then(|v| v.as_u64()).unwrap_or(4) as u16;
            let topology = params
                .get("topology")
                .and_then(|v| v.as_str())
                .unwrap_or("standard")
                .to_string();
            let nodes = params.get("nodes").and_then(|v| v.as_u64()).unwrap_or(1) as u16;
            let ticks = params.get("ticks").and_then(|v| v.as_u64()).unwrap_or(120) as u32;
            let rtt_ms = params.get("rtt_ms").and_then(|v| v.as_u64()).unwrap_or(40) as u32;
            let jitter_ms = params.get("jitter_ms").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let loss = params.get("loss").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let reorder = params.get("reorder").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let verify_possession_handoffs = params
                .get("verify_possession_handoffs")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let verify_cell_handoffs = params
                .get("verify_cell_handoffs")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let verify_hot_split = params
                .get("verify_hot_split")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let seed = params.get("seed").and_then(|v| v.as_u64()).unwrap_or(2026);

            let req = crate::state::NetVerifyRequestParams {
                topology,
                clients,
                nodes,
                ticks,
                rtt_ms,
                jitter_ms,
                loss,
                reorder,
                verify_possession_handoffs,
                verify_cell_handoffs,
                verify_hot_split,
                seed,
            };
            Ok(runtime.net_verify_full_json(&req))
        }

        other => {
            if let Some(handler) = custom_handler {
                if let Some(result) = handler(other, params.clone(), runtime) {
                    return result.map_err(diag_to_rpc_error);
                }
            }
            if other == "pie.launch" || other == "pie.stop" {
                return Ok(serde_json::json!({
                    "method": other,
                    "accepted": true,
                    "note": "No live GUI window attached; use `sag pie verify` for headless CoW PIE simulation.",
                }));
            }
            Err(RpcError {
                code: -32601,
                message: format!("Method not found: '{other}'"),
                data: None,
            })
        }
    }
}

fn dispatch_blueprint_check_or_compile(
    project_root: &Path,
    method: &str,
    params: &serde_json::Value,
) -> Result<serde_json::Value, RpcError> {
    let raw = if let Some(src) = params.get("source").and_then(|v| v.as_str()) {
        src.to_string()
    } else if let Some(path_str) = params.get("path").and_then(|v| v.as_str()) {
        let p = Path::new(path_str);
        let resolved = if p.is_absolute() {
            p.to_path_buf()
        } else {
            project_root.join(p)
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
                out["state_count"] = serde_json::json!(compiled.states.len());
            }
            Ok(out)
        }
        Err(diagnostics) => Ok(serde_json::json!({
            "valid": false,
            "diagnostics": diagnostics,
        })),
    }
}

fn dispatch_board_list(
    board: &BoardService,
    params: &serde_json::Value,
) -> Result<serde_json::Value, RpcError> {
    let since = params.get("since").and_then(|v| v.as_u64());
    let unacked = params
        .get("unacked")
        .or_else(|| params.get("unacked_only"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let limit = params.get("limit").and_then(|v| v.as_u64()).unwrap_or(100) as usize;
    let entries = board.list(since, unacked, limit);
    Ok(serde_json::json!({
        "head_seq": board.head_seq(),
        "unread_count": board.unread_count(),
        "count": entries.len(),
        "entries": entries,
    }))
}

fn dispatch_board_post(
    board: &BoardService,
    params: &serde_json::Value,
) -> Result<serde_json::Value, RpcError> {
    let author = if let Some(a) = params.get("author") {
        if let Some(s) = a.as_str() {
            if s.eq_ignore_ascii_case("human") {
                BoardAuthor::Human
            } else if s.eq_ignore_ascii_case("system") {
                BoardAuthor::EngineSystem
            } else {
                BoardAuthor::CliAgent(s.to_string())
            }
        } else {
            serde_json::from_value(a.clone()).unwrap_or(BoardAuthor::CliAgent("cli".to_string()))
        }
    } else if let Some(agent_id) = params.get("agent_id").and_then(|v| v.as_str()) {
        BoardAuthor::CliAgent(agent_id.to_string())
    } else {
        BoardAuthor::CliAgent("cli".to_string())
    };

    let payload: BoardMessage = if let Some(msg_val) = params.get("payload") {
        serde_json::from_value(msg_val.clone())
            .map_err(|e| invalid_params(&format!("invalid BoardMessage payload: {e}")))?
    } else {
        let msg_type = params
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("AgentStatus");
        match msg_type {
            "LevelBlockoutPrompt" | "prompt" => BoardMessage::LevelBlockoutPrompt {
                level_id: params
                    .get("level_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("arena_01")
                    .to_string(),
                prompt_markdown: params
                    .get("message")
                    .or_else(|| params.get("prompt_markdown"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                target_game_mode: params
                    .get("target_game_mode")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                volume_ids: params
                    .get("volume_ids")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default(),
                ref_images: Vec::new(),
            },
            "ObjectComponentRequest" | "component_request" => {
                BoardMessage::ObjectComponentRequest {
                    archetype_id: params
                        .get("archetype_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown")
                        .to_string(),
                    request_kind: ComponentReqKind::AddComponent,
                    component_name: params
                        .get("component_name")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    slot_name: params
                        .get("slot_name")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    description: params
                        .get("message")
                        .or_else(|| params.get("description"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    affected_instance_count: 0,
                }
            }
            _ => {
                let state = match params
                    .get("state")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Thinking")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "editing" => AgentWorkState::Editing,
                    "building" => AgentWorkState::Building,
                    "verifying" => AgentWorkState::Verifying,
                    "blocked" => AgentWorkState::Blocked,
                    "idle" => AgentWorkState::Idle,
                    _ => AgentWorkState::Thinking,
                };
                BoardMessage::AgentStatus {
                    agent_id: params
                        .get("agent_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("cli")
                        .to_string(),
                    state,
                    active_seq: params.get("active_seq").and_then(|v| v.as_u64()),
                    summary: params
                        .get("summary")
                        .or_else(|| params.get("message"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                }
            }
        }
    };

    let env: BoardEnvelope = board.append(author, payload).map_err(|e| RpcError {
        code: -32004,
        message: e,
        data: None,
    })?;
    Ok(serde_json::to_value(env).unwrap_or_default())
}

fn dispatch_board_ack(
    board: &BoardService,
    params: &serde_json::Value,
) -> Result<serde_json::Value, RpcError> {
    let seqs: Vec<u64> = params
        .get("target_seqs")
        .or_else(|| params.get("seqs"))
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_u64()).collect())
        .unwrap_or_default();
    if seqs.is_empty() {
        return Err(invalid_params("expected non-empty u64 array 'target_seqs'"));
    }
    let note = params
        .get("note")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let author = if let Some(agent_id) = params.get("agent_id").and_then(|v| v.as_str()) {
        BoardAuthor::CliAgent(agent_id.to_string())
    } else {
        BoardAuthor::Human
    };
    let env = board.ack(author, seqs, note).map_err(|e| RpcError {
        code: -32004,
        message: e,
        data: None,
    })?;
    Ok(serde_json::to_value(env).unwrap_or_default())
}

fn parse_cell3_opt(val: Option<&serde_json::Value>) -> Option<[i32; 3]> {
    let v = val?;
    if let Some(arr) = v.as_array() {
        if arr.len() == 3 {
            return Some([
                arr[0].as_i64()? as i32,
                arr[1].as_i64()? as i32,
                arr[2].as_i64()? as i32,
            ]);
        }
    }
    if let Some(s) = v.as_str() {
        let parts: Vec<&str> = s.split(',').collect();
        if parts.len() == 3 {
            return Some([
                parts[0].trim().parse::<i32>().ok()?,
                parts[1].trim().parse::<i32>().ok()?,
                parts[2].trim().parse::<i32>().ok()?,
            ]);
        }
    }
    None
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

fn diags_to_rpc_error(diags: Vec<StructuredDiagnostic>) -> RpcError {
    RpcError {
        code: -32010,
        message: diags
            .first()
            .map(|d| format!("[{}] {}", d.code, d.message))
            .unwrap_or_else(|| "CommandBatch failed".to_string()),
        data: Some(serde_json::to_value(diags).unwrap_or_default()),
    }
}

/// Synchronous TCP JSON-RPC 2.0 client connecting to a running [`BusDaemon`].
pub struct BusClient {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    session_token: Option<String>,
    agent_id: Option<String>,
    default_instance: Option<String>,
    next_id: AtomicU64,
}

impl BusClient {
    /// Connects directly to a loopback daemon address (`127.0.0.1:PORT`) without a bearer token.
    pub fn connect(addr: &str) -> Result<Self, BusError> {
        Self::connect_with_token(addr, None)
    }

    /// Connects directly to a loopback daemon address (`127.0.0.1:PORT`) with `session_token`.
    pub fn connect_with_token(addr: &str, session_token: Option<String>) -> Result<Self, BusError> {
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
            session_token,
            agent_id: None,
            default_instance: None,
            next_id: AtomicU64::new(1),
        })
    }

    /// Reads `<project_dir>/.sag_cache/daemon.json` and connects with its `session_token`.
    pub fn connect_from_project(project_dir: &Path) -> Result<Self, BusError> {
        Self::connect_from_project_with_token(project_dir, None)
    }

    /// Reads `<project_dir>/.sag_cache/daemon.json` and connects using `token_override` if supplied,
    /// or `daemon.json`'s `session_token` otherwise.
    pub fn connect_from_project_with_token(
        project_dir: &Path,
        token_override: Option<String>,
    ) -> Result<Self, BusError> {
        let path = daemon_info_path(project_dir);
        let raw = std::fs::read_to_string(&path).map_err(|e| {
            BusError::DaemonUnavailable(format!("cannot read {}: {e}", path.display()))
        })?;
        let info: DaemonInfo = serde_json::from_str(&raw).map_err(|e| {
            BusError::DaemonUnavailable(format!("invalid {}: {e}", path.display()))
        })?;
        if !info.connect_open {
            return Err(BusError::DaemonUnavailable(
                "daemon.json marks connect_open = false".to_string(),
            ));
        }
        let token = token_override
            .filter(|t| !t.is_empty())
            .or_else(|| (!info.session_token.is_empty()).then_some(info.session_token));
        Self::connect_with_token(&info.addr, token)
    }

    pub fn set_session_token(&mut self, token: Option<String>) {
        self.session_token = token;
    }

    pub fn set_agent_id(&mut self, agent_id: impl Into<String>) {
        self.agent_id = Some(agent_id.into());
    }

    pub fn set_default_instance(&mut self, instance: Option<String>) {
        self.default_instance = instance;
    }

    /// Sends an authenticated JSON-RPC 2.0 request and awaits the matching response.
    pub fn call(
        &mut self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, BusError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = BusRequest::new(serde_json::json!(id), method, params)
            .with_auth(self.session_token.clone())
            .with_instance(self.default_instance.clone())
            .with_agent(self.agent_id.clone());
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

    /// Opens a persistent `board.watch` NDJSON subscription stream on this TCP connection.
    pub fn watch_board(
        mut self,
        topics: Option<&str>,
        volume: Option<&str>,
        max_events: Option<u64>,
        mut on_event: impl FnMut(&serde_json::Value) -> bool,
    ) -> Result<(), BusError> {
        let _ = self.reader.get_ref().set_read_timeout(Some(Duration::from_secs(20)));
        let params = serde_json::json!({
            "topics": topics,
            "volume": volume,
            "max_events": max_events,
            "agent_id": self.agent_id,
        });
        let _handshake = self.call("board.watch", params)?;

        let mut line = String::new();
        loop {
            line.clear();
            let n = self.reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(trimmed)?;
            if val.get("method").and_then(|m| m.as_str()) == Some("board.keepalive") {
                let _ = writeln!(self.writer, "{{\"ping\":true}}");
                let _ = self.writer.flush();
                continue;
            }
            if !on_event(&val) {
                break;
            }
        }
        Ok(())
    }
}
