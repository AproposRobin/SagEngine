//! Authenticated Open-for-Connect token handshake, `90s` renewable CLI session leases,
//! and `.sag_cache/editor.lock` split-brain protection (`TDD-002` §1–§3 & §7).

#![allow(clippy::result_large_err)]

use crate::protocol::{DiagnosticTarget, StructuredDiagnostic};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default session lease TTL (`90s`) for stateless one-shot CLI coding agents (`sag connect`).
pub const SESSION_LEASE_TTL_SECS: u64 = 90;

/// Watch-stream keepalive silence ceiling (`15s` after `5s` ping cadence).
pub const WATCH_STREAM_TIMEOUT_SECS: u64 = 15;

fn default_protocol_v2() -> u32 {
    2
}

fn default_true() -> bool {
    true
}

/// Summary of an active CLI agent session lease serialized inside `.sag_cache/daemon.json` and `status`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ActiveLeaseSummary {
    pub agent_id: String,
    pub lease_expires_utc: u64,
    #[serde(default)]
    pub watch_stream: bool,
}

/// Discovery and authentication descriptor written to `<project_root>/.sag_cache/daemon.json`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DaemonInfo {
    #[serde(default = "default_protocol_v2")]
    pub protocol_version: u32,
    pub addr: String,
    pub pid: u32,
    #[serde(default)]
    pub session_token: String,
    #[serde(default)]
    pub project_root: String,
    #[serde(default = "default_true")]
    pub connect_open: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shm_slab: Option<String>,
    #[serde(default)]
    pub active_leases: Vec<ActiveLeaseSummary>,
}

/// Split-brain guard written to `<project_root>/.sag_cache/editor.lock` while `Sagittarius.exe` is open.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EditorLockInfo {
    pub pid: u32,
    #[serde(default = "default_true")]
    pub host_alive: bool,
    #[serde(default)]
    pub connect_open: bool,
    #[serde(default)]
    pub updated_utc: u64,
}

/// Returns `<project_dir>/.sag_cache/editor.lock`.
pub fn editor_lock_path(project_dir: &Path) -> PathBuf {
    project_dir.join(".sag_cache").join("editor.lock")
}

/// Writes or updates `.sag_cache/editor.lock` atomically (`temp` + `rename`).
pub fn write_editor_lock(project_dir: &Path, connect_open: bool) -> std::io::Result<PathBuf> {
    let cache_dir = project_dir.join(".sag_cache");
    std::fs::create_dir_all(&cache_dir)?;
    let path = cache_dir.join("editor.lock");
    let tmp = cache_dir.join("editor.lock.tmp");
    let info = EditorLockInfo {
        pid: std::process::id(),
        host_alive: true,
        connect_open,
        updated_utc: unix_timestamp_secs(),
    };
    let encoded = serde_json::to_string_pretty(&info).map_err(std::io::Error::other)?;
    std::fs::write(&tmp, encoded)?;
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Removes `.sag_cache/editor.lock` if owned by the current process.
pub fn remove_editor_lock_if_owned(project_dir: &Path) {
    let path = editor_lock_path(project_dir);
    if let Ok(raw) = std::fs::read_to_string(&path) {
        if let Ok(info) = serde_json::from_str::<EditorLockInfo>(&raw) {
            if info.pid == std::process::id() {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
}

/// Checks whether a local OS process `pid` is currently alive.
pub fn is_process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }

    #[cfg(windows)]
    {
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const STILL_ACTIVE: u32 = 259;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenProcess(dwDesiredAccess: u32, bInheritHandle: i32, dwProcessId: u32) -> *mut core::ffi::c_void;
            fn GetExitCodeProcess(hProcess: *mut core::ffi::c_void, lpExitCode: *mut u32) -> i32;
            fn CloseHandle(hObject: *mut core::ffi::c_void) -> i32;
        }

        // SAFETY: Standard read-only Win32 process-liveness query with immediate handle close.
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return false;
            }
            let mut exit_code: u32 = 0;
            let ok = GetExitCodeProcess(handle, &mut exit_code);
            let _ = CloseHandle(handle);
            ok != 0 && exit_code == STILL_ACTIVE
        }
    }

    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
}

/// Enforces `TDD-002` Risk #1: if `.sag_cache/editor.lock` shows a live GUI process with
/// `connect_open: false`, refuses unforced offline CLI fallback with `SAG_E001_CONNECT_CLOSED`.
pub fn check_offline_split_brain(
    project_dir: &Path,
    force_offline: bool,
) -> Result<(), StructuredDiagnostic> {
    if force_offline {
        return Ok(());
    }
    let path = editor_lock_path(project_dir);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Ok(());
    };
    let Ok(info) = serde_json::from_str::<EditorLockInfo>(&raw) else {
        return Ok(());
    };
    if info.host_alive && !info.connect_open && is_process_alive(info.pid) {
        return Err(StructuredDiagnostic::error(
            "SAG_E001_CONNECT_CLOSED",
            DiagnosticTarget::Protocol("editor.lock".to_string()),
            format!(
                "Sagittarius Studio (PID {}) has this project open with 'Open Engine for Connect' CLOSED; refusing offline disk fallback to prevent split-brain overwrites.",
                info.pid
            ),
        )
        .with_suggested_fix(
            "Click 'Open Engine for Connect' in Sagittarius.exe, or pass `--force-offline` only if you intentionally want offline disk execution.",
        ));
    }
    Ok(())
}

/// Generates an unpredictable per-session `sag_sess_<hex>` bearer token.
pub fn generate_session_token() -> String {
    static NONCE: AtomicU64 = AtomicU64::new(1);
    let seq = NONCE.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"sag_bus_session_v2:");
    hasher.update(&std::process::id().to_le_bytes());
    hasher.update(&nanos.to_le_bytes());
    hasher.update(&seq.to_le_bytes());
    let addr_entropy = (&NONCE as *const AtomicU64 as usize) as u64;
    hasher.update(&addr_entropy.to_le_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(41);
    hex.push_str("sag_sess_");
    for b in &digest.as_bytes()[..16] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Constant-time string comparison for session token verification.
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[derive(Clone, Debug)]
struct LeaseRecord {
    agent_id: String,
    last_command_at: Instant,
    last_watch_ping_at: Instant,
    watch_stream: bool,
    lease_expires_utc: u64,
}

/// Thread-safe registry of `90s` renewable CLI session leases and live `board.watch` keepalives.
#[derive(Debug)]
pub struct SessionLeaseRegistry {
    ttl: Duration,
    watch_timeout: Duration,
    leases: Mutex<BTreeMap<String, LeaseRecord>>,
}

impl Default for SessionLeaseRegistry {
    fn default() -> Self {
        Self::new(
            Duration::from_secs(SESSION_LEASE_TTL_SECS),
            Duration::from_secs(WATCH_STREAM_TIMEOUT_SECS),
        )
    }
}

impl SessionLeaseRegistry {
    pub fn new(ttl: Duration, watch_timeout: Duration) -> Self {
        Self {
            ttl,
            watch_timeout,
            leases: Mutex::new(BTreeMap::new()),
        }
    }

    /// Registers or renews a `90s` CLI session lease for `agent_id`.
    pub fn register_or_renew(&self, agent_id: &str, watch_stream: bool) -> ActiveLeaseSummary {
        let clean_id = if agent_id.trim().is_empty() {
            "cli-agent"
        } else {
            agent_id.trim()
        };
        let now = Instant::now();
        let expires_utc = unix_timestamp_secs() + self.ttl.as_secs();
        let mut map = self.leases.lock();
        self.prune_locked(&mut map, now);
        let entry = map
            .entry(clean_id.to_string())
            .and_modify(|rec| {
                rec.last_command_at = now;
                rec.lease_expires_utc = expires_utc;
                if watch_stream {
                    rec.watch_stream = true;
                    rec.last_watch_ping_at = now;
                }
            })
            .or_insert_with(|| LeaseRecord {
                agent_id: clean_id.to_string(),
                last_command_at: now,
                last_watch_ping_at: now,
                watch_stream,
                lease_expires_utc: expires_utc,
            });
        ActiveLeaseSummary {
            agent_id: entry.agent_id.clone(),
            lease_expires_utc: entry.lease_expires_utc,
            watch_stream: entry.watch_stream,
        }
    }

    /// Refreshes the `90s` lease on any authenticated RPC carrying `agent_id`.
    pub fn touch_command(&self, agent_id: &str) {
        if agent_id.trim().is_empty() {
            return;
        }
        let _ = self.register_or_renew(agent_id, false);
    }

    /// Records a `5s` keepalive heartbeat on an open `sag board watch` stream.
    pub fn touch_watch_heartbeat(&self, agent_id: &str) {
        let now = Instant::now();
        let expires_utc = unix_timestamp_secs() + self.ttl.as_secs();
        let mut map = self.leases.lock();
        if let Some(rec) = map.get_mut(agent_id) {
            rec.watch_stream = true;
            rec.last_watch_ping_at = now;
            rec.last_command_at = now;
            rec.lease_expires_utc = expires_utc;
        }
    }

    /// Marks an agent's `sag board watch` stream closed while keeping any remaining CLI lease TTL.
    pub fn close_watch_stream(&self, agent_id: &str) {
        let mut map = self.leases.lock();
        if let Some(rec) = map.get_mut(agent_id) {
            rec.watch_stream = false;
        }
    }

    /// Returns all currently active non-expired session leases.
    pub fn active_leases(&self) -> Vec<ActiveLeaseSummary> {
        let now = Instant::now();
        let mut map = self.leases.lock();
        self.prune_locked(&mut map, now);
        map.values()
            .map(|r| ActiveLeaseSummary {
                agent_id: r.agent_id.clone(),
                lease_expires_utc: r.lease_expires_utc,
                watch_stream: r.watch_stream,
            })
            .collect()
    }

    /// Returns the first active connected agent ID, if any (for the top-bar `Connected (<agent>)` pill).
    pub fn primary_agent(&self) -> Option<String> {
        self.active_leases().into_iter().next().map(|l| l.agent_id)
    }

    fn prune_locked(&self, map: &mut BTreeMap<String, LeaseRecord>, now: Instant) {
        let ttl = self.ttl;
        let watch_timeout = self.watch_timeout;
        map.retain(|_, rec| {
            if rec.watch_stream && now.duration_since(rec.last_watch_ping_at) > watch_timeout {
                rec.watch_stream = false;
            }
            rec.watch_stream || now.duration_since(rec.last_command_at) <= ttl
        });
    }
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
