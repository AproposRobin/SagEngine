//! Strictly append-only Engine Message Board (`.sag/board.jsonl`) with immutable `BoardAck`
//! folding in memory and bounded 256-slot topic-filtered `board.watch` rings (`TDD-002` §3).

use crate::protocol::StructuredDiagnostic;
use crate::revisers::ReviserTarget;
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Maximum folded envelopes retained in memory (`8 MB` budget in `TDD-002` §3).
pub const MAX_FOLDED_TAIL_MESSAGES: usize = 2000;

/// Bounded per-subscriber `board.watch` ring capacity (`256` envelopes).
pub const WATCH_RING_CAPACITY: usize = 256;

/// Author identity of an immutable [`BoardEnvelope`] line.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BoardAuthor {
    Human,
    CliAgent(String),
    EngineSystem,
}

impl BoardAuthor {
    pub fn label(&self) -> String {
        match self {
            Self::Human => "Human".to_string(),
            Self::CliAgent(id) => format!("CliAgent({id})"),
            Self::EngineSystem => "EngineSystem".to_string(),
        }
    }
}

/// Lifecycle event kind for [`BoardMessage::ReviserNotification`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ReviserEventKind {
    Created,
    Updated,
    Resolved,
    Reopened,
    Deleted,
}

/// Request kind for [`BoardMessage::ObjectComponentRequest`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ComponentReqKind {
    AddComponent,
    ModifyComponent,
    RemoveComponent,
    SwapOwnedAsset,
}

/// Lifecycle event kind for [`BoardMessage::VolumeUpdated`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VolumeEventKind {
    Created,
    Moved,
    Resized,
    BriefEdited,
    Deleted,
}

/// Current activity state posted by an external CLI agent (`BoardMessage::AgentStatus`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AgentWorkState {
    Thinking,
    Editing,
    Building,
    Verifying,
    Blocked,
    Idle,
}

/// Verification suite category for [`BoardMessage::VerificationReport`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VerifyReportKind {
    PieVerify,
    NetVerifyStandard,
    NetVerifyMesh,
}

/// All 8 `TDD-002` §3 message variants stored in `.sag/board.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BoardMessage {
    LevelBlockoutPrompt {
        level_id: String,
        prompt_markdown: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_game_mode: Option<String>,
        #[serde(default)]
        volume_ids: Vec<String>,
        #[serde(default)]
        ref_images: Vec<String>,
    },
    ReviserNotification {
        reviser_id: String,
        action: ReviserEventKind,
        target: ReviserTarget,
        summary: String,
        #[serde(default)]
        allow_lock_override: bool,
    },
    ObjectComponentRequest {
        archetype_id: String,
        request_kind: ComponentReqKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        component_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slot_name: Option<String>,
        description: String,
        #[serde(default)]
        affected_instance_count: u32,
    },
    VolumeUpdated {
        volume_id: String,
        change_kind: VolumeEventKind,
        bounds_summary: String,
    },
    AgentStatus {
        agent_id: String,
        state: AgentWorkState,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_seq: Option<u64>,
        summary: String,
    },
    BatchCommitted {
        batch_id: u64,
        #[serde(default)]
        linked_seqs: Vec<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linked_reviser_id: Option<String>,
        #[serde(default)]
        files_touched: Vec<String>,
        #[serde(default)]
        entities_changed: u32,
        #[serde(default)]
        verify_ticks: u32,
        summary: String,
    },
    BoardAck {
        target_seqs: Vec<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        note: Option<String>,
    },
    VerificationReport {
        kind: VerifyReportKind,
        passed: bool,
        world_ticks: u32,
        peer_count: u16,
        peak_down_kbps: f32,
        state_hash: u64,
        #[serde(default)]
        diagnostics: Vec<StructuredDiagnostic>,
    },
}

impl BoardMessage {
    /// Returns the topic bitmask bit (`1 << idx`) for server-side `board.watch` filtering.
    #[inline]
    pub fn topic_bit(&self) -> u16 {
        match self {
            Self::LevelBlockoutPrompt { .. } => TopicMask::PROMPT,
            Self::ReviserNotification { .. } => TopicMask::REVISER,
            Self::ObjectComponentRequest { .. } => TopicMask::COMPONENT_REQ,
            Self::VolumeUpdated { .. } => TopicMask::VOLUME,
            Self::AgentStatus { .. } => TopicMask::AGENT_STATUS,
            Self::BatchCommitted { .. } => TopicMask::BATCH_COMMITTED,
            Self::BoardAck { .. } => TopicMask::ACK,
            Self::VerificationReport { .. } => TopicMask::VERIFICATION,
        }
    }

    /// High-rate telemetry/status messages use conflated/drop-oldest ring semantics (`TDD-002` Risk #4).
    #[inline]
    pub fn is_conflatable_telemetry(&self) -> bool {
        matches!(self, Self::AgentStatus { .. })
    }

    /// Optional volume ID(s) referenced by this message for volume-scoped `board.watch` filtering.
    pub fn matches_volume_filter(&self, volume_id: &str) -> bool {
        match self {
            Self::LevelBlockoutPrompt { volume_ids, .. } => {
                volume_ids.iter().any(|v| v == volume_id)
            }
            Self::VolumeUpdated { volume_id: vid, .. } => vid == volume_id,
            Self::ReviserNotification {
                target: ReviserTarget::Volume(vid),
                ..
            } => vid == volume_id,
            _ => false,
        }
    }
}

/// Strictly immutable on-disk line in `.sag/board.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoardEnvelope {
    pub seq: u64,
    pub timestamp_utc: u64,
    pub author: BoardAuthor,
    pub payload: BoardMessage,
}

/// Materialized board message with `BoardAck` entries folded in memory (`acked_by` never mutates disk lines).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FoldedBoardEntry {
    pub seq: u64,
    pub timestamp_utc: u64,
    pub author: BoardAuthor,
    pub payload: BoardMessage,
    #[serde(default)]
    pub acked_by: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ack_notes: Vec<String>,
}

/// Bitmask filter evaluated *before* serialization on `board.watch` subscriber rings.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TopicMask(pub u16);

impl TopicMask {
    pub const PROMPT: u16 = 1 << 0;
    pub const REVISER: u16 = 1 << 1;
    pub const COMPONENT_REQ: u16 = 1 << 2;
    pub const VOLUME: u16 = 1 << 3;
    pub const AGENT_STATUS: u16 = 1 << 4;
    pub const BATCH_COMMITTED: u16 = 1 << 5;
    pub const ACK: u16 = 1 << 6;
    pub const VERIFICATION: u16 = 1 << 7;
    pub const ALL: Self = Self(0x00FF);

    pub fn from_csv(csv: Option<&str>) -> Self {
        let Some(raw) = csv.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::ALL;
        };
        let mut bits = 0u16;
        for part in raw.split(',') {
            match part.trim().to_ascii_lowercase().as_str() {
                "all" | "*" => return Self::ALL,
                "prompt" | "levelblockoutprompt" => bits |= Self::PROMPT,
                "reviser" | "revisernotification" => bits |= Self::REVISER,
                "component" | "objectcomponentrequest" => bits |= Self::COMPONENT_REQ,
                "volume" | "volumeupdated" => bits |= Self::VOLUME,
                "status" | "agentstatus" => bits |= Self::AGENT_STATUS,
                "batch" | "batchcommitted" => bits |= Self::BATCH_COMMITTED,
                "ack" | "boardack" => bits |= Self::ACK,
                "verify" | "verificationreport" => bits |= Self::VERIFICATION,
                _ => {}
            }
        }
        if bits == 0 {
            Self::ALL
        } else {
            Self(bits)
        }
    }

    #[inline]
    pub fn matches(self, msg: &BoardMessage) -> bool {
        (self.0 & msg.topic_bit()) != 0
    }
}

#[derive(Default)]
struct WatchRingInner {
    queue: VecDeque<BoardEnvelope>,
    lagged_seq: u64,
    closed: bool,
}

struct WatchSubscriberState {
    id: u64,
    topic_mask: TopicMask,
    volume_filter: Option<String>,
    ring: Mutex<WatchRingInner>,
    wake: Condvar,
}

impl WatchSubscriberState {
    fn push_non_blocking(&self, env: &BoardEnvelope) {
        if !self.topic_mask.matches(&env.payload) {
            return;
        }
        if let Some(ref vol) = self.volume_filter {
            if !env.payload.matches_volume_filter(vol) {
                return;
            }
        }

        let mut guard = self.ring.lock();
        if guard.closed {
            return;
        }

        // Conflate previous queued AgentStatus from the same agent if already waiting in the ring.
        if let BoardMessage::AgentStatus { ref agent_id, .. } = env.payload {
            if let Some(pos) = guard.queue.iter().position(|existing| {
                matches!(
                    &existing.payload,
                    BoardMessage::AgentStatus { agent_id: prev_id, .. } if prev_id == agent_id
                )
            }) {
                if let Some(dropped) = guard.queue.remove(pos) {
                    guard.lagged_seq = guard.lagged_seq.max(dropped.seq);
                }
            }
        }

        if guard.queue.len() >= WATCH_RING_CAPACITY {
            // Drop oldest entry so slow terminals NEVER backpressure engine ticks (`0.00 ms` stall).
            if let Some(evicted) = guard.queue.pop_front() {
                guard.lagged_seq = guard.lagged_seq.max(evicted.seq);
            }
        }
        guard.queue.push_back(env.clone());
        self.wake.notify_one();
    }
}

/// Active subscription handle to a bounded 256-slot `board.watch` ring.
pub struct WatchSubscription {
    state: Arc<WatchSubscriberState>,
    board: Arc<BoardServiceInner>,
}

/// Outcome of polling a [`WatchSubscription`] with a keepalive timeout.
#[derive(Clone, Debug, PartialEq)]
pub enum WatchPollEvent {
    Envelope {
        envelope: BoardEnvelope,
        lagged_seq: u64,
    },
    Keepalive,
    Closed,
}

impl WatchSubscription {
    /// Waits up to `timeout` (e.g. `5s`) for the next matching [`BoardEnvelope`], returning
    /// [`WatchPollEvent::Keepalive`] on timeout so `board.watch` can emit `5s` heartbeat frames.
    pub fn recv_timeout(&self, timeout: Duration) -> WatchPollEvent {
        let mut guard = self.state.ring.lock();
        if guard.queue.is_empty() && !guard.closed {
            let _ = self.state.wake.wait_for(&mut guard, timeout);
        }
        if let Some(envelope) = guard.queue.pop_front() {
            let lagged_seq = if guard.lagged_seq > 0 && envelope.seq > guard.lagged_seq {
                std::mem::replace(&mut guard.lagged_seq, 0)
            } else {
                0
            };
            return WatchPollEvent::Envelope {
                envelope,
                lagged_seq,
            };
        }
        if guard.closed {
            WatchPollEvent::Closed
        } else {
            WatchPollEvent::Keepalive
        }
    }

    pub fn close(&self) {
        let mut guard = self.state.ring.lock();
        guard.closed = true;
        self.state.wake.notify_all();
    }
}

impl Drop for WatchSubscription {
    fn drop(&mut self) {
        self.close();
        let mut subs = self.board.subscribers.lock();
        subs.retain(|s| s.id != self.state.id);
    }
}

struct BoardTailState {
    head_seq: u64,
    folded: BTreeMap<u64, FoldedBoardEntry>,
}

struct BoardServiceInner {
    project_root: PathBuf,
    persist_to_disk: AtomicBool,
    tail: Mutex<BoardTailState>,
    subscribers: Mutex<Vec<Arc<WatchSubscriberState>>>,
    next_sub_id: AtomicU64,
}

/// Returns `<project_dir>/.sag/board.jsonl`.
pub fn board_file_path(project_dir: &Path) -> PathBuf {
    project_dir.join(".sag").join("board.jsonl")
}

/// Thread-safe append-only `.sag/board.jsonl` service with in-memory `BoardAck` folding and
/// bounded 256-slot topic-filtered `board.watch` subscriber rings.
#[derive(Clone)]
pub struct BoardService {
    inner: Arc<BoardServiceInner>,
}

impl BoardService {
    /// Opens (and folds any existing lines in) `<project_root>/.sag/board.jsonl`.
    pub fn open(project_root: impl Into<PathBuf>) -> Self {
        let root = project_root.into();
        let persist = root.is_dir();
        let mut state = BoardTailState {
            head_seq: 0,
            folded: BTreeMap::new(),
        };
        let path = board_file_path(&root);
        if let Ok(raw) = std::fs::read_to_string(&path) {
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(env) = serde_json::from_str::<BoardEnvelope>(trimmed) {
                    apply_envelope_to_folded(&mut state, env);
                }
            }
        }
        Self {
            inner: Arc::new(BoardServiceInner {
                project_root: root,
                persist_to_disk: AtomicBool::new(persist),
                tail: Mutex::new(state),
                subscribers: Mutex::new(Vec::new()),
                next_sub_id: AtomicU64::new(1),
            }),
        }
    }

    /// Current monotonic head sequence number (`0` when board is empty).
    pub fn head_seq(&self) -> u64 {
        self.inner.tail.lock().head_seq
    }

    /// Count of unacknowledged actionable messages in the folded tail.
    pub fn unread_count(&self) -> usize {
        let guard = self.inner.tail.lock();
        guard
            .folded
            .values()
            .filter(|e| {
                !matches!(e.payload, BoardMessage::BoardAck { .. } | BoardMessage::AgentStatus { .. })
                    && e.acked_by.is_empty()
            })
            .count()
    }

    /// Appends one strictly immutable [`BoardEnvelope`] line to `.sag/board.jsonl`, folds it into
    /// memory, and pushes non-blockingly to all matching `board.watch` subscriber rings.
    pub fn append(&self, author: BoardAuthor, payload: BoardMessage) -> Result<BoardEnvelope, String> {
        let env = {
            let mut guard = self.inner.tail.lock();
            let seq = guard.head_seq + 1;
            let env = BoardEnvelope {
                seq,
                timestamp_utc: unix_timestamp_secs(),
                author,
                payload,
            };

            if self.inner.persist_to_disk.load(Ordering::Relaxed) || self.inner.project_root.is_dir() {
                self.inner.persist_to_disk.store(true, Ordering::Relaxed);
                let sag_dir = self.inner.project_root.join(".sag");
                std::fs::create_dir_all(&sag_dir)
                    .map_err(|e| format!("create {}: {e}", sag_dir.display()))?;
                let path = sag_dir.join("board.jsonl");
                let line =
                    serde_json::to_string(&env).map_err(|e| format!("serialize board envelope: {e}"))?;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .map_err(|e| format!("open {}: {e}", path.display()))?;
                writeln!(file, "{line}").map_err(|e| format!("append {}: {e}", path.display()))?;
            }

            apply_envelope_to_folded(&mut guard, env.clone());
            env
        };

        let subs: Vec<Arc<WatchSubscriberState>> = self.inner.subscribers.lock().clone();
        for sub in &subs {
            sub.push_non_blocking(&env);
        }

        Ok(env)
    }

    /// Appends an immutable [`BoardMessage::BoardAck`] line without touching any prior lines in `.sag/board.jsonl`.
    pub fn ack(
        &self,
        author: BoardAuthor,
        target_seqs: Vec<u64>,
        note: Option<String>,
    ) -> Result<BoardEnvelope, String> {
        self.append(
            author,
            BoardMessage::BoardAck {
                target_seqs,
                note,
            },
        )
    }

    /// Queries folded board entries (excluding raw `BoardAck` lines unless `include_raw_acks == true`).
    pub fn list(
        &self,
        since_seq: Option<u64>,
        unacked_only: bool,
        limit: usize,
    ) -> Vec<FoldedBoardEntry> {
        let guard = self.inner.tail.lock();
        let min_seq = since_seq.map(|s| s.saturating_add(1)).unwrap_or(1);
        let cap = limit.clamp(1, MAX_FOLDED_TAIL_MESSAGES);
        let mut out: Vec<FoldedBoardEntry> = guard
            .folded
            .range(min_seq..)
            .map(|(_, e)| e)
            .filter(|e| !matches!(e.payload, BoardMessage::BoardAck { .. }))
            .filter(|e| !unacked_only || e.acked_by.is_empty())
            .cloned()
            .collect();
        if out.len() > cap {
            let skip = out.len() - cap;
            out.drain(0..skip);
        }
        out
    }

    /// Subscribes to live board events with a bounded 256-slot topic-filtered ring.
    pub fn subscribe(
        &self,
        topic_mask: TopicMask,
        volume_filter: Option<String>,
    ) -> WatchSubscription {
        let id = self.inner.next_sub_id.fetch_add(1, Ordering::Relaxed);
        let state = Arc::new(WatchSubscriberState {
            id,
            topic_mask,
            volume_filter,
            ring: Mutex::new(WatchRingInner::default()),
            wake: Condvar::new(),
        });
        self.inner.subscribers.lock().push(Arc::clone(&state));
        WatchSubscription {
            state,
            board: Arc::clone(&self.inner),
        }
    }
}

fn apply_envelope_to_folded(state: &mut BoardTailState, env: BoardEnvelope) {
    state.head_seq = state.head_seq.max(env.seq);
    if let BoardMessage::BoardAck {
        ref target_seqs,
        ref note,
    } = env.payload
    {
        let label = env.author.label();
        for &target_seq in target_seqs {
            if let Some(target_entry) = state.folded.get_mut(&target_seq) {
                if !target_entry.acked_by.contains(&label) {
                    target_entry.acked_by.push(label.clone());
                }
                if let Some(n) = note {
                    target_entry.ack_notes.push(format!("{label}: {n}"));
                }
            }
        }
    }

    if let BoardMessage::AgentStatus { ref agent_id, .. } = env.payload {
        state.folded.retain(|_, existing| {
            !matches!(
                &existing.payload,
                BoardMessage::AgentStatus { agent_id: prev_id, .. } if prev_id == agent_id
            )
        });
    }

    state.folded.insert(
        env.seq,
        FoldedBoardEntry {
            seq: env.seq,
            timestamp_utc: env.timestamp_utc,
            author: env.author,
            payload: env.payload,
            acked_by: Vec::new(),
            ack_notes: Vec::new(),
        },
    );

    while state.folded.len() > MAX_FOLDED_TAIL_MESSAGES {
        if let Some((&oldest_seq, _)) = state.folded.iter().next() {
            state.folded.remove(&oldest_seq);
        } else {
            break;
        }
    }
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
