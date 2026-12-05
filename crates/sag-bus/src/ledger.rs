//! Semantic Change-Ledger records tracking every AI and human transaction batch,
//! with strictly append-only state-transition records (`Acknowledge` / `Revert`) in `.sag_cache/ledger.jsonl`.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Review status of a [`ChangeLedgerEntry`] in the Viewport Information Bridge.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default, Serialize, Deserialize)]
pub enum ReviewState {
    #[default]
    Unreviewed,
    Acknowledged,
    Reverted,
}

/// Kind of entity mutation recorded inside a [`ChangeLedgerEntry`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum EntityChangeKind {
    Added,
    Modified,
    Deleted,
}

/// Human-readable semantic diff record for one affected entity.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EntityChangeRecord {
    pub entity_id: u64,
    pub name: String,
    pub kind: EntityChangeKind,
    #[serde(default)]
    pub field_diffs: Vec<String>,
}

/// Semantic audit record for a committed `CommandBatch` supporting one-click Acknowledge or Revert.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ChangeLedgerEntry {
    pub batch_id: u64,
    pub timestamp_utc: u64,
    pub actor_label: String,
    pub reviser_id: Option<String>,
    pub reason: String,
    pub affected_entities: Vec<EntityChangeRecord>,
    pub review_state: ReviewState,
    pub pre_snapshot_tick: u64,
}

/// Append-only state-transition record persisted to `.sag_cache/ledger.jsonl` whenever a batch
/// is acknowledged or reverted (`TDD-002` §6), keeping historical lines immutable.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LedgerStateTransition {
    pub transition_batch_id: u64,
    pub new_state: ReviewState,
    pub timestamp_utc: u64,
}

/// Appends a ledger entry as a single JSON line to `<project_root>/.sag_cache/ledger.jsonl`.
pub fn append_ledger_jsonl(project_root: &Path, entry: &ChangeLedgerEntry) -> Result<(), String> {
    let cache_dir = project_root.join(".sag_cache");
    std::fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("create {}: {e}", cache_dir.display()))?;
    let path = cache_dir.join("ledger.jsonl");
    let line =
        serde_json::to_string(entry).map_err(|e| format!("serialize ledger entry: {e}"))?;
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    writeln!(file, "{line}").map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(())
}

/// Appends an immutable `Acknowledge` or `Revert` state-transition line to `.sag_cache/ledger.jsonl`.
pub fn append_ledger_transition_jsonl(
    project_root: &Path,
    batch_id: u64,
    new_state: ReviewState,
) -> Result<(), String> {
    let cache_dir = project_root.join(".sag_cache");
    std::fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("create {}: {e}", cache_dir.display()))?;
    let path = cache_dir.join("ledger.jsonl");
    let timestamp_utc = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let rec = LedgerStateTransition {
        transition_batch_id: batch_id,
        new_state,
        timestamp_utc,
    };
    let line =
        serde_json::to_string(&rec).map_err(|e| format!("serialize ledger transition: {e}"))?;
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    writeln!(file, "{line}").map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(())
}

/// Loads previously recorded ledger entries from `<project_root>/.sag_cache/ledger.jsonl`
/// and folds any appended [`LedgerStateTransition`] lines in chronological order.
pub fn load_ledger_jsonl(project_root: &Path) -> Vec<ChangeLedgerEntry> {
    let path = project_root.join(".sag_cache").join("ledger.jsonl");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let mut entries: Vec<ChangeLedgerEntry> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<ChangeLedgerEntry>(trimmed) {
            entries.push(entry);
        } else if let Ok(tr) = serde_json::from_str::<LedgerStateTransition>(trimmed) {
            if let Some(idx) = entries.iter().position(|e| e.batch_id == tr.transition_batch_id) {
                match tr.new_state {
                    ReviewState::Reverted => {
                        for e in &mut entries[idx..] {
                            e.review_state = ReviewState::Reverted;
                        }
                    }
                    other => {
                        if entries[idx].review_state != ReviewState::Reverted {
                            entries[idx].review_state = other;
                        }
                    }
                }
            }
        }
    }
    entries
}
