//! Human-to-AI Viewport Reviser tickets & deterministic RON persistence (`world/revisers/<id>.ron`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Lifecycle state of a [`ReviserTicket`] per TDD-003.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default, Serialize, Deserialize)]
pub enum ReviserStatus {
    #[default]
    Open,
    Queued,
    InProgress,
    ReadyForReview,
    NeedsHumanInput,
    Resolved,
    Reopened,
}

impl ReviserStatus {
    /// Returns `true` if this ticket still requires human or AI attention (anything except `Resolved`).
    #[inline]
    pub fn is_open(self) -> bool {
        self != Self::Resolved
    }
}

/// Spatial or semantic anchor for a [`ReviserTicket`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ReviserTarget {
    Entity(u64),
    Archetype {
        archetype_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slot: Option<String>,
    },
    Volume(String),
    WorldPoint([f32; 3]),
    /// Legacy v1 slot target retained for seamless `.ron` backward compatibility.
    AssetSlot(String),
}

/// Exact camera pose captured when a human drops a Reviser note in the viewport.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraPose {
    pub position: [f32; 3],
    pub target: [f32; 3],
    #[serde(default = "default_fov_deg")]
    pub fov_deg: f32,
}

fn default_fov_deg() -> f32 {
    60.0
}

impl Default for CameraPose {
    fn default() -> Self {
        Self {
            position: [0.0, 6.0, 10.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: default_fov_deg(),
        }
    }
}

/// Single human directive or AI explanation inside a [`ReviserTicket`] thread.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviserMessage {
    pub author: String,
    pub timestamp_utc: u64,
    pub body: String,
}

/// Persistent human-to-AI creative direction ticket (`world/revisers/<id>.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReviserTicket {
    pub id: String,
    pub status: ReviserStatus,
    pub target: ReviserTarget,
    #[serde(default)]
    pub camera_pose: CameraPose,
    #[serde(default)]
    pub context_hash: String,
    #[serde(default)]
    pub thread: Vec<ReviserMessage>,
    #[serde(default)]
    pub linked_batches: Vec<u64>,
    #[serde(default)]
    pub allow_lock_override: bool,
    #[serde(default)]
    pub volume_id: Option<String>,
    #[serde(default)]
    pub target_deleted: bool,
}

/// Parses a terse CLI target specifier into a [`ReviserTarget`]:
/// - `entity:<u64>`
/// - `volume:<id>` or `vol/<id>`
/// - `slot://<path>` or `slot:<id>`
/// - `point:<x>,<y>,<z>`
pub fn parse_reviser_target(spec: &str) -> Result<ReviserTarget, String> {
    let trimmed = spec.trim();
    if let Some(rest) = trimmed.strip_prefix("entity:") {
        let id = rest
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid entity id '{rest}'; expected u64"))?;
        return Ok(ReviserTarget::Entity(id));
    }
    if let Some(rest) = trimmed.strip_prefix("volume:") {
        if rest.trim().is_empty() {
            return Err("volume target cannot be empty".to_string());
        }
        return Ok(ReviserTarget::Volume(rest.trim().to_string()));
    }
    if trimmed.starts_with("vol/") {
        return Ok(ReviserTarget::Volume(trimmed.to_string()));
    }
    if let Some(rest) = trimmed.strip_prefix("arch:").or_else(|| trimmed.strip_prefix("archetype:")) {
        let rest = rest.trim();
        if rest.is_empty() {
            return Err("archetype target cannot be empty".to_string());
        }
        if let Some((arch, slot)) = rest.split_once(':') {
            return Ok(ReviserTarget::Archetype {
                archetype_id: arch.trim().to_string(),
                slot: Some(slot.trim().to_string()).filter(|s| !s.is_empty()),
            });
        }
        return Ok(ReviserTarget::Archetype {
            archetype_id: rest.to_string(),
            slot: None,
        });
    }
    if let Some(rest) = trimmed.strip_prefix("objects/") {
        let arch = rest.trim_matches('/');
        if !arch.is_empty() {
            return Ok(ReviserTarget::Archetype {
                archetype_id: arch.to_string(),
                slot: None,
            });
        }
    }
    if trimmed.starts_with("slot://") {
        return Ok(ReviserTarget::AssetSlot(trimmed.to_string()));
    }
    if let Some(rest) = trimmed.strip_prefix("slot:") {
        let slot = if rest.starts_with("slot://") {
            rest.to_string()
        } else {
            format!("slot://{}", rest.trim_start_matches('/'))
        };
        return Ok(ReviserTarget::AssetSlot(slot));
    }
    if let Some(rest) = trimmed.strip_prefix("point:") {
        let parts: Vec<&str> = rest.split(',').collect();
        if parts.len() != 3 {
            return Err(format!("invalid point '{rest}'; expected x,y,z"));
        }
        let x = parts[0]
            .trim()
            .parse::<f32>()
            .map_err(|_| format!("invalid x coordinate '{}'", parts[0]))?;
        let y = parts[1]
            .trim()
            .parse::<f32>()
            .map_err(|_| format!("invalid y coordinate '{}'", parts[1]))?;
        let z = parts[2]
            .trim()
            .parse::<f32>()
            .map_err(|_| format!("invalid z coordinate '{}'", parts[2]))?;
        return Ok(ReviserTarget::WorldPoint([x, y, z]));
    }
    Err(format!(
        "unrecognized target '{spec}'; expected entity:<id>, arch:<id>[:<slot>], volume:<id>, vol/<id>, slot://<path>, or point:<x>,<y>,<z>"
    ))
}

/// Loads all `world/revisers/*.ron` tickets in deterministic sorted path order.
pub fn load_revisers_from_project(
    project_root: &Path,
) -> Result<BTreeMap<String, ReviserTicket>, String> {
    let dir = project_root.join("world").join("revisers");
    if !dir.exists() {
        return Ok(BTreeMap::new());
    }

    let mut files = Vec::new();
    for entry in std::fs::read_dir(&dir).map_err(|e| format!("read revisers dir: {e}"))? {
        let entry = entry.map_err(|e| format!("read reviser entry: {e}"))?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("ron") {
            files.push(path);
        }
    }
    files.sort();

    let mut revisers = BTreeMap::new();
    for path in files {
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let ticket: ReviserTicket =
            ron::de::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        revisers.insert(ticket.id.clone(), ticket);
    }

    Ok(revisers)
}

/// Returns the canonical file path `<project_root>/world/revisers/<safe_id>.ron`.
pub fn reviser_file_path(project_root: &Path, reviser_id: &str) -> PathBuf {
    let safe_id: String = reviser_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    project_root
        .join("world")
        .join("revisers")
        .join(format!("{safe_id}.ron"))
}

/// Saves a single [`ReviserTicket`] deterministically to `<project_root>/world/revisers/<id>.ron`.
pub fn save_reviser_to_project(
    project_root: &Path,
    ticket: &ReviserTicket,
) -> Result<PathBuf, String> {
    let dir = project_root.join("world").join("revisers");
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;

    let path = reviser_file_path(project_root, &ticket.id);
    let pretty = ron::ser::PrettyConfig::new()
        .struct_names(true)
        .indentor("    ".to_string())
        .new_line("\n".to_string());
    let encoded =
        ron::ser::to_string_pretty(ticket, pretty).map_err(|e| format!("serialize reviser: {e}"))?;
    std::fs::write(&path, encoded).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(path)
}

/// Deletes `<project_root>/world/revisers/<id>.ron` from disk if present.
/// Returns `Ok(true)` if a file was removed, `Ok(false)` if it did not exist.
pub fn delete_reviser_from_project(project_root: &Path, reviser_id: &str) -> Result<bool, String> {
    let path = reviser_file_path(project_root, reviser_id);
    if !path.exists() {
        return Ok(false);
    }
    std::fs::remove_file(&path).map_err(|e| format!("delete {}: {e}", path.display()))?;
    Ok(true)
}
