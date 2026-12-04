use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use parking_lot::Mutex;

use crate::error::AssetError;
use crate::mesh::MeshData;
use crate::proxy_gen::generate_proxy_mesh;
use crate::slots::{AssetSlot, AssetSlotManifest, AssetSource, OverridePolicy};
use crate::validator::{
    auto_fit_mesh_to_slot, load_glb_override, validate_override_for_slot, IssueSeverity,
    ValidationIssue, ValidationReport,
};

const MESH_OVERRIDE_EXTENSIONS: &[&str] = &["glb", "gltf"];

/// Maps a semantic slot id (e.g. `"slot://env/courtyard_pillar"`) to a relative
/// path stem (e.g. `"env/courtyard_pillar"`).
pub fn slot_id_to_rel_path(slot_id: &str) -> PathBuf {
    let trimmed = slot_id.strip_prefix("slot://").unwrap_or(slot_id);
    let mut rel = PathBuf::new();
    for segment in trimmed.split(['/', '\\']) {
        if !segment.is_empty() {
            rel.push(segment);
        }
    }
    rel
}

/// Resolves a filesystem path under `base_dir` to a matching slot id in `manifest`.
fn path_to_slot_id(
    path: &Path,
    base_dir: &Path,
    manifest: &AssetSlotManifest,
) -> Option<String> {
    let rel = strip_prefix_robust(path, base_dir)?;
    let ext = rel.extension()?.to_str()?;
    if !MESH_OVERRIDE_EXTENSIONS
        .iter()
        .any(|e| e.eq_ignore_ascii_case(ext))
    {
        return None;
    }

    let without_ext = rel.with_extension("");
    let mut parts = Vec::new();
    for comp in without_ext.components() {
        if let std::path::Component::Normal(os) = comp {
            parts.push(os.to_string_lossy().into_owned());
        }
    }
    if parts.is_empty() {
        return None;
    }
    let joined = parts.join("/");
    let with_scheme = format!("slot://{joined}");

    if manifest.slots.contains_key(&with_scheme) {
        Some(with_scheme)
    } else if manifest.slots.contains_key(&joined) {
        Some(joined)
    } else {
        None
    }
}

fn strip_prefix_robust(path: &Path, base: &Path) -> Option<PathBuf> {
    if let Ok(rel) = path.strip_prefix(base) {
        return Some(rel.to_path_buf());
    }
    let norm_path = normalize_win_prefix(std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()));
    let norm_base = normalize_win_prefix(std::fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf()));
    norm_path
        .strip_prefix(&norm_base)
        .ok()
        .map(Path::to_path_buf)
}

fn normalize_win_prefix(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        p
    }
}

/// Central runtime registry managing `assets/slots.ron`, override resolution
/// (`HumanOverride > AiPlaceholder > ProceduralProxy`), cached [`MeshData`],
/// and [`ValidationReport`] diagnostics.
#[derive(Debug)]
pub struct AssetRegistry {
    slots_path: PathBuf,
    overrides_dir: PathBuf,
    ai_cache_dir: PathBuf,
    manifest: AssetSlotManifest,
    meshes: BTreeMap<String, MeshData>,
    reports: BTreeMap<String, ValidationReport>,
}

impl AssetRegistry {
    /// Creates a registry rooted at `root_dir` using standard Sagittarius paths:
    /// - `<root_dir>/assets/slots.ron`
    /// - `<root_dir>/assets/overrides`
    /// - `<root_dir>/.sag_cache/ai_art`
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        let root = root_dir.into();
        Self::with_paths(
            root.join("assets").join("slots.ron"),
            root.join("assets").join("overrides"),
            root.join(".sag_cache").join("ai_art"),
        )
    }

    /// Creates a registry with explicit paths for the slot manifest, human overrides,
    /// and AI placeholder cache.
    pub fn with_paths(
        slots_path: PathBuf,
        overrides_dir: PathBuf,
        ai_cache_dir: PathBuf,
    ) -> Self {
        Self {
            slots_path,
            overrides_dir,
            ai_cache_dir,
            manifest: AssetSlotManifest::new(),
            meshes: BTreeMap::new(),
            reports: BTreeMap::new(),
        }
    }

    /// Creates a registry pre-populated with an in-memory [`AssetSlotManifest`]
    /// and resolves all slots immediately.
    pub fn from_manifest(root_dir: impl Into<PathBuf>, manifest: AssetSlotManifest) -> Self {
        let mut reg = Self::new(root_dir);
        reg.manifest = manifest;
        let _ = reg.scan_overrides();
        reg
    }

    pub fn slots_path(&self) -> &Path {
        &self.slots_path
    }

    pub fn overrides_dir(&self) -> &Path {
        &self.overrides_dir
    }

    pub fn ai_cache_dir(&self) -> &Path {
        &self.ai_cache_dir
    }

    pub fn manifest(&self) -> &AssetSlotManifest {
        &self.manifest
    }

    pub fn manifest_mut(&mut self) -> &mut AssetSlotManifest {
        &mut self.manifest
    }

    /// Loads `assets/slots.ron` from disk and resolves all declared slots.
    pub fn load_all(&mut self) -> Result<(), AssetError> {
        self.load_manifest()?;
        self.scan_overrides();
        Ok(())
    }

    /// Loads `assets/slots.ron` from disk without scanning overrides yet.
    pub fn load_manifest(&mut self) -> Result<(), AssetError> {
        self.manifest = AssetSlotManifest::load_from_file(&self.slots_path)?;
        self.meshes.clear();
        self.reports.clear();
        Ok(())
    }

    /// Scans `assets/overrides/` and `.sag_cache/ai_art/` for all manifest slots,
    /// caching resolved [`MeshData`] and [`ValidationReport`] entries.
    /// Returns the deterministic list of resolved slot IDs.
    pub fn scan_overrides(&mut self) -> Vec<String> {
        let slot_ids: Vec<String> = self.manifest.slots.keys().cloned().collect();
        let mut resolved = Vec::with_capacity(slot_ids.len());
        for slot_id in slot_ids {
            if self.resolve_slot(&slot_id).is_ok() {
                resolved.push(slot_id);
            }
        }
        resolved
    }

    /// Inserts or updates a slot definition in the manifest and resolves its mesh immediately.
    pub fn insert_slot(&mut self, slot_id: impl Into<String>, slot: AssetSlot) {
        let id = slot_id.into();
        self.manifest.slots.insert(id.clone(), slot);
        let _ = self.resolve_slot(&id);
    }

    /// Resolves a single slot following `HumanOverride > AiPlaceholder > ProceduralProxy`,
    /// updating the cached mesh and validation report.
    pub fn resolve_slot(&mut self, slot_id: &str) -> Result<AssetSource, AssetError> {
        let slot = self
            .manifest
            .slots
            .get(slot_id)
            .cloned()
            .ok_or_else(|| AssetError::SlotNotFound(slot_id.to_string()))?;

        let fallback_color = slot.semantic_role.proxy_rgba();
        let mut load_error_issue: Option<ValidationIssue> = None;

        // 1. HumanOverride
        if slot.override_policy != OverridePolicy::ProxyOnly {
            if let Some(override_path) = find_candidate_file(&self.overrides_dir, slot_id) {
                match load_glb_override(&override_path, fallback_color) {
                    Ok(mut mesh) => {
                        mesh.source = AssetSource::HumanOverride(override_path);
                        let report = validate_override_for_slot(slot_id, &slot, &mesh);
                        let src = mesh.source.clone();
                        self.meshes.insert(slot_id.to_string(), mesh);
                        self.reports.insert(slot_id.to_string(), report);
                        return Ok(src);
                    }
                    Err(err) => {
                        tracing::warn!(
                            slot_id = %slot_id,
                            path = %override_path.display(),
                            error = %err,
                            "failed to import human override; falling back safely"
                        );
                        load_error_issue = Some(ValidationIssue {
                            severity: IssueSeverity::Error,
                            code: "OVERRIDE_LOAD_FAILED".to_string(),
                            message: format!(
                                "failed to import {}: {err}",
                                override_path.display()
                            ),
                        });
                    }
                }
            }
        }

        // 2. AiPlaceholder
        if slot.override_policy == OverridePolicy::AllowHumanAndAi {
            if let Some(ai_path) = find_candidate_file(&self.ai_cache_dir, slot_id) {
                match load_glb_override(&ai_path, fallback_color) {
                    Ok(mut mesh) => {
                        mesh.source = AssetSource::AiPlaceholder(ai_path);
                        let mut report = validate_override_for_slot(slot_id, &slot, &mesh);
                        if let Some(issue) = load_error_issue.take() {
                            report.valid = false;
                            report.issues.insert(0, issue);
                        }
                        let src = mesh.source.clone();
                        self.meshes.insert(slot_id.to_string(), mesh);
                        self.reports.insert(slot_id.to_string(), report);
                        return Ok(src);
                    }
                    Err(err) => {
                        tracing::warn!(
                            slot_id = %slot_id,
                            path = %ai_path.display(),
                            error = %err,
                            "failed to import AI placeholder; falling back to procedural proxy"
                        );
                        if load_error_issue.is_none() {
                            load_error_issue = Some(ValidationIssue {
                                severity: IssueSeverity::Error,
                                code: "AI_PLACEHOLDER_LOAD_FAILED".to_string(),
                                message: format!("failed to import {}: {err}", ai_path.display()),
                            });
                        }
                    }
                }
            }
        }

        // 3. ProceduralProxy (guaranteed fallback)
        let mesh = generate_proxy_mesh(&slot);
        let mut report = validate_override_for_slot(slot_id, &slot, &mesh);
        if let Some(issue) = load_error_issue {
            report.valid = false;
            report.issues.insert(0, issue);
        }
        self.meshes.insert(slot_id.to_string(), mesh);
        self.reports.insert(slot_id.to_string(), report);
        Ok(AssetSource::ProceduralProxy)
    }

    /// Re-resolves whichever slot corresponds to `changed_path` under `overrides_dir`
    /// or `ai_cache_dir`. Returns `Some(slot_id)` if a slot was affected.
    pub fn reload_slot_from_path(&mut self, changed_path: &Path) -> Option<String> {
        let slot_id = path_to_slot_id(changed_path, &self.overrides_dir, &self.manifest)
            .or_else(|| path_to_slot_id(changed_path, &self.ai_cache_dir, &self.manifest))?;
        self.resolve_slot(&slot_id).ok()?;
        Some(slot_id)
    }

    /// Applies [`auto_fit_mesh_to_slot`] to the currently cached mesh for `slot_id`
    /// and updates its cached [`ValidationReport`].
    pub fn auto_fit_slot(&mut self, slot_id: &str) -> Result<ValidationReport, AssetError> {
        let slot = self
            .manifest
            .slots
            .get(slot_id)
            .ok_or_else(|| AssetError::SlotNotFound(slot_id.to_string()))?;
        let mesh = self
            .meshes
            .get_mut(slot_id)
            .ok_or_else(|| AssetError::SlotNotFound(slot_id.to_string()))?;
        auto_fit_mesh_to_slot(slot, mesh);
        let report = validate_override_for_slot(slot_id, slot, mesh);
        self.reports.insert(slot_id.to_string(), report.clone());
        Ok(report)
    }

    /// Forces `slot_id` back to its deterministic [`AssetSource::ProceduralProxy`].
    pub fn revert_to_proxy(&mut self, slot_id: &str) -> Result<(), AssetError> {
        let slot = self
            .manifest
            .slots
            .get(slot_id)
            .ok_or_else(|| AssetError::SlotNotFound(slot_id.to_string()))?;
        let mesh = generate_proxy_mesh(slot);
        let report = validate_override_for_slot(slot_id, slot, &mesh);
        self.meshes.insert(slot_id.to_string(), mesh);
        self.reports.insert(slot_id.to_string(), report);
        Ok(())
    }

    pub fn get_mesh(&self, slot_id: &str) -> Option<&MeshData> {
        self.meshes.get(slot_id)
    }

    pub fn get_report(&self, slot_id: &str) -> Option<&ValidationReport> {
        self.reports.get(slot_id)
    }

    pub fn get_slot(&self, slot_id: &str) -> Option<&AssetSlot> {
        self.manifest.slots.get(slot_id)
    }

    pub fn slot_ids(&self) -> impl Iterator<Item = &str> {
        self.manifest.slots.keys().map(String::as_str)
    }
}

fn find_candidate_file(base_dir: &Path, slot_id: &str) -> Option<PathBuf> {
    let rel = slot_id_to_rel_path(slot_id);
    let stem = base_dir.join(rel);
    for ext in MESH_OVERRIDE_EXTENSIONS {
        let candidate = stem.with_extension(ext);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Non-blocking filesystem watcher over `assets/overrides/` (and optionally AI cache /
/// manifest paths) designed for `< 50 ms` frame-loop hot-swap polling.
pub struct AssetOverrideWatcher {
    _watcher: RecommendedWatcher,
    pending_paths: Arc<Mutex<BTreeSet<PathBuf>>>,
}

impl AssetOverrideWatcher {
    /// Starts watching `overrides_dir` recursively for `.glb` / `.gltf` create, modify,
    /// and remove events. Creates `overrides_dir` if it does not yet exist.
    pub fn new(overrides_dir: impl Into<PathBuf>) -> Result<Self, AssetError> {
        let dir = overrides_dir.into();
        if !dir.exists() {
            std::fs::create_dir_all(&dir).map_err(|source| AssetError::Io {
                path: dir.clone(),
                source,
            })?;
        }

        let pending_paths = Arc::new(Mutex::new(BTreeSet::new()));
        let queue = Arc::clone(&pending_paths);

        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            if let Ok(event) = res {
                match event.kind {
                    EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_) => {
                        let mut guard = queue.lock();
                        for path in event.paths {
                            guard.insert(path);
                        }
                    }
                    _ => {}
                }
            }
        })?;

        watcher.watch(&dir, RecursiveMode::Recursive)?;

        Ok(Self {
            _watcher: watcher,
            pending_paths,
        })
    }

    /// Starts watching all relevant asset directories of `registry` (`overrides_dir`,
    /// `ai_cache_dir` if it exists, and `slots_path` parent if it exists).
    pub fn watch_registry(registry: &AssetRegistry) -> Result<Self, AssetError> {
        let mut instance = Self::new(registry.overrides_dir())?;
        if registry.ai_cache_dir().exists() {
            instance
                ._watcher
                .watch(registry.ai_cache_dir(), RecursiveMode::Recursive)?;
        }
        if let Some(slots_parent) = registry.slots_path().parent() {
            if slots_parent.exists() && slots_parent != registry.overrides_dir() {
                instance
                    ._watcher
                    .watch(slots_parent, RecursiveMode::NonRecursive)?;
            }
        }
        Ok(instance)
    }

    /// Drains all pending filesystem change events, hot-swaps affected slots in `registry`,
    /// and returns the deduplicated list of updated `slot_id`s.
    pub fn drain_changes(&self, registry: &mut AssetRegistry) -> Vec<String> {
        let paths: Vec<PathBuf> = {
            let mut guard = self.pending_paths.lock();
            std::mem::take(&mut *guard).into_iter().collect()
        };

        if paths.is_empty() {
            return Vec::new();
        }

        let mut updated = BTreeSet::new();
        let slots_norm = normalize_win_prefix(
            std::fs::canonicalize(registry.slots_path())
                .unwrap_or_else(|_| registry.slots_path().to_path_buf()),
        );

        for path in paths {
            let path_norm = normalize_win_prefix(
                std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone()),
            );
            if path_norm == slots_norm && registry.load_all().is_ok() {
                for id in registry.slot_ids() {
                    updated.insert(id.to_string());
                }
                continue;
            }
            if let Some(slot_id) = registry.reload_slot_from_path(&path) {
                updated.insert(slot_id);
            }
        }

        updated.into_iter().collect()
    }
}
