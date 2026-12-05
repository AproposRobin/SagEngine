use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use parking_lot::Mutex;

use crate::cas::{AssetHandle, AssetId, CasStore};
use crate::cooker::{
    cook_audio_file, cook_mesh_data, cook_texture_file, import_glb_bundle, BackgroundAssetCooker,
    CookedAssetReady, CookedAudio, CookedMesh, CookedTexture,
};
use crate::error::AssetError;
use crate::mesh::MeshData;
use crate::object_bundle::{
    load_object_bundles_from_dir, AutoFitMode, ObjectBundleManifest,
};
use crate::proxy_gen::generate_proxy_mesh;
use crate::slots::{AssetSlot, AssetSlotManifest, AssetSource, OverridePolicy};
use crate::validator::{
    auto_fit_mesh_to_slot, auto_fit_mesh_with_mode, load_glb_override, validate_override_for_slot,
    validate_textures_for_slot, IssueSeverity, ValidationIssue, ValidationReport,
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
    let norm_path =
        normalize_win_prefix(std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()));
    let norm_base =
        normalize_win_prefix(std::fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf()));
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

/// Central runtime registry managing **v2.0 Object-Owned Bundles (`objects/<id>/archetype.ron`)**,
/// **`BLAKE3` Content-Addressed Storage (`CasStore`)**, and backwards-compatible `assets/slots.ron`
/// resolution (`HumanOverride > AiPlaceholder > ProceduralProxy`).
#[derive(Debug)]
pub struct AssetRegistry {
    project_root: PathBuf,
    objects_dir: PathBuf,
    slots_path: PathBuf,
    overrides_dir: PathBuf,
    ai_cache_dir: PathBuf,
    cas: Arc<CasStore>,
    manifest: AssetSlotManifest,
    bundles: BTreeMap<String, ObjectBundleManifest>,
    alias_to_bundle: BTreeMap<String, String>,
    meshes: BTreeMap<String, MeshData>,
    cooked_meshes: BTreeMap<String, AssetHandle<CookedMesh>>,
    cooked_textures: BTreeMap<String, AssetHandle<CookedTexture>>,
    cooked_audio: BTreeMap<String, AssetHandle<CookedAudio>>,
    reports: BTreeMap<String, ValidationReport>,
}

impl AssetRegistry {
    /// Creates a registry rooted at `root_dir` using standard Sagittarius v2.0 + v1 paths:
    /// - `<root_dir>/objects/<id>/archetype.ron`
    /// - `<root_dir>/.sag_cache/cooked/cas/`
    /// - `<root_dir>/assets/slots.ron` & `<root_dir>/assets/overrides`
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        let root = root_dir.into();
        let mut reg = Self::with_paths(
            root.join("assets").join("slots.ron"),
            root.join("assets").join("overrides"),
            root.join(".sag_cache").join("ai_art"),
        );
        reg.project_root = root.clone();
        reg.objects_dir = root.join("objects");
        reg.cas = Arc::new(CasStore::for_project(&root));
        reg
    }

    /// Creates a registry with explicit paths for the slot manifest, human overrides,
    /// and AI placeholder cache.
    pub fn with_paths(
        slots_path: PathBuf,
        overrides_dir: PathBuf,
        ai_cache_dir: PathBuf,
    ) -> Self {
        let root_guess = slots_path
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let objects_dir = if root_guess.as_os_str().is_empty() {
            PathBuf::from("objects")
        } else {
            root_guess.join("objects")
        };
        let cas = Arc::new(if root_guess.as_os_str().is_empty() {
            CasStore::new(PathBuf::new())
        } else {
            CasStore::for_project(&root_guess)
        });
        Self {
            project_root: root_guess,
            objects_dir,
            slots_path,
            overrides_dir,
            ai_cache_dir,
            cas,
            manifest: AssetSlotManifest::new(),
            bundles: BTreeMap::new(),
            alias_to_bundle: BTreeMap::new(),
            meshes: BTreeMap::new(),
            cooked_meshes: BTreeMap::new(),
            cooked_textures: BTreeMap::new(),
            cooked_audio: BTreeMap::new(),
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

    pub fn project_root(&self) -> &Path {
        &self.project_root
    }

    pub fn objects_dir(&self) -> &Path {
        &self.objects_dir
    }

    pub fn cas(&self) -> &Arc<CasStore> {
        &self.cas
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

    pub fn bundles(&self) -> &BTreeMap<String, ObjectBundleManifest> {
        &self.bundles
    }

    pub fn get_bundle(&self, id_or_alias: &str) -> Option<&ObjectBundleManifest> {
        let stripped = id_or_alias.strip_prefix("arch/").unwrap_or(id_or_alias);
        self.bundles.get(stripped).or_else(|| {
            let slug = self.alias_to_bundle.get(id_or_alias)?;
            self.bundles.get(slug)
        })
    }

    pub fn get_cooked_mesh(&self, id_or_alias: &str) -> Option<&AssetHandle<CookedMesh>> {
        let stripped = id_or_alias.strip_prefix("arch/").unwrap_or(id_or_alias);
        self.cooked_meshes.get(stripped).or_else(|| {
            let slug = self.alias_to_bundle.get(id_or_alias)?;
            self.cooked_meshes.get(slug)
        })
    }

    pub fn get_cooked_texture(&self, key: &str) -> Option<&AssetHandle<CookedTexture>> {
        self.cooked_textures.get(key)
    }

    /// Loads or cooks a project-relative texture file (e.g. `"assets/textures/rock_face_03/rock_face_03_diff_1k.jpg"`)
    /// into [`CasStore`] once, returning its deduplicated [`AssetHandle<CookedTexture>`].
    pub fn load_or_cook_project_texture(
        &mut self,
        rel_path: &str,
        srgb: bool,
    ) -> Option<&AssetHandle<CookedTexture>> {
        let key = format!("project:{rel_path}:{}", if srgb { "srgb" } else { "lin" });
        if !self.cooked_textures.contains_key(&key) {
            let full = self.project_root.join(rel_path);
            if full.is_file() {
                if let Ok(ctex) = cook_texture_file(&full, srgb) {
                    if let Ok(th) = self.cas.put_texture(ctex, false) {
                        self.cooked_textures.insert(key.clone(), th);
                    }
                }
            }
        }
        self.cooked_textures.get(&key)
    }

    /// Resolves the primary PBR [`MaterialSlot`] and cooked `(base_color, normal, orm)` texture handles
    /// for an `objects/<slug>/` bundle or `legacy_slot_alias` (supporting both external shared PBR textures
    /// and embedded `.glb` images).
    #[allow(clippy::type_complexity)]
    pub fn resolve_primary_material_textures(
        &self,
        id_or_alias: &str,
    ) -> Option<(
        &crate::MaterialSlot,
        Option<&AssetHandle<CookedTexture>>,
        Option<&AssetHandle<CookedTexture>>,
        Option<&AssetHandle<CookedTexture>>,
    )> {
        let bundle = self.get_bundle(id_or_alias)?;
        let slug = &bundle.archetype_id;
        let (mat_name, mat_slot) = bundle
            .assets
            .materials
            .get_key_value("default")
            .or_else(|| bundle.assets.materials.iter().next())?;

        let lookup_chan = |ch: &str, opt_ref: Option<&str>| -> Option<&AssetHandle<CookedTexture>> {
            let ext_key = format!("{slug}:{mat_name}:{ch}");
            if let Some(h) = self.cooked_textures.get(&ext_key) {
                return Some(h);
            }
            if let Some(r) = opt_ref {
                let emb_key = format!("{slug}:{r}");
                if let Some(h) = self.cooked_textures.get(&emb_key) {
                    return Some(h);
                }
            }
            None
        };

        let base_h = lookup_chan("base_color", mat_slot.base_color_tex.as_deref());
        let norm_h = lookup_chan("normal", mat_slot.normal_tex.as_deref());
        let orm_h = lookup_chan("orm", mat_slot.orm_tex.as_deref());
        Some((mat_slot, base_h, norm_h, orm_h))
    }

    pub fn get_cooked_audio(&self, key: &str) -> Option<&AssetHandle<CookedAudio>> {
        self.cooked_audio.get(key)
    }

    /// Loads both `assets/slots.ron` (if present) and v2.0 `objects/*/archetype.ron` bundles!
    pub fn load_all(&mut self) -> Result<(), AssetError> {
        let has_slots = self.slots_path.is_file();
        let has_objects = self.objects_dir.is_dir();
        if !has_slots && !has_objects {
            // Preserve original error behavior if called explicitly on a missing `slots.ron`.
            self.load_manifest()?;
        }
        if has_slots {
            self.load_manifest()?;
            self.scan_overrides();
        }
        if has_objects {
            self.load_object_bundles(false)?;
        }
        Ok(())
    }

    /// Loads `objects/*/archetype.ron` bundles and cooks/deduplicates their assets in [`CasStore`].
    pub fn load_object_bundles(&mut self, persist_cas_disk: bool) -> Result<Vec<String>, AssetError> {
        let loaded = load_object_bundles_from_dir(&self.objects_dir)?;
        let mut slugs = Vec::with_capacity(loaded.len());
        for (slug, bundle) in loaded {
            self.upsert_bundle_in_memory(bundle, persist_cas_disk)?;
            slugs.push(slug);
        }
        Ok(slugs)
    }

    /// Removes an `ObjectBundleManifest` and its derived in-memory slot/mesh handles (`DeleteArchetype`).
    pub fn remove_bundle_in_memory(&mut self, slug: &str) -> bool {
        if let Some(removed) = self.bundles.remove(slug) {
            if let Some(ref alias) = removed.legacy_slot_alias {
                self.alias_to_bundle.remove(alias);
            }
            self.manifest.slots.remove(slug);
            self.meshes.remove(slug);
            self.cooked_meshes.remove(slug);
            self.reports.remove(slug);
            let prefix = format!("{slug}:");
            self.cooked_textures.retain(|k, _| !k.starts_with(&prefix));
            self.cooked_audio.retain(|k, _| !k.starts_with(&prefix));
            true
        } else {
            false
        }
    }

    /// Upserts a v2.0 `ObjectBundleManifest` in memory (and optionally cooks CAS blobs to disk).
    pub fn upsert_bundle_in_memory(
        &mut self,
        mut bundle: ObjectBundleManifest,
        persist_cas_disk: bool,
    ) -> Result<AssetId, AssetError> {
        let slug = bundle.archetype_id.clone();
        let slot = bundle.to_asset_slot();

        if let Some(ref alias) = bundle.legacy_slot_alias {
            self.alias_to_bundle.insert(alias.clone(), slug.clone());
            self.manifest.slots.entry(alias.clone()).or_insert_with(|| slot.clone());
        }
        self.manifest.slots.insert(slug.clone(), slot.clone());

        let bundle_dir = self.objects_dir.join(&slug);
        let fallback_color = slot.semantic_role.proxy_rgba();
        let resolved_mesh: MeshData;
        let mut resolved_cooked: Option<CookedMesh> = None;
        let mut report: ValidationReport;

        if bundle.override_policy != OverridePolicy::ProxyOnly {
            let override_candidate = bundle
                .assets
                .mesh
                .override_file
                .as_deref()
                .map(|rel| bundle_dir.join(rel))
                .filter(|p| p.is_file())
                .or_else(|| {
                    let def_glb = bundle_dir.join("overrides").join("mesh.glb");
                    def_glb.is_file().then_some(def_glb)
                });

            if let Some(glb_path) = override_candidate {
                if let Ok(mut imported) = import_glb_bundle(&glb_path, fallback_color) {
                    let mut r = validate_override_for_slot(&slug, &slot, &imported.mesh);
                    validate_textures_for_slot(
                        slot.budgets.max_tex_dim,
                        &imported.embedded_textures,
                        &mut r,
                    );
                    for (tname, ctex) in imported.embedded_textures {
                        if let Ok(th) = self.cas.put_texture(ctex, persist_cas_disk) {
                            self.cooked_textures.insert(format!("{slug}:{tname}"), th);
                        }
                    }
                    if bundle.assets.materials.is_empty() && !imported.materials.is_empty() {
                        bundle.assets.materials = imported.materials;
                    }
                    imported.mesh.source = AssetSource::HumanOverride(glb_path);
                    resolved_mesh = imported.mesh;
                    resolved_cooked = Some(imported.cooked_mesh);
                    report = r;
                } else {
                    let proxy = generate_proxy_mesh(&slot);
                    report = validate_override_for_slot(&slug, &slot, &proxy);
                    report.valid = false;
                    report.issues.insert(
                        0,
                        ValidationIssue {
                            severity: IssueSeverity::Error,
                            code: "BUNDLE_OVERRIDE_LOAD_FAILED".to_string(),
                            message: "failed to import bundle glTF override; using proxy".into(),
                        },
                    );
                    resolved_mesh = proxy;
                }
            } else {
                let proxy = generate_proxy_mesh(&slot);
                report = validate_override_for_slot(&slug, &slot, &proxy);
                resolved_mesh = proxy;
            }
        } else {
            let proxy = generate_proxy_mesh(&slot);
            report = validate_override_for_slot(&slug, &slot, &proxy);
            resolved_mesh = proxy;
        }

        // Cook external material textures & audio overrides into CAS (deduplicating shared files across archetypes!).
        let mut mat_textures = BTreeMap::new();
        for (mat_name, mat) in &bundle.assets.materials {
            let tex_refs = [
                ("base_color", mat.base_color_tex.as_deref(), true),
                ("normal", mat.normal_tex.as_deref(), false),
                ("orm", mat.orm_tex.as_deref(), false),
                ("emissive", mat.emissive_tex.as_deref(), true),
            ];
            for (ch, opt_rel, srgb) in tex_refs {
                if let Some(rel) = opt_rel {
                    if rel.starts_with("embedded_tex_") {
                        continue;
                    }
                    let local_candidate = bundle_dir.join(rel);
                    let tex_path = if local_candidate.is_file() {
                        local_candidate
                    } else {
                        self.project_root.join(rel)
                    };
                    if tex_path.is_file() {
                        if let Ok(ctex) = cook_texture_file(&tex_path, srgb) {
                            mat_textures.insert(format!("{mat_name}.{ch}"), ctex.clone());
                            if let Ok(th) = self.cas.put_texture(ctex, persist_cas_disk) {
                                self.cooked_textures
                                    .insert(format!("{slug}:{mat_name}:{ch}"), th);
                            }
                        }
                    }
                }
            }
        }
        if !mat_textures.is_empty() {
            validate_textures_for_slot(slot.budgets.max_tex_dim, &mat_textures, &mut report);
        }

        for (aud_slot_name, aud_slot) in &bundle.assets.audio {
            if let Some(ref rel) = aud_slot.override_file {
                let aud_path = bundle_dir.join(rel);
                if aud_path.is_file() {
                    if let Ok(caud) = cook_audio_file(&aud_path) {
                        if let Ok(ah) = self.cas.put_audio(caud, persist_cas_disk) {
                            self.cooked_audio
                                .insert(format!("{slug}:{aud_slot_name}"), ah);
                        }
                    }
                }
            }
        }

        let mesh = resolved_mesh;
        let cooked = match resolved_cooked {
            Some(cm) => cm,
            None => cook_mesh_data(&mesh)?,
        };
        let handle = self.cas.put_mesh(cooked, persist_cas_disk)?;
        let mesh_id = handle.id();

        if let Some(ref alias) = bundle.legacy_slot_alias {
            self.meshes.insert(alias.clone(), mesh.clone());
            self.cooked_meshes.insert(alias.clone(), handle.clone());
            self.reports.insert(alias.clone(), report.clone());
        }
        self.meshes.insert(slug.clone(), mesh);
        self.cooked_meshes.insert(slug.clone(), handle);
        self.reports.insert(slug.clone(), report);
        self.bundles.insert(slug, bundle);

        Ok(mesh_id)
    }

    /// Loads `assets/slots.ron` from disk without scanning overrides yet.
    pub fn load_manifest(&mut self) -> Result<(), AssetError> {
        self.manifest = AssetSlotManifest::load_from_file(&self.slots_path)?;
        self.meshes.clear();
        self.cooked_meshes.clear();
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
    /// updating the cached mesh, cooked CAS mesh handle, and validation report.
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
                        if let Ok(cm) = cook_mesh_data(&mesh) {
                            if let Ok(h) = self.cas.put_mesh(cm, false) {
                                self.cooked_meshes.insert(slot_id.to_string(), h);
                            }
                        }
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
                        if let Ok(cm) = cook_mesh_data(&mesh) {
                            if let Ok(h) = self.cas.put_mesh(cm, false) {
                                self.cooked_meshes.insert(slot_id.to_string(), h);
                            }
                        }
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
        if let Ok(cm) = cook_mesh_data(&mesh) {
            if let Ok(h) = self.cas.put_mesh(cm, false) {
                self.cooked_meshes.insert(slot_id.to_string(), h);
            }
        }
        self.meshes.insert(slot_id.to_string(), mesh);
        self.reports.insert(slot_id.to_string(), report);
        Ok(AssetSource::ProceduralProxy)
    }

    /// Re-resolves whichever slot or `objects/<slug>/` bundle corresponds to `changed_path`.
    pub fn reload_slot_from_path(&mut self, changed_path: &Path) -> Option<String> {
        if let Some(rel) = strip_prefix_robust(changed_path, &self.objects_dir) {
            if let Some(std::path::Component::Normal(slug_os)) = rel.components().next() {
                let slug = slug_os.to_string_lossy().into_owned();
                let manifest_path = self.objects_dir.join(&slug).join("archetype.ron");
                if manifest_path.is_file() {
                    if let Ok(bundle) = ObjectBundleManifest::load_from_file(&manifest_path) {
                        if self.upsert_bundle_in_memory(bundle, false).is_ok() {
                            return Some(slug);
                        }
                    }
                }
            }
        }
        let slot_id = path_to_slot_id(changed_path, &self.overrides_dir, &self.manifest)
            .or_else(|| path_to_slot_id(changed_path, &self.ai_cache_dir, &self.manifest))?;
        self.resolve_slot(&slot_id).ok()?;
        Some(slot_id)
    }

    /// Applies Auto-Fit to the currently cached mesh for `slot_id` (defaulting to aspect-preserving
    /// [`AutoFitMode::UniformPreserveAspect`] for v2.0 `objects/<slug>/` bundles per `OQ-15` / `TDD-005` §6.2,
    /// and mirroring any `legacy_slot_alias` entries in sync) and updates its cached [`ValidationReport`].
    pub fn auto_fit_slot(&mut self, slot_id: &str) -> Result<ValidationReport, AssetError> {
        let stripped = slot_id.strip_prefix("arch/").unwrap_or(slot_id);
        let bundle_mode = self
            .bundles
            .get(stripped)
            .or_else(|| {
                let slug = self.alias_to_bundle.get(slot_id)?;
                self.bundles.get(slug)
            })
            .map(|b| b.assets.mesh.auto_fit_mode);
        if let Some(mode) = bundle_mode {
            return self.auto_fit_with_mode(slot_id, mode);
        }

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
        if let Ok(cm) = cook_mesh_data(mesh) {
            if let Ok(h) = self.cas.put_mesh(cm, false) {
                self.cooked_meshes.insert(slot_id.to_string(), h);
            }
        }
        let report = validate_override_for_slot(slot_id, slot, mesh);
        self.reports.insert(slot_id.to_string(), report.clone());
        Ok(report)
    }

    /// Applies v2.0 Auto-Fit (`UniformPreserveAspect` default) to an `objects/<slug>/` bundle or slot,
    /// keeping both `slug` and `legacy_slot_alias` cached meshes/handles/reports synchronized.
    pub fn auto_fit_with_mode(
        &mut self,
        slot_id: &str,
        mode: AutoFitMode,
    ) -> Result<ValidationReport, AssetError> {
        let stripped = slot_id.strip_prefix("arch/").unwrap_or(slot_id);
        let resolved_key = if self.meshes.contains_key(slot_id) {
            slot_id.to_string()
        } else if self.meshes.contains_key(stripped) {
            stripped.to_string()
        } else if let Some(slug) = self.alias_to_bundle.get(slot_id) {
            slug.clone()
        } else {
            return Err(AssetError::SlotNotFound(slot_id.to_string()));
        };

        let slot = self
            .manifest
            .slots
            .get(&resolved_key)
            .cloned()
            .ok_or_else(|| AssetError::SlotNotFound(slot_id.to_string()))?;
        let fitted_mesh = {
            let mesh = self
                .meshes
                .get_mut(&resolved_key)
                .ok_or_else(|| AssetError::SlotNotFound(slot_id.to_string()))?;
            auto_fit_mesh_with_mode(&slot, mesh, mode);
            mesh.clone()
        };
        let cooked_handle = cook_mesh_data(&fitted_mesh)
            .ok()
            .and_then(|cm| self.cas.put_mesh(cm, false).ok());
        let report = validate_override_for_slot(&resolved_key, &slot, &fitted_mesh);
        if let Some(ref h) = cooked_handle {
            self.cooked_meshes.insert(resolved_key.clone(), h.clone());
        }
        self.reports.insert(resolved_key.clone(), report.clone());

        // Sync companion bundle slug <-> legacy_slot_alias if paired!
        let companion = if let Some(b) = self.bundles.get(&resolved_key) {
            b.legacy_slot_alias.clone()
        } else {
            self.alias_to_bundle.get(&resolved_key).cloned()
        };
        if let Some(comp_key) = companion {
            self.meshes.insert(comp_key.clone(), fitted_mesh);
            if let Some(h) = cooked_handle {
                self.cooked_meshes.insert(comp_key.clone(), h);
            }
            self.reports.insert(comp_key, report.clone());
        }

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
        if let Ok(cm) = cook_mesh_data(&mesh) {
            if let Ok(h) = self.cas.put_mesh(cm, false) {
                self.cooked_meshes.insert(slot_id.to_string(), h);
            }
        }
        self.meshes.insert(slot_id.to_string(), mesh);
        self.reports.insert(slot_id.to_string(), report);
        Ok(())
    }

    pub fn get_mesh(&self, slot_id: &str) -> Option<&MeshData> {
        let stripped = slot_id.strip_prefix("arch/").unwrap_or(slot_id);
        self.meshes
            .get(slot_id)
            .or_else(|| self.meshes.get(stripped))
            .or_else(|| {
                let slug = self.alias_to_bundle.get(slot_id)?;
                self.meshes.get(slug)
            })
            .or_else(|| {
                // Allow `slot://env/courtyard_pillar` <-> `courtyard_pillar` tail lookup
                let tail = slot_id.rsplit('/').next()?;
                self.meshes.get(tail)
            })
    }

    pub fn get_report(&self, slot_id: &str) -> Option<&ValidationReport> {
        let stripped = slot_id.strip_prefix("arch/").unwrap_or(slot_id);
        self.reports
            .get(slot_id)
            .or_else(|| self.reports.get(stripped))
            .or_else(|| {
                let slug = self.alias_to_bundle.get(slot_id)?;
                self.reports.get(slug)
            })
    }

    pub fn get_slot(&self, slot_id: &str) -> Option<&AssetSlot> {
        let stripped = slot_id.strip_prefix("arch/").unwrap_or(slot_id);
        self.manifest.slots.get(slot_id).or_else(|| self.manifest.slots.get(stripped))
    }

    pub fn slot_ids(&self) -> impl Iterator<Item = &str> {
        self.manifest.slots.keys().map(String::as_str)
    }

    /// Applies pre-cooked tickets drained from [`BackgroundAssetCooker`] in `< 0.05 ms` on the main thread!
    pub fn apply_cooked_tickets(&mut self, tickets: Vec<CookedAssetReady>) -> Vec<String> {
        let mut updated = BTreeSet::new();
        for ticket in tickets {
            match ticket {
                CookedAssetReady::Mesh {
                    source_path,
                    bundle,
                    handle,
                } => {
                    if let Some(rel) = strip_prefix_robust(&source_path, &self.objects_dir) {
                        if let Some(std::path::Component::Normal(slug_os)) = rel.components().next()
                        {
                            let slug = slug_os.to_string_lossy().into_owned();
                            if let Some(slot) = self.manifest.slots.get(&slug).cloned() {
                                let report = validate_override_for_slot(&slug, &slot, &bundle.mesh);
                                if let Some(alias) = self
                                    .bundles
                                    .get(&slug)
                                    .and_then(|b| b.legacy_slot_alias.clone())
                                {
                                    self.meshes.insert(alias.clone(), bundle.mesh.clone());
                                    self.cooked_meshes.insert(alias.clone(), handle.clone());
                                    self.reports.insert(alias, report.clone());
                                }
                                self.meshes.insert(slug.clone(), bundle.mesh);
                                self.cooked_meshes.insert(slug.clone(), handle);
                                self.reports.insert(slug.clone(), report);
                                updated.insert(slug);
                                continue;
                            }
                        }
                    }
                    if let Some(slot_id) =
                        path_to_slot_id(&source_path, &self.overrides_dir, &self.manifest)
                    {
                        if let Some(slot) = self.manifest.slots.get(&slot_id).cloned() {
                            let report = validate_override_for_slot(&slot_id, &slot, &bundle.mesh);
                            self.meshes.insert(slot_id.clone(), bundle.mesh);
                            self.cooked_meshes.insert(slot_id.clone(), handle);
                            self.reports.insert(slot_id.clone(), report);
                            updated.insert(slot_id);
                        }
                    }
                }
                CookedAssetReady::Texture {
                    source_path,
                    handle,
                } => {
                    let key = source_path.to_string_lossy().into_owned();
                    self.cooked_textures.insert(key.clone(), handle);
                    updated.insert(key);
                }
                CookedAssetReady::Audio {
                    source_path,
                    handle,
                } => {
                    let key = source_path.to_string_lossy().into_owned();
                    self.cooked_audio.insert(key.clone(), handle);
                    updated.insert(key);
                }
                CookedAssetReady::ManifestChanged { source_path } => {
                    if let Some(id) = self.reload_slot_from_path(&source_path) {
                        updated.insert(id);
                    }
                }
            }
        }
        updated.into_iter().collect()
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

/// Non-blocking filesystem watcher over `objects/`, `assets/overrides/`, and AI cache paths,
/// optionally paired with a `100 ms`-debounced [`BackgroundAssetCooker`] worker (`OQ-13`).
pub struct AssetOverrideWatcher {
    _watcher: RecommendedWatcher,
    pending_paths: Arc<Mutex<BTreeSet<PathBuf>>>,
    bg_cooker: Option<BackgroundAssetCooker>,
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
            bg_cooker: None,
        })
    }

    /// Starts watching `registry` with a `100 ms`-debounced off-thread [`BackgroundAssetCooker`]
    /// so `.glb`/`.ktx2`/`.wav` cooking never blocks the main engine thread!
    pub fn watch_registry_async(
        registry: &AssetRegistry,
        debounce: Duration,
    ) -> Result<Self, AssetError> {
        let mut instance = Self::watch_registry(registry)?;
        let mut dirs = Vec::new();
        if registry.overrides_dir().exists() {
            dirs.push(registry.overrides_dir().to_path_buf());
        }
        if registry.objects_dir().exists() {
            dirs.push(registry.objects_dir().to_path_buf());
        }
        if registry.ai_cache_dir().exists() {
            dirs.push(registry.ai_cache_dir().to_path_buf());
        }
        let cooker = BackgroundAssetCooker::start(&dirs, Arc::clone(registry.cas()), debounce)?;
        instance.bg_cooker = Some(cooker);
        Ok(instance)
    }

    /// Starts watching all relevant existing asset directories of `registry` (`objects_dir`,
    /// `overrides_dir`, `ai_cache_dir`, and `slots_path` parent) without creating missing dirs.
    pub fn watch_registry(registry: &AssetRegistry) -> Result<Self, AssetError> {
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

        if registry.overrides_dir().exists() {
            watcher.watch(registry.overrides_dir(), RecursiveMode::Recursive)?;
        }
        if registry.objects_dir().exists() {
            watcher.watch(registry.objects_dir(), RecursiveMode::Recursive)?;
        }
        if registry.ai_cache_dir().exists() {
            watcher.watch(registry.ai_cache_dir(), RecursiveMode::Recursive)?;
        }
        if let Some(slots_parent) = registry.slots_path().parent() {
            if slots_parent.exists() && slots_parent != registry.overrides_dir() {
                watcher.watch(slots_parent, RecursiveMode::NonRecursive)?;
            }
        }
        Ok(Self {
            _watcher: watcher,
            pending_paths,
            bg_cooker: None,
        })
    }

    /// Drains all pending filesystem change events (preferring ready background-cooked tickets when
    /// `watch_registry_async` is active), hot-swaps affected slots, and returns updated IDs.
    pub fn drain_changes(&self, registry: &mut AssetRegistry) -> Vec<String> {
        if let Some(ref cooker) = self.bg_cooker {
            // Clear duplicate raw watcher paths handled by background cooker.
            self.pending_paths.lock().clear();
            let tickets = cooker.drain_ready();
            if tickets.is_empty() {
                return Vec::new();
            }
            return registry.apply_cooked_tickets(tickets);
        }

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
