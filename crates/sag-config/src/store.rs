use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use sag_kernel::hash_bytes_u64;
use serde_json::{Map, Value};

use crate::baked::{BakedConfigTable, ConfigHandle, SagConfigBake};
use crate::types::{ConfigDocument, ConfigError, ConfigFieldDef, ConfigValue};

/// Default debounce window for high-frequency editor UI slider tweaks (`250 ms` per `TDD-001` / `TDD-003`).
pub const DEFAULT_SAVE_DEBOUNCE: Duration = Duration::from_millis(250);

/// Deterministic, schema-validated store of RON configuration documents paired with
/// an O(1) `.rodata`-compatible [`BakedConfigTable`] (`ConfigHandle(u16)`).
#[derive(Clone, Debug)]
pub struct ConfigStore {
    docs: BTreeMap<String, ConfigDocument>,
    root_dir: PathBuf,
    baked: BakedConfigTable,
    dirty_since: BTreeMap<String, Instant>,
    last_written_hashes: Arc<Mutex<BTreeMap<PathBuf, u64>>>,
}

impl ConfigStore {
    /// Creates an empty [`ConfigStore`] rooted at `root_dir`.
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            docs: BTreeMap::new(),
            root_dir: root_dir.into(),
            baked: BakedConfigTable::new(),
            dirty_since: BTreeMap::new(),
            last_written_hashes: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    /// Returns the configured directory path for `.ron` files.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Immutable access to the embedded [`BakedConfigTable`] (`ConfigHandle(u16)`).
    #[inline]
    pub fn baked(&self) -> &BakedConfigTable {
        &self.baked
    }

    /// Mutable access to the embedded [`BakedConfigTable`].
    #[inline]
    pub fn baked_mut(&mut self) -> &mut BakedConfigTable {
        &mut self.baked
    }

    /// Registers a `Pod` [`SagConfigBake`] struct into the embedded [`BakedConfigTable`] and syncs it.
    pub fn register_baked<T: SagConfigBake>(&mut self, default_val: T) -> ConfigHandle {
        let handle = self.baked.register_bakeable(default_val);
        self.sync_baked();
        handle
    }

    /// Synchronizes all registered `ConfigHandle(u16)` binary slots from the current RON documents.
    pub fn sync_baked(&mut self) {
        let docs_snapshot = self.clone_without_baked();
        self.baked.sync_from_store(&docs_snapshot);
    }

    /// Builds a deterministic `.rodata` [`BakedConfigTable`] covering every loaded [`ConfigDocument`]
    /// and field in sorted `(doc_name, field_name)` order (`sag build --release`, `sag-server`, `sag-gateway`).
    pub fn build_canonical_baked_table(&self) -> BakedConfigTable {
        let mut tbl = BakedConfigTable::new();
        for (doc_name, doc) in &self.docs {
            if doc.fields.is_empty() {
                let _ = tbl.register_pod(doc_name, 0.0f32, None);
                continue;
            }
            for (field_name, fdef) in &doc.fields {
                let key = format!("{doc_name}.{field_name}");
                match &fdef.value {
                    ConfigValue::Float(v) => {
                        let fv = (*v as f32).to_bits();
                        let canon = if fv == 0x8000_0000 { 0u32 } else { fv };
                        let _ = tbl.register_pod(&key, canon, None);
                    }
                    ConfigValue::Int(i) => {
                        let _ = tbl.register_pod(&key, *i, None);
                    }
                    ConfigValue::Bool(b) => {
                        let _ = tbl.register_pod(&key, u32::from(*b), None);
                    }
                    ConfigValue::Vec3(v) => {
                        let canon = [
                            if v[0] == 0.0 { 0.0 } else { v[0] },
                            if v[1] == 0.0 { 0.0 } else { v[1] },
                            if v[2] == 0.0 { 0.0 } else { v[2] },
                        ];
                        let _ = tbl.register_pod(&key, canon, None);
                    }
                    ConfigValue::String(s) => {
                        let _ = tbl.register_pod(&key, sag_kernel::hash_str_u64(s), None);
                    }
                }
            }
        }
        tbl
    }

    /// Returns the deterministic 64-bit `config_bake_hash` used by `sag-net` 2-RTT handshakes:
    /// prefers an explicitly loaded `.rodata` `BakedConfigTable` (`configs.sagcfg`) when non-empty,
    /// otherwise hashes [`Self::build_canonical_baked_table`] so uncooked dev clients/servers and
    /// cooked shipping builds produce the exact same hash!
    pub fn canonical_bake_hash(&self) -> u64 {
        if !self.baked.is_empty() {
            self.baked.bake_hash()
        } else {
            self.build_canonical_baked_table().bake_hash()
        }
    }

    fn clone_without_baked(&self) -> Self {
        Self {
            docs: self.docs.clone(),
            root_dir: self.root_dir.clone(),
            baked: BakedConfigTable::new(),
            dirty_since: BTreeMap::new(),
            last_written_hashes: Arc::clone(&self.last_written_hashes),
        }
    }

    /// Shared map of last engine-saved file content hashes so [`crate::ConfigWatcher`] suppresses self-reloads.
    pub(crate) fn last_written_hashes(&self) -> Arc<Mutex<BTreeMap<PathBuf, u64>>> {
        Arc::clone(&self.last_written_hashes)
    }

    /// Loads all `*.ron` files from `root_dir` (recursively) in deterministic sorted path order.
    ///
    /// Returns `Ok(0)` if `root_dir` does not exist yet.
    pub fn load_dir(&mut self) -> Result<usize, ConfigError> {
        if !self.root_dir.exists() {
            return Ok(0);
        }

        let mut ron_paths = Vec::new();
        collect_ron_files_recursive(&self.root_dir, &mut ron_paths)?;
        ron_paths.sort();

        let mut count = 0usize;
        for path in ron_paths {
            self.reload_file(&path)?;
            count += 1;
        }
        self.sync_baked();
        Ok(count)
    }

    /// Loads or reloads a single `.ron` configuration file into the store.
    ///
    /// Returns the loaded document's config name.
    pub fn reload_file(&mut self, path: &Path) -> Result<String, ConfigError> {
        let contents = std::fs::read_to_string(path)?;
        let mut loaded: ConfigDocument =
            ron::de::from_str(&contents).map_err(|e| ConfigError::Ron(e.to_string()))?;

        if loaded.name.is_empty() {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                loaded.name = stem.to_string();
            }
        }

        let name = loaded.name.clone();
        if let Some(existing) = self.docs.get_mut(&name) {
            existing.schema_version = loaded.schema_version;
            for (k, v) in loaded.fields {
                existing.fields.insert(k, v);
            }
        } else {
            self.docs.insert(name.clone(), loaded);
        }
        self.sync_baked();
        Ok(name)
    }

    /// Registers a default [`ConfigDocument`].
    ///
    /// If the document was already loaded from disk, existing fields (including
    /// `human_tuned` overrides) are preserved and only missing fields are added.
    pub fn register_default(&mut self, doc: ConfigDocument) {
        if let Some(existing) = self.docs.get_mut(&doc.name) {
            for (k, v) in doc.fields {
                existing.fields.entry(k).or_insert(v);
            }
        } else {
            self.docs.insert(doc.name.clone(), doc);
        }
        self.sync_baked();
    }

    /// Serializes the named config document atomically (`temp` + `rename`) as pretty,
    /// deterministic RON to `<root_dir>/<name>.ron`, recording its BLAKE3 hash for self-reload suppression.
    pub fn save_config(&self, name: &str) -> Result<(), ConfigError> {
        let doc = self
            .docs
            .get(name)
            .ok_or_else(|| ConfigError::NotFound(name.to_string()))?;

        std::fs::create_dir_all(&self.root_dir)?;
        let pretty = ron::ser::PrettyConfig::default();
        let encoded =
            ron::ser::to_string_pretty(doc, pretty).map_err(|e| ConfigError::Ron(e.to_string()))?;

        let path = self.root_dir.join(format!("{name}.ron"));
        let tmp_path = self
            .root_dir
            .join(format!(".{name}.ron.tmp.{}", std::process::id()));

        let content_hash = hash_bytes_u64(encoded.as_bytes());
        if let Ok(canon_dir) = std::fs::canonicalize(&self.root_dir) {
            self.last_written_hashes
                .lock()
                .insert(canon_dir.join(format!("{name}.ron")), content_hash);
        }
        self.last_written_hashes
            .lock()
            .insert(path.clone(), content_hash);

        std::fs::write(&tmp_path, &encoded)?;
        if std::fs::rename(&tmp_path, &path).is_err() {
            let _ = std::fs::remove_file(&path);
            if let Err(e) = std::fs::rename(&tmp_path, &path) {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(ConfigError::Io(e));
            }
        }
        Ok(())
    }

    /// Reads an `f32` value from a [`ConfigValue::Float`] field.
    pub fn get_f32(&self, config: &str, field: &str) -> Option<f32> {
        self.get_field(config, field)?.value.as_f32()
    }

    /// Reads an `f64` value from a [`ConfigValue::Float`] field.
    pub fn get_f64(&self, config: &str, field: &str) -> Option<f64> {
        self.get_field(config, field)?.value.as_f64()
    }

    /// Reads a `bool` value from a [`ConfigValue::Bool`] field.
    pub fn get_bool(&self, config: &str, field: &str) -> Option<bool> {
        self.get_field(config, field)?.value.as_bool()
    }

    /// Reads an `i64` value from a [`ConfigValue::Int`] field.
    pub fn get_i64(&self, config: &str, field: &str) -> Option<i64> {
        self.get_field(config, field)?.value.as_i64()
    }

    /// Reads a string slice from a [`ConfigValue::String`] field.
    pub fn get_string(&self, config: &str, field: &str) -> Option<&str> {
        self.get_field(config, field)?.value.as_str()
    }

    /// Reads a `[f32; 3]` value from a [`ConfigValue::Vec3`] field.
    pub fn get_vec3(&self, config: &str, field: &str) -> Option<[f32; 3]> {
        self.get_field(config, field)?.value.as_vec3()
    }

    /// Returns the full [`ConfigDocument`] for `name`, if present.
    pub fn get_doc(&self, name: &str) -> Option<&ConfigDocument> {
        self.docs.get(name)
    }

    /// Iterates over all config documents in deterministic name order.
    pub fn all_docs(&self) -> impl Iterator<Item = (&String, &ConfigDocument)> {
        self.docs.iter()
    }

    /// Applies a human-authored tweak to `config.field` in memory only (zero disk I/O),
    /// queuing `config` for a debounced atomic flush via [`Self::flush_dirty_debounced`].
    pub fn set_human_debounced(
        &mut self,
        config: &str,
        field: &str,
        value: ConfigValue,
    ) -> Result<(), ConfigError> {
        {
            let field_def = self.get_field_mut(config, field)?;
            field_def.validate(config, field, &value)?;
            field_def.value = value;
            field_def.human_tuned = true;
        }
        self.sync_baked();
        self.dirty_since.insert(config.to_string(), Instant::now());
        Ok(())
    }

    /// Atomically flushes any dirty configs whose last tweak occurred at least `debounce` ago.
    pub fn flush_dirty_debounced(&mut self, debounce: Duration) -> Result<Vec<String>, ConfigError> {
        if self.dirty_since.is_empty() || !self.root_dir.is_dir() {
            return Ok(Vec::new());
        }
        let now = Instant::now();
        let due: Vec<String> = self
            .dirty_since
            .iter()
            .filter(|&(_, &ts)| now.saturating_duration_since(ts) >= debounce)
            .map(|(name, _)| name.clone())
            .collect();

        for name in &due {
            self.save_config(name)?;
            self.dirty_since.remove(name);
        }
        Ok(due)
    }

    /// Atomically flushes all pending dirty configs immediately (e.g. on editor exit or PIE start).
    pub fn flush_all_dirty(&mut self) -> Result<Vec<String>, ConfigError> {
        let pending: Vec<String> = self.dirty_since.keys().cloned().collect();
        if !self.root_dir.is_dir() {
            self.dirty_since.clear();
            return Ok(Vec::new());
        }
        for name in &pending {
            self.save_config(name)?;
        }
        self.dirty_since.clear();
        Ok(pending)
    }

    /// Applies opt-in PC mod config overlays from `mods_root/<mod_id>/configs/*.ron` in sorted mod order.
    ///
    /// - When `allow_pc_mods` is `false` (ranked multiplayer or console targets), returns `Ok(0)`.
    /// - Every overridden field is strictly validated against the base schema's type and `[min, max]` bounds.
    /// - Mod overlays mutate only in-memory runtime + `BakedConfigTable` (updating `bake_hash()`) and never overwrite authored files.
    pub fn apply_mod_overlays(
        &mut self,
        mods_root: &Path,
        allow_pc_mods: bool,
    ) -> Result<usize, ConfigError> {
        if !allow_pc_mods || !mods_root.is_dir() {
            return Ok(0);
        }

        let mut mod_dirs = Vec::new();
        for entry in std::fs::read_dir(mods_root)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                mod_dirs.push(path);
            }
        }
        mod_dirs.sort();

        let mut applied_files = 0usize;
        for mod_dir in mod_dirs {
            let cfg_dir = mod_dir.join("configs");
            if !cfg_dir.is_dir() {
                continue;
            }
            let mut ron_paths = Vec::new();
            collect_ron_files_recursive(&cfg_dir, &mut ron_paths)?;
            ron_paths.sort();

            for ron_path in ron_paths {
                let raw = std::fs::read_to_string(&ron_path)?;
                let mut patch_doc: ConfigDocument =
                    ron::de::from_str(&raw).map_err(|e| ConfigError::Ron(e.to_string()))?;
                if patch_doc.name.is_empty() {
                    if let Some(stem) = ron_path.file_stem().and_then(|s| s.to_str()) {
                        patch_doc.name = stem.to_string();
                    }
                }

                let base_doc = self
                    .docs
                    .get_mut(&patch_doc.name)
                    .ok_or_else(|| ConfigError::NotFound(patch_doc.name.clone()))?;

                // Validate ALL fields in the mod file before mutating so partial broken mods never half-apply!
                for (field_name, patch_def) in &patch_doc.fields {
                    let base_field = base_doc.fields.get(field_name).ok_or_else(|| {
                        ConfigError::FieldNotFound {
                            config: patch_doc.name.clone(),
                            field: field_name.clone(),
                        }
                    })?;
                    base_field.validate(&patch_doc.name, field_name, &patch_def.value)?;
                }

                for (field_name, patch_def) in patch_doc.fields {
                    if let Some(base_field) = base_doc.fields.get_mut(&field_name) {
                        base_field.value = patch_def.value;
                    }
                }
                applied_files += 1;
            }
        }

        if applied_files > 0 {
            self.sync_baked();
        }
        Ok(applied_files)
    }

    /// Applies a human-authored tweak to `config.field`.
    ///
    /// Validates type and `[min, max]` bounds, stamps `human_tuned = true`,
    /// syncs [`BakedConfigTable`], and persists atomically to disk if `root_dir` exists.
    pub fn set_human(
        &mut self,
        config: &str,
        field: &str,
        value: ConfigValue,
    ) -> Result<(), ConfigError> {
        {
            let field_def = self.get_field_mut(config, field)?;
            field_def.validate(config, field, &value)?;
            field_def.value = value;
            field_def.human_tuned = true;
        }
        self.sync_baked();

        if self.root_dir.is_dir() {
            self.save_config(config)?;
        }
        Ok(())
    }

    /// Applies an AI-authored mutation to `config.field`.
    ///
    /// Rejects with [`ConfigError::HumanTunedLocked`] if `field.human_tuned` is
    /// `true` and `allow_lock_override` is `false`. Validates type and bounds,
    /// syncs [`BakedConfigTable`], and persists atomically to disk if `root_dir` exists.
    pub fn set_ai(
        &mut self,
        config: &str,
        field: &str,
        value: ConfigValue,
        allow_lock_override: bool,
    ) -> Result<(), ConfigError> {
        {
            let field_def = self.get_field_mut(config, field)?;
            if field_def.human_tuned && !allow_lock_override {
                return Err(ConfigError::HumanTunedLocked {
                    config: config.to_string(),
                    field: field.to_string(),
                });
            }
            field_def.validate(config, field, &value)?;
            field_def.value = value;
        }
        self.sync_baked();

        if self.root_dir.is_dir() {
            self.save_config(config)?;
        }
        Ok(())
    }

    /// Builds a compact JSON Schema + current values payload for `sag schema config <name>`.
    pub fn schema_json(&self, config: &str) -> Option<Value> {
        let doc = self.docs.get(config)?;
        let mut properties = Map::new();
        let mut values = Map::new();

        for (field_name, def) in &doc.fields {
            properties.insert(field_name.clone(), field_schema_json(def));
            values.insert(field_name.clone(), def.value.to_json());
        }

        Some(serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": doc.name,
            "schema_version": doc.schema_version,
            "type": "object",
            "properties": properties,
            "values": values,
        }))
    }

    fn get_field(&self, config: &str, field: &str) -> Option<&ConfigFieldDef> {
        self.docs.get(config)?.fields.get(field)
    }

    fn get_field_mut(
        &mut self,
        config: &str,
        field: &str,
    ) -> Result<&mut ConfigFieldDef, ConfigError> {
        let doc = self
            .docs
            .get_mut(config)
            .ok_or_else(|| ConfigError::NotFound(config.to_string()))?;
        doc.fields
            .get_mut(field)
            .ok_or_else(|| ConfigError::FieldNotFound {
                config: config.to_string(),
                field: field.to_string(),
            })
    }
}

fn collect_ron_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), std::io::Error> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_ron_files_recursive(&path, out)?;
        } else if path.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some("ron")
            && !path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('.'))
        {
            out.push(path);
        }
    }
    Ok(())
}

fn field_schema_json(def: &ConfigFieldDef) -> Value {
    let mut obj = Map::new();

    match &def.value {
        ConfigValue::Float(_) => {
            obj.insert("type".to_string(), Value::String("number".to_string()));
        }
        ConfigValue::Int(_) => {
            obj.insert("type".to_string(), Value::String("integer".to_string()));
        }
        ConfigValue::Bool(_) => {
            obj.insert("type".to_string(), Value::String("boolean".to_string()));
        }
        ConfigValue::String(_) => {
            obj.insert("type".to_string(), Value::String("string".to_string()));
        }
        ConfigValue::Vec3(_) => {
            obj.insert("type".to_string(), Value::String("array".to_string()));
            obj.insert(
                "items".to_string(),
                serde_json::json!({ "type": "number" }),
            );
            obj.insert("minItems".to_string(), serde_json::json!(3));
            obj.insert("maxItems".to_string(), serde_json::json!(3));
        }
    }

    obj.insert("value".to_string(), def.value.to_json());
    obj.insert("default".to_string(), def.default_value.to_json());

    if let Some(min) = def.min {
        obj.insert("minimum".to_string(), serde_json::json!(min));
    }
    if let Some(max) = def.max {
        obj.insert("maximum".to_string(), serde_json::json!(max));
    }
    if let Some(unit) = &def.unit {
        obj.insert("unit".to_string(), Value::String(unit.clone()));
    }

    obj.insert(
        "description".to_string(),
        Value::String(def.description.clone()),
    );
    obj.insert("human_tuned".to_string(), Value::Bool(def.human_tuned));

    Value::Object(obj)
}
