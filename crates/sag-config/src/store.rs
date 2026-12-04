use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::types::{ConfigDocument, ConfigError, ConfigFieldDef, ConfigValue};

/// Deterministic, schema-validated store of RON configuration documents.
#[derive(Clone, Debug)]
pub struct ConfigStore {
    docs: BTreeMap<String, ConfigDocument>,
    root_dir: PathBuf,
}

impl ConfigStore {
    /// Creates an empty [`ConfigStore`] rooted at `root_dir`.
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            docs: BTreeMap::new(),
            root_dir: root_dir.into(),
        }
    }

    /// Returns the configured directory path for `.ron` files.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Loads all `*.ron` files from `root_dir` in deterministic sorted path order.
    ///
    /// Returns `Ok(0)` if `root_dir` does not exist yet.
    pub fn load_dir(&mut self) -> Result<usize, ConfigError> {
        if !self.root_dir.exists() {
            return Ok(0);
        }

        let mut ron_paths = Vec::new();
        for entry in std::fs::read_dir(&self.root_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("ron") {
                ron_paths.push(path);
            }
        }
        ron_paths.sort();

        let mut count = 0usize;
        for path in ron_paths {
            self.reload_file(&path)?;
            count += 1;
        }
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
    }

    /// Serializes the named config document as pretty, deterministic RON to
    /// `<root_dir>/<name>.ron`.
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
        std::fs::write(path, encoded)?;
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

    /// Applies a human-authored tweak to `config.field`.
    ///
    /// Validates type and `[min, max]` bounds, stamps `human_tuned = true`,
    /// and persists to disk if `root_dir` exists on disk.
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

        if self.root_dir.is_dir() {
            self.save_config(config)?;
        }
        Ok(())
    }

    /// Applies an AI-authored mutation to `config.field`.
    ///
    /// Rejects with [`ConfigError::HumanTunedLocked`] if `field.human_tuned` is
    /// `true` and `allow_lock_override` is `false`. Validates type and bounds,
    /// and persists to disk if `root_dir` exists on disk.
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
