use crate::components::hash_str;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Reflected field data type for runtime schema inspection and live migration.
#[derive(Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Serialize, Deserialize)]
pub enum FieldKind {
    Bool,
    I32,
    U32,
    U64,
    F32,
    Vec3,
    Quat,
    Mat4,
    String,
    EntityId,
    Optional(Box<FieldKind>),
    Enum(Vec<String>),
    Custom(String),
}

impl FieldKind {
    fn hash_into(&self, hasher: &mut blake3::Hasher) {
        match self {
            FieldKind::Bool => {
                hasher.update(&[0]);
            }
            FieldKind::I32 => {
                hasher.update(&[1]);
            }
            FieldKind::U32 => {
                hasher.update(&[2]);
            }
            FieldKind::U64 => {
                hasher.update(&[3]);
            }
            FieldKind::F32 => {
                hasher.update(&[4]);
            }
            FieldKind::Vec3 => {
                hasher.update(&[5]);
            }
            FieldKind::Quat => {
                hasher.update(&[6]);
            }
            FieldKind::Mat4 => {
                hasher.update(&[7]);
            }
            FieldKind::String => {
                hasher.update(&[8]);
            }
            FieldKind::EntityId => {
                hasher.update(&[9]);
            }
            FieldKind::Optional(inner) => {
                hasher.update(&[10]);
                inner.hash_into(hasher);
            }
            FieldKind::Enum(variants) => {
                hasher.update(&[11]);
                hasher.update(&(variants.len() as u64).to_le_bytes());
                for v in variants {
                    hash_str(hasher, v);
                }
            }
            FieldKind::Custom(name) => {
                hasher.update(&[12]);
                hash_str(hasher, name);
            }
        }
    }
}

/// Reflected descriptor for a single component field.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct FieldDescriptor {
    pub name: String,
    pub kind: FieldKind,
    pub default_value: serde_json::Value,
    #[serde(default)]
    pub renamed_from: Option<String>,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub doc: String,
    #[serde(default)]
    pub byte_offset: u16,
    #[serde(default)]
    pub byte_size: u16,
    #[serde(default)]
    pub default_bytes: Vec<u8>,
}

impl FieldDescriptor {
    pub fn new(
        name: impl Into<String>,
        kind: FieldKind,
        default_value: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            kind,
            default_value,
            renamed_from: None,
            min: None,
            max: None,
            doc: String::new(),
            byte_offset: 0,
            byte_size: 0,
            default_bytes: Vec::new(),
        }
    }

    pub fn with_binary_layout(mut self, byte_offset: u16, byte_size: u16, default_bytes: Vec<u8>) -> Self {
        self.byte_offset = byte_offset;
        self.byte_size = byte_size;
        self.default_bytes = default_bytes;
        self
    }

    pub fn with_renamed_from(mut self, old_name: impl Into<String>) -> Self {
        self.renamed_from = Some(old_name.into());
        self
    }

    pub fn with_range(mut self, min: f64, max: f64) -> Self {
        self.min = Some(min);
        self.max = Some(max);
        self
    }

    pub fn with_doc(mut self, doc: impl Into<String>) -> Self {
        self.doc = doc.into();
        self
    }
}

/// First-class runtime schema for an ECS component, used by AI agents and hot-reload migration.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ComponentSchema {
    pub name: String,
    pub version: u32,
    pub fields: Vec<FieldDescriptor>,
    #[serde(default)]
    pub replicate: Option<String>,
}

impl ComponentSchema {
    pub fn new(name: impl Into<String>, version: u32, fields: Vec<FieldDescriptor>) -> Self {
        Self {
            name: name.into(),
            version,
            fields,
            replicate: None,
        }
    }

    /// Look up a field descriptor by name.
    pub fn field(&self, name: &str) -> Option<&FieldDescriptor> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Compute a deterministic 64-bit blake3 schema fingerprint covering component name,
    /// version, and ordered field names & types.
    pub fn schema_hash(&self) -> u64 {
        let mut hasher = blake3::Hasher::new();
        hash_str(&mut hasher, &self.name);
        hasher.update(&self.version.to_le_bytes());
        hasher.update(&(self.fields.len() as u64).to_le_bytes());
        for f in &self.fields {
            hash_str(&mut hasher, &f.name);
            f.kind.hash_into(&mut hasher);
            if let Some(ref old) = f.renamed_from {
                hasher.update(&[1]);
                hash_str(&mut hasher, old);
            } else {
                hasher.update(&[0]);
            }
        }
        let digest = hasher.finalize();
        let bytes = digest.as_bytes();
        u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])
    }
}

/// Summary report emitted when migrating live component records from an old schema to a new schema.
#[derive(Clone, Eq, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct MigrationReport {
    pub component_name: String,
    pub old_hash: u64,
    pub new_hash: u64,
    pub added_fields: Vec<String>,
    pub removed_fields: Vec<String>,
    pub renamed_fields: Vec<(String, String)>,
    pub incompatible_fields: Vec<String>,
    pub entities_migrated: usize,
}

/// Migrate a single JSON component object in-place from `old_schema` to `new_schema`.
///
/// Rules (per `TDD-004`):
/// - **Added** fields are populated with `FieldDescriptor::default_value`.
/// - **Removed** fields are dropped cleanly.
/// - **Renamed** fields (`renamed_from: Some(old)`) move the existing value if compatible.
/// - **Incompatible** type changes reset to the new default and record the field in `incompatible_fields`.
pub fn migrate_json_record(
    old_schema: &ComponentSchema,
    new_schema: &ComponentSchema,
    value: &mut serde_json::Value,
) -> MigrationReport {
    let mut report = MigrationReport {
        component_name: new_schema.name.clone(),
        old_hash: old_schema.schema_hash(),
        new_hash: new_schema.schema_hash(),
        added_fields: Vec::new(),
        removed_fields: Vec::new(),
        renamed_fields: Vec::new(),
        incompatible_fields: Vec::new(),
        entities_migrated: 0,
    };

    let Some(old_obj) = value.as_object() else {
        return report;
    };

    let mut new_obj = serde_json::Map::new();
    let mut consumed_old_names: BTreeSet<String> = BTreeSet::new();

    for new_field in &new_schema.fields {
        if let Some(old_name) = &new_field.renamed_from {
            if let Some(existing_val) = old_obj.get(old_name) {
                consumed_old_names.insert(old_name.clone());
                let compatible = old_schema
                    .field(old_name)
                    .map(|of| of.kind == new_field.kind)
                    .unwrap_or(true);
                if compatible {
                    new_obj.insert(new_field.name.clone(), existing_val.clone());
                    report
                        .renamed_fields
                        .push((old_name.clone(), new_field.name.clone()));
                } else {
                    new_obj.insert(new_field.name.clone(), new_field.default_value.clone());
                    report.incompatible_fields.push(new_field.name.clone());
                }
                continue;
            }
        }

        if let Some(existing_val) = old_obj.get(&new_field.name) {
            consumed_old_names.insert(new_field.name.clone());
            let compatible = old_schema
                .field(&new_field.name)
                .map(|of| of.kind == new_field.kind)
                .unwrap_or(true);
            if compatible {
                new_obj.insert(new_field.name.clone(), existing_val.clone());
            } else {
                new_obj.insert(new_field.name.clone(), new_field.default_value.clone());
                report.incompatible_fields.push(new_field.name.clone());
            }
        } else {
            new_obj.insert(new_field.name.clone(), new_field.default_value.clone());
            report.added_fields.push(new_field.name.clone());
        }
    }

    // Track removed fields in deterministic order (from old_schema first, then any extra keys).
    let mut seen_removed: BTreeSet<String> = BTreeSet::new();
    for old_field in &old_schema.fields {
        if !consumed_old_names.contains(&old_field.name) {
            seen_removed.insert(old_field.name.clone());
            report.removed_fields.push(old_field.name.clone());
        }
    }
    let mut extra_keys: Vec<&String> = old_obj
        .keys()
        .filter(|k| !consumed_old_names.contains(*k) && !seen_removed.contains(*k))
        .collect();
    extra_keys.sort();
    for k in extra_keys {
        report.removed_fields.push(k.clone());
    }

    *value = serde_json::Value::Object(new_obj);
    report.entities_migrated = 1;
    report
}

/// Deterministic registry of all active component schemas.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SchemaRegistry {
    schemas: BTreeMap<String, ComponentSchema>,
}

impl SchemaRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a `SchemaRegistry` pre-populated with all 8 core `sag-world` components.
    pub fn with_core_schemas() -> Self {
        let mut reg = Self::new();
        reg.register(ComponentSchema::new(
            "LocalTransform",
            1,
            vec![
                FieldDescriptor::new("position", FieldKind::Vec3, serde_json::json!([0.0, 0.0, 0.0])),
                FieldDescriptor::new(
                    "rotation",
                    FieldKind::Quat,
                    serde_json::json!([0.0, 0.0, 0.0, 1.0]),
                ),
                FieldDescriptor::new("scale", FieldKind::Vec3, serde_json::json!([1.0, 1.0, 1.0])),
            ],
        ));
        reg.register(ComponentSchema::new(
            "GlobalTransform",
            1,
            vec![FieldDescriptor::new(
                "matrix",
                FieldKind::Mat4,
                serde_json::json!([
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0
                ]),
            )],
        ));
        reg.register(ComponentSchema::new(
            "Velocity",
            1,
            vec![
                FieldDescriptor::new("linear", FieldKind::Vec3, serde_json::json!([0.0, 0.0, 0.0])),
                FieldDescriptor::new("angular", FieldKind::Vec3, serde_json::json!([0.0, 0.0, 0.0])),
            ],
        ));
        reg.register(ComponentSchema::new(
            "Health",
            1,
            vec![
                FieldDescriptor::new("current", FieldKind::F32, serde_json::json!(100.0)),
                FieldDescriptor::new("max", FieldKind::F32, serde_json::json!(100.0)),
            ],
        ));
        reg.register(ComponentSchema::new(
            "DashState",
            1,
            vec![
                FieldDescriptor::new("remaining_cd", FieldKind::F32, serde_json::json!(0.0)),
                FieldDescriptor::new("active_timer", FieldKind::F32, serde_json::json!(0.0)),
            ],
        ));
        reg.register(ComponentSchema::new(
            "PlayerControlled",
            1,
            vec![
                FieldDescriptor::new("move_speed", FieldKind::F32, serde_json::json!(6.0)),
                FieldDescriptor::new("jump_force", FieldKind::F32, serde_json::json!(7.5)),
                FieldDescriptor::new("grounded", FieldKind::Bool, serde_json::json!(false)),
            ],
        ));
        reg.register(ComponentSchema::new(
            "PhysicsBody",
            1,
            vec![
                FieldDescriptor::new(
                    "kind",
                    FieldKind::Enum(vec![
                        "Static".into(),
                        "Dynamic".into(),
                        "Kinematic".into(),
                    ]),
                    serde_json::json!("Static"),
                ),
                FieldDescriptor::new(
                    "collider",
                    FieldKind::Custom("ColliderSpec".into()),
                    serde_json::json!({"Box": {"half_extents": [0.5, 0.5, 0.5]}}),
                ),
                FieldDescriptor::new("ccd", FieldKind::Bool, serde_json::json!(false)),
            ],
        ));
        reg.register(ComponentSchema::new(
            "SemanticMeta",
            1,
            vec![
                FieldDescriptor::new("name", FieldKind::String, serde_json::json!("")),
                FieldDescriptor::new("role", FieldKind::String, serde_json::json!("")),
                FieldDescriptor::new("slot_id", FieldKind::String, serde_json::json!("")),
                FieldDescriptor::new(
                    "volume_id",
                    FieldKind::Optional(Box::new(FieldKind::String)),
                    serde_json::Value::Null,
                ),
                FieldDescriptor::new(
                    "blueprint_id",
                    FieldKind::Optional(Box::new(FieldKind::String)),
                    serde_json::Value::Null,
                ),
                FieldDescriptor::new(
                    "config_refs",
                    FieldKind::Custom("Vec<String>".into()),
                    serde_json::json!([]),
                ),
            ],
        ));
        reg
    }

    /// Register or replace a component schema, returning the previous schema if one existed.
    pub fn register(&mut self, schema: ComponentSchema) -> Option<ComponentSchema> {
        self.schemas.insert(schema.name.clone(), schema)
    }

    pub fn get(&self, name: &str) -> Option<&ComponentSchema> {
        self.schemas.get(name)
    }

    /// List all schemas in deterministic alphabetical order.
    pub fn list(&self) -> Vec<&ComponentSchema> {
        self.schemas.values().collect()
    }

    pub fn schema_hash(&self, name: &str) -> Option<u64> {
        self.schemas.get(name).map(ComponentSchema::schema_hash)
    }

    /// Combined deterministic hash across all registered schemas.
    pub fn registry_hash(&self) -> u64 {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(self.schemas.len() as u64).to_le_bytes());
        for (name, schema) in &self.schemas {
            hash_str(&mut hasher, name);
            hasher.update(&schema.schema_hash().to_le_bytes());
        }
        let digest = hasher.finalize();
        let b = digest.as_bytes();
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }

    /// Migrate a batch of live JSON component records to `new_schema` and register `new_schema`.
    pub fn migrate_batch(
        &mut self,
        new_schema: ComponentSchema,
        records: &mut [serde_json::Value],
    ) -> MigrationReport {
        let old_schema = self
            .schemas
            .get(&new_schema.name)
            .cloned()
            .unwrap_or_else(|| ComponentSchema::new(new_schema.name.clone(), 0, Vec::new()));

        let mut summary = MigrationReport {
            component_name: new_schema.name.clone(),
            old_hash: old_schema.schema_hash(),
            new_hash: new_schema.schema_hash(),
            ..MigrationReport::default()
        };

        for (i, rec) in records.iter_mut().enumerate() {
            let r = migrate_json_record(&old_schema, &new_schema, rec);
            if i == 0 {
                summary.added_fields = r.added_fields;
                summary.removed_fields = r.removed_fields;
                summary.renamed_fields = r.renamed_fields;
                summary.incompatible_fields = r.incompatible_fields;
            }
            summary.entities_migrated += r.entities_migrated;
        }

        self.register(new_schema);
        summary
    }
}

/// Direct byte-span copy instruction inside a binary [`ColumnPatchPlan`] (`OQ-004-10`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteCopySpan {
    pub src_offset: u16,
    pub dst_offset: u16,
    pub byte_len: u16,
}

/// Default byte fill instruction for newly added or reset fields inside [`ColumnPatchPlan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefaultFillSpan {
    pub dst_offset: u16,
    pub bytes: Vec<u8>,
}

/// Zero-JSON SIMD-friendly binary SoA column migration plan (`<= 0.5 ms` @ 10k entities, `TDD-004` §2 & §5).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnPatchPlan {
    pub component_name: String,
    pub src_elem_size: usize,
    pub dst_elem_size: usize,
    pub copy_spans: Vec<ByteCopySpan>,
    pub fill_spans: Vec<DefaultFillSpan>,
    pub report: MigrationReport,
}

impl ColumnPatchPlan {
    /// Compiles a binary byte-copy + default-fill migration plan between `old_schema` and `new_schema`.
    pub fn compile(
        old_schema: &ComponentSchema,
        new_schema: &ComponentSchema,
        src_elem_size: usize,
        dst_elem_size: usize,
    ) -> Self {
        let mut report = MigrationReport {
            component_name: new_schema.name.clone(),
            old_hash: old_schema.schema_hash(),
            new_hash: new_schema.schema_hash(),
            ..Default::default()
        };
        let mut copy_spans = Vec::new();
        let mut fill_spans = Vec::new();
        let mut consumed_old = BTreeSet::new();

        for nf in &new_schema.fields {
            let matched_old = nf
                .renamed_from
                .as_deref()
                .and_then(|old_name| old_schema.field(old_name).map(|f| (f, true)))
                .or_else(|| old_schema.field(&nf.name).map(|f| (f, false)));

            match matched_old {
                Some((of, was_renamed)) => {
                    consumed_old.insert(of.name.clone());
                    if of.kind == nf.kind && of.byte_size == nf.byte_size && nf.byte_size > 0 {
                        copy_spans.push(ByteCopySpan {
                            src_offset: of.byte_offset,
                            dst_offset: nf.byte_offset,
                            byte_len: nf.byte_size,
                        });
                        if was_renamed {
                            report.renamed_fields.push((of.name.clone(), nf.name.clone()));
                        }
                    } else {
                        report.incompatible_fields.push(nf.name.clone());
                        if nf.byte_size > 0 {
                            let bytes = if nf.default_bytes.len() == nf.byte_size as usize {
                                nf.default_bytes.clone()
                            } else {
                                vec![0u8; nf.byte_size as usize]
                            };
                            fill_spans.push(DefaultFillSpan {
                                dst_offset: nf.byte_offset,
                                bytes,
                            });
                        }
                    }
                }
                None => {
                    report.added_fields.push(nf.name.clone());
                    if nf.byte_size > 0 {
                        let bytes = if nf.default_bytes.len() == nf.byte_size as usize {
                            nf.default_bytes.clone()
                        } else {
                            vec![0u8; nf.byte_size as usize]
                        };
                        fill_spans.push(DefaultFillSpan {
                            dst_offset: nf.byte_offset,
                            bytes,
                        });
                    }
                }
            }
        }

        for of in &old_schema.fields {
            if !consumed_old.contains(&of.name) {
                report.removed_fields.push(of.name.clone());
            }
        }

        // Coalesce adjacent contiguous ByteCopySpans so unchanged struct prefixes copy in a single memcpy!
        copy_spans.sort_by_key(|s| s.dst_offset);
        let mut coalesced: Vec<ByteCopySpan> = Vec::with_capacity(copy_spans.len());
        for span in copy_spans {
            if let Some(last) = coalesced.last_mut() {
                if last.src_offset + last.byte_len == span.src_offset
                    && last.dst_offset + last.byte_len == span.dst_offset
                {
                    last.byte_len += span.byte_len;
                    continue;
                }
            }
            coalesced.push(span);
        }

        Self {
            component_name: new_schema.name.clone(),
            src_elem_size,
            dst_elem_size,
            copy_spans: coalesced,
            fill_spans,
            report,
        }
    }

    /// Migrates `row_count` contiguous SoA elements from `src_col` into `dst_col` with zero allocations.
    pub fn apply_to_column(&self, src_col: &[u8], dst_col: &mut [u8], row_count: usize) {
        assert!(src_col.len() >= row_count * self.src_elem_size);
        assert!(dst_col.len() >= row_count * self.dst_elem_size);

        dst_col[..row_count * self.dst_elem_size].fill(0);
        for row in 0..row_count {
            let s_base = row * self.src_elem_size;
            let d_base = row * self.dst_elem_size;
            for c in &self.copy_spans {
                let s0 = s_base + c.src_offset as usize;
                let d0 = d_base + c.dst_offset as usize;
                let len = c.byte_len as usize;
                dst_col[d0..d0 + len].copy_from_slice(&src_col[s0..s0 + len]);
            }
            for f in &self.fill_spans {
                let d0 = d_base + f.dst_offset as usize;
                dst_col[d0..d0 + f.bytes.len()].copy_from_slice(&f.bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_live_migration_add_remove_rename() {
        let old = ComponentSchema::new(
            "DashState",
            1,
            vec![
                FieldDescriptor::new("remaining_cd", FieldKind::F32, serde_json::json!(0.0)),
                FieldDescriptor::new("active_timer", FieldKind::F32, serde_json::json!(0.0)),
                FieldDescriptor::new("legacy_flag", FieldKind::Bool, serde_json::json!(false)),
            ],
        );
        let new = ComponentSchema::new(
            "DashState",
            2,
            vec![
                FieldDescriptor::new("cooldown_left", FieldKind::F32, serde_json::json!(0.0))
                    .with_renamed_from("remaining_cd"),
                FieldDescriptor::new("active_timer", FieldKind::F32, serde_json::json!(0.0)),
                FieldDescriptor::new("charges", FieldKind::U32, serde_json::json!(2)),
            ],
        );
        assert_ne!(old.schema_hash(), new.schema_hash());

        let mut record = serde_json::json!({
            "remaining_cd": 1.25,
            "active_timer": 0.15,
            "legacy_flag": true
        });
        let report = migrate_json_record(&old, &new, &mut record);
        assert_eq!(report.entities_migrated, 1);
        assert_eq!(report.added_fields, vec!["charges"]);
        assert_eq!(report.removed_fields, vec!["legacy_flag"]);
        assert_eq!(
            report.renamed_fields,
            vec![("remaining_cd".to_string(), "cooldown_left".to_string())]
        );
        assert!(report.incompatible_fields.is_empty());
        assert_eq!(record["cooldown_left"], serde_json::json!(1.25));
        assert_eq!(record["active_timer"], serde_json::json!(0.15));
        assert_eq!(record["charges"], serde_json::json!(2));
        assert!(record.get("legacy_flag").is_none());
    }
}
