use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Typed value stored in a configuration field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ConfigValue {
    Float(f64),
    Int(i64),
    Bool(bool),
    String(String),
    Vec3([f32; 3]),
}

impl ConfigValue {
    /// Returns a human-readable type name for diagnostics and schema generation.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Float(_) => "Float",
            Self::Int(_) => "Int",
            Self::Bool(_) => "Bool",
            Self::String(_) => "String",
            Self::Vec3(_) => "Vec3",
        }
    }

    /// Returns `true` if `self` and `other` have the same variant.
    pub fn matches_type(&self, other: &Self) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
    }

    /// Extracts an `f32` if this value is [`ConfigValue::Float`].
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// Extracts an `f64` if this value is [`ConfigValue::Float`].
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// Extracts an `i64` if this value is [`ConfigValue::Int`].
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// Extracts a `bool` if this value is [`ConfigValue::Bool`].
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Extracts a `&str` if this value is [`ConfigValue::String`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extracts a `[f32; 3]` if this value is [`ConfigValue::Vec3`].
    pub fn as_vec3(&self) -> Option<[f32; 3]> {
        match self {
            Self::Vec3(v) => Some(*v),
            _ => None,
        }
    }

    /// Converts this value into a compact [`serde_json::Value`].
    pub fn to_json(&self) -> serde_json::Value {
        match self {
            Self::Float(v) => serde_json::json!(v),
            Self::Int(v) => serde_json::json!(v),
            Self::Bool(v) => serde_json::json!(v),
            Self::String(s) => serde_json::Value::String(s.clone()),
            Self::Vec3(v) => serde_json::json!([v[0], v[1], v[2]]),
        }
    }
}

/// Schema and runtime value definition for a single configuration field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfigFieldDef {
    pub value: ConfigValue,
    pub default_value: ConfigValue,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub human_tuned: bool,
}

impl ConfigFieldDef {
    /// Validates that `candidate` matches this field's type and `[min, max]` bounds.
    pub fn validate(&self, config: &str, field: &str, candidate: &ConfigValue) -> Result<(), ConfigError> {
        if !self.value.matches_type(candidate) {
            return Err(ConfigError::TypeMismatch {
                config: config.to_string(),
                field: field.to_string(),
                expected: self.value.type_name(),
                got: candidate.type_name(),
            });
        }

        match candidate {
            ConfigValue::Float(v) => self.check_numeric(config, field, *v)?,
            ConfigValue::Int(v) => self.check_numeric(config, field, *v as f64)?,
            ConfigValue::Vec3(arr) => {
                for component in arr {
                    self.check_numeric(config, field, f64::from(*component))?;
                }
            }
            ConfigValue::Bool(_) | ConfigValue::String(_) => {}
        }

        Ok(())
    }

    fn check_numeric(&self, config: &str, field: &str, v: f64) -> Result<(), ConfigError> {
        if v.is_nan() {
            return Err(ConfigError::OutOfRange {
                config: config.to_string(),
                field: field.to_string(),
                value: v,
                min: self.min,
                max: self.max,
            });
        }
        if let Some(min) = self.min {
            if v < min {
                return Err(ConfigError::OutOfRange {
                    config: config.to_string(),
                    field: field.to_string(),
                    value: v,
                    min: self.min,
                    max: self.max,
                });
            }
        }
        if let Some(max) = self.max {
            if v > max {
                return Err(ConfigError::OutOfRange {
                    config: config.to_string(),
                    field: field.to_string(),
                    value: v,
                    min: self.min,
                    max: self.max,
                });
            }
        }
        Ok(())
    }
}

/// Deterministic schema-validated configuration document serialized to RON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfigDocument {
    pub name: String,
    pub schema_version: u32,
    pub fields: BTreeMap<String, ConfigFieldDef>,
}

/// Errors produced by `sag-config` store, validation, and reload operations.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("config '{0}' not found")]
    NotFound(String),

    #[error("field '{field}' not found in config '{config}'")]
    FieldNotFound { config: String, field: String },

    #[error("type mismatch for '{config}.{field}': expected {expected}, got {got}")]
    TypeMismatch {
        config: String,
        field: String,
        expected: &'static str,
        got: &'static str,
    },

    #[error("value {value} out of range for '{config}.{field}' (min={min:?}, max={max:?})")]
    OutOfRange {
        config: String,
        field: String,
        value: f64,
        min: Option<f64>,
        max: Option<f64>,
    },

    #[error("field '{field}' in config '{config}' is human_tuned locked")]
    HumanTunedLocked { config: String, field: String },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("RON serialization/deserialization error: {0}")]
    Ron(String),
}
