//! Error types and build diagnostic models for `sag-plugins`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Concise compiler diagnostic extracted from `cargo --message-format=json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginBuildDiagnostic {
    /// Severity level (`"error"`, `"warning"`, `"note"`, `"help"`).
    pub level: String,
    /// Concise primary diagnostic message.
    pub message: String,
    /// Optional compiler error code (e.g. `"E0308"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Primary source file path, if reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// 1-based starting line number, if reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// 1-based starting column number, if reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column: Option<u32>,
    /// Optional human/AI-readable rendered snippet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered: Option<String>,
}

/// Errors returned by the hybrid WASM/Native plugin runtime and builder.
#[derive(Debug, Error)]
pub enum PluginError {
    /// WASM guest exhausted its per-tick fuel budget (e.g. infinite loop).
    #[error("WASM plugin exceeded per-tick fuel budget")]
    FuelExhausted,

    /// WASM guest trapped (panic, unreachable, memory limit violation, divide by zero, etc.).
    #[error("WASM plugin trapped: {0}")]
    Trap(String),

    /// WASM module failed to compile or instantiate.
    #[error("WASM compilation/instantiation failed: {0}")]
    Compile(String),

    /// WASM module did not export a required Sagittarius ABI symbol.
    #[error("WASM module missing required export '{0}'")]
    MissingExport(&'static str),

    /// WASM guest returned an invalid or out-of-bounds linear memory pointer.
    #[error("invalid WASM guest linear memory range: {0}")]
    InvalidGuestMemory(String),

    /// Candidate plugin failed the 60-tick forked-world hot-swap smoke test.
    #[error("plugin '{plugin}' failed hot-swap smoke test on tick {tick}: {reason}")]
    SmokeTestFailed {
        plugin: String,
        tick: u32,
        reason: String,
    },

    /// Incremental cargo build failed for a Tier-2 plugin crate.
    #[error(
        "plugin '{plugin}' build failed (exit_code={exit_code:?}, diagnostics={})",
        diagnostics.len()
    )]
    BuildFailed {
        plugin: String,
        exit_code: Option<i32>,
        diagnostics: Vec<PluginBuildDiagnostic>,
    },

    /// Invalid crate name provided to [`crate::builder::scaffold_plugin`].
    #[error(
        "invalid plugin name '{0}': must start with an ASCII letter and contain only ASCII alphanumeric, '_' or '-'"
    )]
    InvalidPluginName(String),

    /// Target plugin directory already exists.
    #[error("plugin already exists at '{0}'")]
    AlreadyExists(String),

    /// Underlying filesystem or process I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
