//! Incremental `wasm32-unknown-unknown` plugin builder and Tier-2 crate scaffolder.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{PluginBuildDiagnostic, PluginError};

/// Result of a successful incremental WASM plugin build.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PluginBuildOutput {
    /// Crate/plugin name built.
    pub plugin_name: String,
    /// Path to the produced `.wasm` binary inside the target cache directory.
    pub wasm_path: PathBuf,
    /// Compiled `.wasm` bytes ready for [`crate::WasmPluginInstance`] or hot-swap.
    #[serde(skip)]
    pub wasm_bytes: Vec<u8>,
    /// Deterministic BLAKE3 digest of `wasm_bytes`.
    pub wasm_hash: [u8; 32],
    /// Wall-clock compilation time in milliseconds.
    pub elapsed_ms: u64,
    /// Non-fatal warnings or notes emitted by rustc during compilation.
    pub diagnostics: Vec<PluginBuildDiagnostic>,
}

/// Incremental `cargo` driver that compiles Tier-2 plugin crates to `wasm32-unknown-unknown`
/// using a shared warm target cache directory.
#[derive(Clone, Debug)]
pub struct IncrementalWasmBuilder {
    cache_dir: PathBuf,
}

impl IncrementalWasmBuilder {
    /// Creates a new builder storing build artifacts in `cache_dir` (e.g. `.sag_cache/target`).
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
        }
    }

    /// Returns the shared Cargo target cache directory.
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Compiles the plugin crate rooted at `plugin_dir` to `wasm32-unknown-unknown` in release mode.
    pub fn build_plugin(&self, plugin_dir: &Path) -> Result<PluginBuildOutput, PluginError> {
        let manifest_path = plugin_dir.join("Cargo.toml");
        if !manifest_path.is_file() {
            return Err(PluginError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("plugin manifest not found: {}", manifest_path.display()),
            )));
        }

        let plugin_name = read_package_name(&manifest_path).unwrap_or_else(|| {
            plugin_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("plugin")
                .to_string()
        });

        std::fs::create_dir_all(&self.cache_dir)?;

        let started = Instant::now();
        let output = Command::new("cargo")
            .arg("build")
            .arg("--manifest-path")
            .arg(&manifest_path)
            .arg("--target")
            .arg("wasm32-unknown-unknown")
            .arg("--release")
            .arg("--target-dir")
            .arg(&self.cache_dir)
            .arg("--message-format=json")
            .output()?;
        let elapsed_ms = started.elapsed().as_millis() as u64;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let (mut diagnostics, artifact_wasm) = parse_cargo_json_messages(&stdout);

        if !output.status.success() {
            if diagnostics.is_empty() {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                if !stderr.is_empty() {
                    diagnostics.push(PluginBuildDiagnostic {
                        level: "error".to_string(),
                        message: stderr,
                        code: None,
                        file: None,
                        line: None,
                        column: None,
                        rendered: None,
                    });
                }
            }
            return Err(PluginError::BuildFailed {
                plugin: plugin_name,
                exit_code: output.status.code(),
                diagnostics,
            });
        }

        let wasm_path = artifact_wasm.unwrap_or_else(|| {
            let file_stem = plugin_name.replace('-', "_");
            self.cache_dir
                .join("wasm32-unknown-unknown")
                .join("release")
                .join(format!("{file_stem}.wasm"))
        });

        let wasm_bytes = std::fs::read(&wasm_path)?;
        let wasm_hash = *blake3::hash(&wasm_bytes).as_bytes();

        tracing::info!(
            plugin = %plugin_name,
            elapsed_ms,
            bytes = wasm_bytes.len(),
            wasm_path = %wasm_path.display(),
            "built Tier-2 WASM plugin"
        );

        Ok(PluginBuildOutput {
            plugin_name,
            wasm_path,
            wasm_bytes,
            wasm_hash,
            elapsed_ms,
            diagnostics,
        })
    }
}

/// Parses newline-delimited JSON output from `cargo build --message-format=json`.
///
/// Returns `(diagnostics, first_wasm_artifact_path)`.
pub fn parse_cargo_json_messages(stdout: &str) -> (Vec<PluginBuildDiagnostic>, Option<PathBuf>) {
    let mut diagnostics = Vec::new();
    let mut wasm_artifact: Option<PathBuf> = None;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        match value.get("reason").and_then(Value::as_str) {
            Some("compiler-message") => {
                if let Some(msg) = value.get("message") {
                    let level = msg
                        .get("level")
                        .and_then(Value::as_str)
                        .unwrap_or("note")
                        .to_string();
                    let text = msg
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let code = msg
                        .get("code")
                        .and_then(|c| c.get("code"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    let rendered = msg
                        .get("rendered")
                        .and_then(Value::as_str)
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());

                    let primary_span = msg
                        .get("spans")
                        .and_then(Value::as_array)
                        .and_then(|spans| {
                            spans
                                .iter()
                                .find(|s| s.get("is_primary").and_then(Value::as_bool) == Some(true))
                                .or_else(|| spans.first())
                        });

                    let file = primary_span
                        .and_then(|s| s.get("file_name"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    let line_num = primary_span
                        .and_then(|s| s.get("line_start"))
                        .and_then(Value::as_u64)
                        .and_then(|n| u32::try_from(n).ok());
                    let col_num = primary_span
                        .and_then(|s| s.get("column_start"))
                        .and_then(Value::as_u64)
                        .and_then(|n| u32::try_from(n).ok());

                    diagnostics.push(PluginBuildDiagnostic {
                        level,
                        message: text,
                        code,
                        file,
                        line: line_num,
                        column: col_num,
                        rendered,
                    });
                }
            }
            Some("compiler-artifact") => {
                if let Some(filenames) = value.get("filenames").and_then(Value::as_array) {
                    for filename in filenames.iter().filter_map(Value::as_str) {
                        if filename.ends_with(".wasm") {
                            wasm_artifact = Some(PathBuf::from(filename));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    (diagnostics, wasm_artifact)
}

/// Generates a ready-to-compile Tier-2 gameplay plugin crate inside `plugins_dir/<name>/`.
///
/// The scaffolded crate is wired to `sag-sdk` with `crate-type = ["cdylib", "rlib"]` so it
/// builds both as a hot-swappable `wasm32-unknown-unknown` sandbox module and as a static
/// native shipping crate.
pub fn scaffold_plugin(plugins_dir: &Path, name: &str) -> Result<PathBuf, PluginError> {
    validate_plugin_name(name)?;

    let plugin_dir = plugins_dir.join(name);
    let manifest_path = plugin_dir.join("Cargo.toml");
    if manifest_path.exists() {
        return Err(PluginError::AlreadyExists(
            plugin_dir.display().to_string(),
        ));
    }

    let src_dir = plugin_dir.join("src");
    std::fs::create_dir_all(&src_dir)?;

    let snake_name = name.replace('-', "_");
    let pascal_name = to_pascal_case(&snake_name);
    let plugin_struct = format!("{pascal_name}Plugin");
    let config_struct = format!("{pascal_name}Config");
    let state_struct = format!("{pascal_name}State");
    let system_fn = format!("tick_{snake_name}");

    let cargo_toml = format!(
        r#"[package]
name = "{name}"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
sag-sdk = {{ workspace = true }}
"#
    );

    let lib_rs = format!(
        r#"//! Scaffolded Sagittarius Tier-2 gameplay plugin `{name}`.

use sag_sdk::prelude::*;

#[sag_config(path = "configs/{snake_name}.ron")]
pub struct {config_struct} {{
    #[range(1.0..50.0)]
    pub impulse_speed: f32,
    #[range(0.1..5.0)]
    pub cooldown_sec: f32,
}}

impl Default for {config_struct} {{
    fn default() -> Self {{
        Self {{
            impulse_speed: 20.0,
            cooldown_sec: 1.0,
        }}
    }}
}}

#[sag_component(version = 1, replicate = "OwnerPredicted")]
#[derive(Default)]
pub struct {state_struct} {{
    pub remaining_cd: f32,
    pub active_timer: f32,
}}

#[sag_system(
    group = "FixedSimPlugins",
    reads = [{config_struct}, InputState],
    writes = [{state_struct}, Velocity]
)]
pub fn {system_fn}(rows: &mut [EntityBatchRow]) {{
    for row in rows.iter_mut() {{
        let prev_cd = row.dash_remaining_cd;
        row.dash_remaining_cd = (row.dash_remaining_cd - row.dt).max(0.0);
        if (row.dash_remaining_cd - prev_cd).abs() > 0.0 {{
            row.mark_dirty();
        }}
    }}
}}

#[sag_plugin(name = "{name}", version = "0.1.0")]
#[derive(Default)]
pub struct {plugin_struct};

impl SagBatchPlugin for {plugin_struct} {{
    fn name(&self) -> &'static str {{
        Self::PLUGIN_NAME
    }}

    fn tick_batch(&mut self, rows: &mut [EntityBatchRow]) {{
        {system_fn}(rows);
    }}
}}

export_wasm_plugin!({plugin_struct});
"#
    );

    std::fs::write(&manifest_path, cargo_toml)?;
    std::fs::write(src_dir.join("lib.rs"), lib_rs)?;

    Ok(plugin_dir)
}

fn validate_plugin_name(name: &str) -> Result<(), PluginError> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(PluginError::InvalidPluginName(name.to_string()));
    };
    if !first.is_ascii_alphabetic() {
        return Err(PluginError::InvalidPluginName(name.to_string()));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(PluginError::InvalidPluginName(name.to_string()));
    }
    Ok(())
}

fn to_pascal_case(snake: &str) -> String {
    let mut out = String::new();
    for segment in snake.split('_').filter(|s| !s.is_empty()) {
        let mut chars = segment.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            for c in chars {
                out.push(c.to_ascii_lowercase());
            }
        }
    }
    if out.is_empty() {
        out.push_str("Custom");
    }
    out
}

fn read_package_name(manifest_path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(manifest_path).ok()?;
    let mut in_package = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_package = trimmed == "[package]";
            continue;
        }
        if in_package {
            if let Some(rest) = trimmed.strip_prefix("name") {
                let rest = rest.trim_start();
                if let Some(val) = rest.strip_prefix('=') {
                    let val = val.trim().trim_matches('"').trim_matches('\'');
                    if !val.is_empty() {
                        return Some(val.to_string());
                    }
                }
            }
        }
    }
    None
}
