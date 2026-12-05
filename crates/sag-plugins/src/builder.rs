//! Incremental `wasm32-unknown-unknown` plugin builder (with automatic Windows MSVC
//! `link.exe` + Windows SDK discovery outside a VS Developer Prompt!) and Tier-2 crate scaffolder (`TDD-004` §3.3).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{PluginBuildDiagnostic, PluginError};

/// Result of a successful incremental WASM plugin build.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PluginBuildOutput {
    pub plugin_name: String,
    pub wasm_path: PathBuf,
    #[serde(skip)]
    pub wasm_bytes: Vec<u8>,
    pub wasm_hash: [u8; 32],
    pub elapsed_ms: u64,
    pub diagnostics: Vec<PluginBuildDiagnostic>,
}

/// Discovered Windows MSVC host toolchain + Windows 10/11 SDK environment paths.
#[derive(Clone, Debug, Default)]
pub struct MsvcToolchainEnv {
    pub msvc_bin: PathBuf,
    pub sdk_bin: Option<PathBuf>,
    pub lib_dirs: Vec<PathBuf>,
    pub include_dirs: Vec<PathBuf>,
}

/// Discovers installed Visual Studio MSVC `link.exe` + Windows Kits `10` libraries on Windows
/// even when invoked outside a Developer PowerShell (`vswhere.exe` + direct filesystem fallback).
#[cfg(target_os = "windows")]
pub fn discover_windows_msvc_env() -> Option<MsvcToolchainEnv> {
    let mut vs_roots: Vec<PathBuf> = Vec::new();

    // 1. Query `vswhere.exe` if present
    let vswhere = PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if vswhere.is_file() {
        if let Ok(out) = Command::new(&vswhere)
            .args([
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ])
            .output()
        {
            if out.status.success() {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        vs_roots.push(PathBuf::from(trimmed));
                    }
                }
            }
        }
    }

    // 2. Direct filesystem scan fallback across VS 2019 / 2022 / 18+ roots
    for prog_root in [r"C:\Program Files\Microsoft Visual Studio", r"C:\Program Files (x86)\Microsoft Visual Studio"] {
        if let Ok(years) = std::fs::read_dir(prog_root) {
            for yr in years.flatten() {
                if let Ok(editions) = std::fs::read_dir(yr.path()) {
                    for ed in editions.flatten() {
                        let p = ed.path();
                        if p.join("VC").join("Tools").join("MSVC").is_dir() {
                            vs_roots.push(p);
                        }
                    }
                }
            }
        }
    }

    // Pick newest MSVC toolset version containing Hostx64\x64\link.exe
    let mut msvc_versions: Vec<PathBuf> = Vec::new();
    for root in vs_roots {
        let msvc_base = root.join("VC").join("Tools").join("MSVC");
        if let Ok(entries) = std::fs::read_dir(msvc_base) {
            for e in entries.flatten() {
                let p = e.path();
                if p.join("bin")
                    .join("Hostx64")
                    .join("x64")
                    .join("link.exe")
                    .is_file()
                {
                    msvc_versions.push(p);
                }
            }
        }
    }
    msvc_versions.sort();
    let msvc_dir = msvc_versions.pop()?;

    // Discover newest Windows Kits 10 SDK containing um\x64\kernel32.lib & ucrt\x64\ucrt.lib
    let kits_root = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10");
    let mut sdk_versions: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(kits_root.join("Lib")) {
        for e in entries.flatten() {
            let ver_path = e.path();
            if ver_path.join("um").join("x64").join("kernel32.lib").is_file()
                && ver_path.join("ucrt").join("x64").join("ucrt.lib").is_file()
            {
                if let Some(name) = e.file_name().to_str() {
                    sdk_versions.push(name.to_string());
                }
            }
        }
    }
    sdk_versions.sort();
    let sdk_ver = sdk_versions.pop()?;

    let msvc_bin = msvc_dir.join("bin").join("Hostx64").join("x64");
    let sdk_bin_candidate = kits_root.join("bin").join(&sdk_ver).join("x64");
    let sdk_bin = sdk_bin_candidate.is_dir().then_some(sdk_bin_candidate);

    let lib_dirs = vec![
        msvc_dir.join("lib").join("x64"),
        kits_root.join("Lib").join(&sdk_ver).join("um").join("x64"),
        kits_root
            .join("Lib")
            .join(&sdk_ver)
            .join("ucrt")
            .join("x64"),
    ];
    let include_dirs = vec![
        msvc_dir.join("include"),
        kits_root.join("Include").join(&sdk_ver).join("ucrt"),
        kits_root.join("Include").join(&sdk_ver).join("um"),
        kits_root.join("Include").join(&sdk_ver).join("shared"),
    ];

    Some(MsvcToolchainEnv {
        msvc_bin,
        sdk_bin,
        lib_dirs,
        include_dirs,
    })
}

#[cfg(target_os = "windows")]
pub fn apply_windows_msvc_env(cmd: &mut Command) {
    let has_link_in_path = std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join("link.exe").is_file()))
        .unwrap_or(false);
    if has_link_in_path && std::env::var_os("LIB").is_some() {
        return;
    }

    let Some(env) = discover_windows_msvc_env() else {
        return;
    };

    let cl_exe = env.msvc_bin.join("cl.exe");
    let lib_exe = env.msvc_bin.join("lib.exe");
    // Scope MSVC compiler/archiver env vars strictly to the Windows x64 host target so cross-compiling
    // `--target wasm32-unknown-unknown` never overrides target `CC` / `AR` with x86_64 `cl.exe`!
    if cl_exe.is_file() {
        if std::env::var_os("HOST_CC").is_none() {
            cmd.env("HOST_CC", &cl_exe);
        }
        if std::env::var_os("CC_x86_64_pc_windows_msvc").is_none() {
            cmd.env("CC_x86_64_pc_windows_msvc", &cl_exe);
        }
    }
    if lib_exe.is_file() {
        if std::env::var_os("HOST_AR").is_none() {
            cmd.env("HOST_AR", &lib_exe);
        }
        if std::env::var_os("AR_x86_64_pc_windows_msvc").is_none() {
            cmd.env("AR_x86_64_pc_windows_msvc", &lib_exe);
        }
    }
    if std::env::var_os("VCINSTALLDIR").is_none() {
        // `msvc_bin` is `<VSRoot>\VC\Tools\MSVC\<ver>\bin\Hostx64\x64` -> `<VSRoot>\VC\` is 5 parents up.
        if let Some(vc_dir) = env
            .msvc_bin
            .ancestors()
            .nth(5)
            .filter(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("VC")))
        {
            let mut vc_str = vc_dir.as_os_str().to_os_string();
            vc_str.push("\\");
            cmd.env("VCINSTALLDIR", vc_str);
        }
    }

    let mut path_entries = vec![env.msvc_bin];
    if let Some(sb) = env.sdk_bin {
        path_entries.push(sb);
    }
    if let Some(existing) = std::env::var_os("PATH") {
        path_entries.extend(std::env::split_paths(&existing));
    }
    if let Ok(joined_path) = std::env::join_paths(path_entries) {
        cmd.env("PATH", joined_path);
    }

    if std::env::var_os("LIB").is_none() {
        if let Ok(joined_lib) = std::env::join_paths(env.lib_dirs) {
            cmd.env("LIB", joined_lib);
        }
    }
    if std::env::var_os("INCLUDE").is_none() {
        if let Ok(joined_inc) = std::env::join_paths(env.include_dirs) {
            cmd.env("INCLUDE", joined_inc);
        }
    }
}

/// Incremental `cargo` driver that compiles Tier-2 plugin crates to `wasm32-unknown-unknown`
/// using a shared warm target cache directory.
#[derive(Clone, Debug)]
pub struct IncrementalWasmBuilder {
    cache_dir: PathBuf,
}

impl IncrementalWasmBuilder {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
        }
    }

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

        // If `Cargo.toml` uses `.workspace = true` or a broken relative `sag-sdk` path outside the
        // engine workspace (e.g. an external or copied project!), stage an isolated standalone wrapper manifest.
        let effective_manifest =
            ensure_standalone_plugin_manifest(plugin_dir, &manifest_path, &self.cache_dir)?;

        let started = Instant::now();
        let mut cmd = Command::new("cargo");
        cmd.arg("build")
            .arg("--manifest-path")
            .arg(&effective_manifest)
            .arg("--target")
            .arg("wasm32-unknown-unknown")
            .arg("--release")
            .arg("--target-dir")
            .arg(&self.cache_dir)
            .arg("--offline")
            .arg("--message-format=json");

        #[cfg(target_os = "windows")]
        apply_windows_msvc_env(&mut cmd);

        let mut output = cmd.output()?;
        // If `--offline` failed solely because an uncached external crate needed fetching, retry without `--offline`.
        if !output.status.success() {
            let stderr_text = String::from_utf8_lossy(&output.stderr);
            if stderr_text.contains("--offline") {
                let mut retry = Command::new("cargo");
                retry
                    .arg("build")
                    .arg("--manifest-path")
                    .arg(&effective_manifest)
                    .arg("--target")
                    .arg("wasm32-unknown-unknown")
                    .arg("--release")
                    .arg("--target-dir")
                    .arg(&self.cache_dir)
                    .arg("--message-format=json");
                #[cfg(target_os = "windows")]
                apply_windows_msvc_env(&mut retry);
                output = retry.output()?;
            }
        }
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
        r#"//! Scaffolded Sagittarius v2.0 stateless Tier-2 gameplay plugin `{name}`.

use sag_sdk::prelude::*;

#[sag_config(path = "configs/{snake_name}.ron")]
#[repr(C)]
#[derive(Copy, PartialEq, Pod, Zeroable)]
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
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct {state_struct} {{
    pub remaining_cd: f32,
    pub active_timer: f32,
}}

#[sag_system(
    group = "FixedSimPlugins",
    reads = [PawnInputState],
    writes = [{state_struct}]
)]
pub fn {system_fn}(
    ctx: &mut SagSystemCtx<'_>,
    inputs: &[PawnInputState],
    states: &mut [{state_struct}],
) {{
    let dt = ctx.fixed_dt();
    let cfg = ctx.config::<{config_struct}>();
    for (inp, st) in inputs.iter().zip(states.iter_mut()) {{
        st.remaining_cd = (st.remaining_cd - dt).max(0.0);
        st.active_timer = (st.active_timer - dt).max(0.0);
        if inp.is_pressed(ACTION_DASH) && st.remaining_cd <= 0.0 {{
            st.remaining_cd = cfg.cooldown_sec;
            st.active_timer = 0.18;
        }}
    }}
}}

#[sag_plugin(name = "{name}", version = "0.1.0")]
pub struct {plugin_struct};

impl SagPlugin for {plugin_struct} {{
    fn manifest() -> PluginManifestDto {{
        PluginManifestDto {{
            abi_version: sag_sdk::SAG_ABI_VERSION,
            plugin_name: Self::PLUGIN_NAME.to_string(),
            plugin_version: Self::PLUGIN_VERSION.to_string(),
            components: vec![PluginComponentDecl::of::<{state_struct}>()],
            configs: vec![PluginConfigDecl::of::<{config_struct}>()],
            systems: vec![PluginSystemDecl::from_dag({system_fn}_dag_descriptor())],
        }}
    }}

    fn exec_system(system_idx: usize, ctx: &mut SagSystemCtx<'_>, cols: &mut [RawColBorrow]) {{
        if system_idx == 0 {{
            {system_fn}_exec_columns(ctx, cols);
        }}
    }}
}}

export_sag_plugin!({plugin_struct});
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
    };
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

/// Locates `crates/sag-sdk` from the Sagittarius Engine installation / repository.
pub fn locate_engine_sag_sdk_dir() -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|crates_dir| crates_dir.join("sag-sdk"))?;
    p.join("Cargo.toml").is_file().then_some(p)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WorkspaceMembership {
    /// No ancestor `Cargo.toml` contains `[workspace]`.
    OutsideAnyWorkspace,
    /// An ancestor `Cargo.toml` declares `[workspace]` AND lists `dir` in `members`.
    RegisteredMember,
    /// An ancestor `Cargo.toml` declares `[workspace]`, `dir` itself has no `[workspace]`,
    /// and `dir` is NOT listed in `members` (Cargo errors unless isolated!).
    OrphanInsideAncestorWorkspace,
}

/// Inspects ancestor manifests to classify whether `dir` is a true Cargo workspace member,
/// completely outside any workspace, or an unreferenced orphan beneath a parent workspace.
pub fn classify_cargo_workspace_membership(dir: &Path) -> WorkspaceMembership {
    let canonical = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    for (depth, anc) in canonical.ancestors().enumerate() {
        let cand = anc.join("Cargo.toml");
        if !cand.is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&cand) else {
            continue;
        };
        if !raw.contains("[workspace]") {
            continue;
        }
        if depth == 0 {
            return WorkspaceMembership::RegisteredMember;
        }
        if let Ok(rel) = canonical.strip_prefix(anc) {
            let rel_slash = rel.to_string_lossy().replace('\\', "/");
            if !rel_slash.is_empty() && raw.contains(&format!("\"{rel_slash}\"")) {
                return WorkspaceMembership::RegisteredMember;
            }
        }
        return WorkspaceMembership::OrphanInsideAncestorWorkspace;
    }
    WorkspaceMembership::OutsideAnyWorkspace
}

/// Returns `true` if `dir` is a registered member of an enclosing Cargo workspace.
pub fn is_inside_cargo_workspace(dir: &Path) -> bool {
    classify_cargo_workspace_membership(dir) == WorkspaceMembership::RegisteredMember
}

fn copy_plugin_tree_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    if !src.is_dir() {
        return Ok(());
    }
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_plugin_tree_recursive(&p, &target)?;
        } else if p.is_file() {
            let _ = std::fs::copy(&p, &target)?;
        }
    }
    Ok(())
}

fn has_broken_sag_sdk_path(plugin_dir: &Path, raw_toml: &str) -> bool {
    for line in raw_toml.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("sag-sdk") && trimmed.contains("path") {
            if let Some(after_path) = trimmed.split("path").nth(1) {
                if let Some(first_q) = after_path.find('"') {
                    let rest = &after_path[first_q + 1..];
                    if let Some(end_q) = rest.find('"') {
                        let rel = &rest[..end_q];
                        if !plugin_dir.join(rel).join("Cargo.toml").is_file() {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Rewrites/stages a standalone Cargo manifest in `cache_dir` whenever `plugin_dir`:
/// 1. sits beneath an ancestor `[workspace]` without being in `workspace.members`,
/// 2. uses `.workspace = true` / `workspace = true` outside a Cargo workspace, or
/// 3. references a relative `sag-sdk` path that does not resolve from the copied location!
pub fn ensure_standalone_plugin_manifest(
    plugin_dir: &Path,
    manifest_path: &Path,
    cache_dir: &Path,
) -> Result<PathBuf, std::io::Error> {
    let raw = std::fs::read_to_string(manifest_path)?;
    let membership = classify_cargo_workspace_membership(plugin_dir);
    let has_ws_inheritance = raw.contains(".workspace") || raw.contains("workspace = true");
    let broken_sdk = has_broken_sag_sdk_path(plugin_dir, &raw);
    let is_orphan = membership == WorkspaceMembership::OrphanInsideAncestorWorkspace;

    if membership == WorkspaceMembership::RegisteredMember && !broken_sdk {
        return Ok(manifest_path.to_path_buf());
    }
    if !is_orphan && !has_ws_inheritance && !broken_sdk {
        return Ok(manifest_path.to_path_buf());
    }

    let pkg_name = read_package_name(manifest_path).unwrap_or_else(|| "plugin".to_string());
    let stage_dir = cache_dir.join("standalone_manifests").join(&pkg_name);
    if stage_dir.join("src").is_dir() {
        let _ = std::fs::remove_dir_all(stage_dir.join("src"));
    }
    std::fs::create_dir_all(&stage_dir)?;
    copy_plugin_tree_recursive(&plugin_dir.join("src"), &stage_dir.join("src"))?;

    let sdk_replacement = locate_engine_sag_sdk_dir().map(|sdk_dir| {
        let slash = sdk_dir.to_string_lossy().replace('\\', "/");
        format!("sag-sdk = {{ path = \"{slash}\" }}")
    });

    let mut out_lines: Vec<String> = Vec::new();
    if !raw.contains("[workspace]") {
        out_lines.push("[workspace]".to_string());
        out_lines.push(String::new());
    }

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("version") && trimmed.contains("workspace") {
            out_lines.push("version = \"0.1.0\"".to_string());
        } else if trimmed.starts_with("edition") && trimmed.contains("workspace") {
            out_lines.push("edition = \"2021\"".to_string());
        } else if trimmed.starts_with("authors") && trimmed.contains("workspace") {
            out_lines.push("authors = [\"Sagittarius Creator\"]".to_string());
        } else if trimmed.starts_with("license") && trimmed.contains("workspace") {
            out_lines.push("license = \"MIT OR Apache-2.0\"".to_string());
        } else if trimmed.starts_with("sag-sdk")
            && (trimmed.contains("workspace") || broken_sdk || is_orphan)
        {
            if let Some(ref sdk_line) = sdk_replacement {
                out_lines.push(sdk_line.clone());
            } else {
                out_lines.push(line.to_string());
            }
        } else {
            out_lines.push(line.to_string());
        }
    }

    let rewritten = out_lines.join("\n") + "\n";
    let out_manifest = stage_dir.join("Cargo.toml");
    std::fs::write(&out_manifest, rewritten)?;
    Ok(out_manifest)
}
