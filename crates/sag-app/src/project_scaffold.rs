//! Project discovery, recent-project persistence, and starter project scaffolding for `sag-app`.

use std::path::{Path, PathBuf};

#[cfg(feature = "director")]
use std::fs;
#[cfg(feature = "director")]
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(feature = "director")]
use sag_director::{BundledSampleEntry, ProjectTemplate, RecentProject};

#[cfg(feature = "director")]
use crate::engine::AppError;

#[cfg(feature = "director")]
const MAX_RECENT_PROJECTS: usize = 12;

/// Searches standard bundled and repository locations for a built-in sample directory under `samples/<slug>`.
pub fn locate_bundled_sample_by_slug(slug: &str) -> Option<PathBuf> {
    let mut candidates = Vec::new();

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates.push(exe_dir.join("samples").join(slug));
            if let Some(up2) = exe_dir.parent().and_then(Path::parent) {
                candidates.push(up2.join("samples").join(slug));
            }
            if let Some(up3) = exe_dir
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent)
            {
                candidates.push(up3.join("samples").join(slug));
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("samples").join(slug));
    }

    if let Some(workspace_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        candidates.push(workspace_root.join("samples").join(slug));
    }

    for candidate in candidates {
        if candidate.join("project.sag.ron").is_file() {
            return Some(normalize_display_path(
                std::fs::canonicalize(&candidate).unwrap_or(candidate),
            ));
        }
    }
    None
}

/// Searches standard bundled and repository locations for the built-in `arena_proving_ground` sample.
pub fn locate_bundled_sample() -> Option<PathBuf> {
    locate_bundled_sample_by_slug("arena_proving_ground")
}

/// Locates a co-located packaged game project (`<exe_dir>/project.sag.ron` in `sag build --release`
/// `dist/` directories, or `<cwd>/project.sag.ron` when launched inside a project directory),
/// falling back to the bundled sample project.
pub fn locate_staged_or_bundled_project() -> Option<PathBuf> {
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            if exe_dir.join("project.sag.ron").is_file() {
                return Some(normalize_display_path(
                    std::fs::canonicalize(exe_dir).unwrap_or_else(|_| exe_dir.to_path_buf()),
                ));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("project.sag.ron").is_file() && !cwd.join("Cargo.toml").is_file() {
            return Some(normalize_display_path(
                std::fs::canonicalize(&cwd).unwrap_or(cwd),
            ));
        }
    }
    locate_bundled_sample()
}

/// Discovers all bundled flagship sample worlds (`Kovir Outpost FPS`, `Whispering Woods`, `Arena Proving Ground`)
/// available on disk for 1-click Startup Project Launcher opening.
#[cfg(feature = "director")]
pub fn discover_bundled_samples() -> Vec<BundledSampleEntry> {
    let specs = [
        (
            "kovir_outpost_fps",
            "Kovir Outpost FPS",
            "Alpine mountain pass concept FPS — Voxel-Nanite spruces, Froxel braziers & crossbow combat.",
        ),
        (
            "whispering_woods",
            "Whispering Woods",
            "20,000+ multi-species Voxel-Nanite SGGX forest & living wildlife ecology open world.",
        ),
        (
            "arena_proving_ground",
            "Arena Proving Ground",
            "3D tactical arena proving ground — CoW Multi-PIE, Wasmtime Tier-2 dash & AI volumes.",
        ),
    ];
    let mut out = Vec::with_capacity(specs.len());
    for (slug, title, subtitle) in specs {
        if let Some(path) = locate_bundled_sample_by_slug(slug) {
            out.push(BundledSampleEntry {
                slug: slug.to_string(),
                title: title.to_string(),
                subtitle: subtitle.to_string(),
                path,
            });
        }
    }
    out
}

/// Strips Windows `\\?\` verbatim prefixes so paths display and serialize cleanly.
fn normalize_display_path(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(stripped) = text.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        path
    }
}

/// Returns the default parent folder suggested when creating a new Sagittarius game project.
#[cfg(feature = "director")]
pub fn default_projects_parent_dir() -> PathBuf {
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        let base = PathBuf::from(profile);
        let docs = base.join("Documents");
        if docs.is_dir() {
            return docs.join("SagittariusProjects");
        }
        return base.join("SagittariusProjects");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join("SagittariusProjects");
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("SagittariusProjects")
}

/// Resolves the per-user recent projects registry path:
/// `%APPDATA%\SagittariusEngine\recent_projects.json` on Windows, falling back to
/// `$HOME/.config/sagittarius/recent_projects.json` (with transparent fallback read of legacy `recent.json`).
#[cfg(feature = "director")]
fn recent_projects_file() -> Option<PathBuf> {
    if let Some(appdata) = std::env::var_os("APPDATA") {
        if !appdata.is_empty() {
            return Some(
                PathBuf::from(appdata)
                    .join("SagittariusEngine")
                    .join("recent_projects.json"),
            );
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        if !home.is_empty() {
            return Some(
                PathBuf::from(home)
                    .join(".config")
                    .join("sagittarius")
                    .join("recent_projects.json"),
            );
        }
    }
    None
}

/// Loads persisted recent projects sorted newest-first, filtering out deleted project folders.
#[cfg(feature = "director")]
pub fn load_recent_projects() -> Vec<RecentProject> {
    let Some(path) = recent_projects_file() else {
        return Vec::new();
    };
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(_) => {
            let legacy = path.with_file_name("recent.json");
            let Ok(s) = fs::read_to_string(legacy) else {
                return Vec::new();
            };
            s
        }
    };
    let mut entries: Vec<RecentProject> = serde_json::from_str(&raw).unwrap_or_default();
    entries.retain(|entry| entry.path.join("project.sag.ron").is_file());
    entries.sort_by_key(|entry| std::cmp::Reverse(entry.last_opened_utc));
    entries.truncate(MAX_RECENT_PROJECTS);
    entries
}

/// Records or updates a project in the persisted recent-projects list.
#[cfg(feature = "director")]
pub fn record_recent_project(name: &str, path: &Path) {
    let Some(file_path) = recent_projects_file() else {
        return;
    };
    let normalized =
        normalize_display_path(fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()));
    let now_utc = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut entries = load_recent_projects();
    entries.retain(|existing| {
        let ex_norm = normalize_display_path(
            fs::canonicalize(&existing.path).unwrap_or_else(|_| existing.path.clone()),
        );
        ex_norm != normalized
    });
    entries.insert(
        0,
        RecentProject {
            name: name.trim().to_string(),
            path: normalized,
            last_opened_utc: now_utc,
        },
    );
    entries.truncate(MAX_RECENT_PROJECTS);

    if let Some(parent) = file_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&entries) {
        let _ = fs::write(&file_path, json);
    }
}

/// Converts a human project title into a safe directory slug.
#[cfg(feature = "director")]
fn slugify_project_name(name: &str) -> String {
    let mut slug = String::new();
    let mut prev_sep = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '_' || ch == '-' || ch.is_whitespace()) && !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
    }
    let trimmed = slug.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "my_sagittarius_game".to_string()
    } else {
        trimmed
    }
}

/// Escapes quotes and backslashes for embedding inside a RON string literal.
#[cfg(feature = "director")]
fn escape_ron_string(input: &str) -> String {
    input.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Scaffolds a brand-new runnable Sagittarius project under `<parent_dir>/<slug>`.
///
/// Creates:
/// - `project.sag.ron`
/// - `volumes/starter_zone/{volume.ron, brief.md}`
/// - `configs/{movement.ron, dash.ron}`
/// - `assets/slots.ron`, `assets/overrides/.gitkeep`
/// - `blueprints/`
/// - `world/levels/main.ron`
/// - `.sag/AGENT_QUICKSTART.md`
#[cfg(feature = "director")]
pub fn scaffold_new_project(
    parent_dir: &Path,
    name: &str,
    template: ProjectTemplate,
) -> Result<PathBuf, AppError> {
    let display_name = name.trim();
    if display_name.is_empty() {
        return Err(AppError::Message(
            "Project name cannot be empty.".to_string(),
        ));
    }
    if parent_dir.as_os_str().is_empty() {
        return Err(AppError::Message(
            "Parent directory cannot be empty.".to_string(),
        ));
    }

    let slug = slugify_project_name(display_name);
    let project_root = parent_dir.join(&slug);
    if project_root.join("project.sag.ron").exists() {
        return Err(AppError::Message(format!(
            "A Sagittarius project already exists at {}",
            project_root.display()
        )));
    }

    // Create canonical v2.0 project directory tree.
    fs::create_dir_all(project_root.join("volumes").join("starter_zone"))?;
    fs::create_dir_all(project_root.join("configs"))?;
    fs::create_dir_all(project_root.join("objects").join("player_avatar").join("overrides"))?;
    fs::create_dir_all(project_root.join("objects").join("arena_floor"))?;
    fs::create_dir_all(project_root.join("objects").join("entry_pad"))?;
    fs::create_dir_all(project_root.join("assets").join("overrides"))?;
    fs::create_dir_all(project_root.join("blueprints"))?;
    fs::create_dir_all(project_root.join("world").join("levels"))?;
    fs::create_dir_all(project_root.join(".sag"))?;

    let escaped_name = escape_ron_string(display_name);
    let manifest_ron = format!(
        r#"(
    name: "{escaped_name}",
    engine_version: "2.0.0",
    start_level: "world/levels/main.ron",
    enabled_plugins: [],
    target_mode: "3d-first",
)
"#
    );
    fs::write(project_root.join("project.sag.ron"), manifest_ron)?;

    fs::write(
        project_root
            .join("volumes")
            .join("starter_zone")
            .join("volume.ron"),
        STARTER_VOLUME_RON,
    )?;

    let brief_md = format!(
        r#"# Starter Zone (`vol/starter_zone`) — {display_name}

## Spatial Bounds
- **Bounds:** `X in [-16.0, 16.0]`, `Y in [-1.0, 8.0]`, `Z in [-16.0, 16.0]` (main floor at `y = 0.0`).
- **Portals:**
  - `south_entry` at `(0.0, 0.0, 12.0)` facing `180.0 deg` (`+Z`).
  - `north_exit` at `(0.0, 0.0, -12.0)` facing `0.0 deg` (`-Z`).

## Design Intent
- Template: **{}**
- Maintain at least `1.2m` traversal clearance between static obstacles and player spawn (`(0.0, 1.0, 6.0)`).
- Place assets using semantic `slot://...` IDs defined in `assets/slots.ron`.
"#,
        template.label()
    );
    fs::write(
        project_root
            .join("volumes")
            .join("starter_zone")
            .join("brief.md"),
        brief_md,
    )?;

    fs::write(
        project_root.join("configs").join("movement.ron"),
        STARTER_MOVEMENT_CONFIG_RON,
    )?;
    fs::write(
        project_root.join("configs").join("dash.ron"),
        STARTER_DASH_CONFIG_RON,
    )?;
    fs::write(
        project_root.join("assets").join("slots.ron"),
        STARTER_SLOTS_RON,
    )?;
    fs::write(
        project_root
            .join("assets")
            .join("overrides")
            .join(".gitkeep"),
        "",
    )?;
    fs::write(
        project_root
            .join("objects")
            .join("player_avatar")
            .join("archetype.ron"),
        STARTER_PLAYER_ARCHETYPE_RON,
    )?;
    fs::write(
        project_root
            .join("objects")
            .join("player_avatar")
            .join("overrides")
            .join(".gitkeep"),
        "",
    )?;
    fs::write(
        project_root
            .join("objects")
            .join("arena_floor")
            .join("archetype.ron"),
        STARTER_FLOOR_ARCHETYPE_RON,
    )?;
    fs::write(
        project_root
            .join("objects")
            .join("entry_pad")
            .join("archetype.ron"),
        STARTER_ENTRY_PAD_ARCHETYPE_RON,
    )?;

    let level_ron = match template {
        ProjectTemplate::Arena3D => ARENA_3D_LEVEL_RON,
        ProjectTemplate::EmptySandbox3D | ProjectTemplate::OpenWorldTerrain3D => {
            EMPTY_SANDBOX_3D_LEVEL_RON
        }
    };
    fs::write(
        project_root.join("world").join("levels").join("main.ron"),
        level_ron,
    )?;

    fs::write(
        project_root.join(".sag").join("AGENT_QUICKSTART.md"),
        AGENT_QUICKSTART_MD,
    )?;
    fs::write(
        project_root.join(".sag").join("board.jsonl"),
        STARTER_BOARD_JSONL,
    )?;

    Ok(normalize_display_path(
        fs::canonicalize(&project_root).unwrap_or(project_root),
    ))
}

#[cfg(feature = "director")]
const STARTER_VOLUME_RON: &str = r#"InformativeVolume(
    id: "vol/starter_zone",
    name: "Starter Zone",
    shape: OrientedBox(center: (0.0, 3.5, 0.0), half_extents: (16.0, 4.5, 16.0), yaw_deg: 0.0),
    brief_path: "brief.md",
    ref_images: [],
    constraints: VolumeConstraints(
        traversal_clearance_min_m: 1.2,
        max_jump_gap_m: 3.5,
        max_dynamic_entities: 40,
        role_tags: ["starter_zone", "playable_space"],
        portals: [
            PortalDef(name: "south_entry", pos: (0.0, 0.0, 12.0), facing_deg: 180.0),
            PortalDef(name: "north_exit", pos: (0.0, 0.0, -12.0), facing_deg: 0.0),
        ],
    ),
    locked: false,
)
"#;

#[cfg(feature = "director")]
const STARTER_MOVEMENT_CONFIG_RON: &str = r#"(
    name: "movement",
    schema_version: 1,
    fields: {
        "air_control": (
            value: Float(0.45),
            default_value: Float(0.45),
            min: Some(0.0),
            max: Some(1.0),
            unit: Some("ratio"),
            description: "Horizontal steering authority while airborne",
            human_tuned: false,
        ),
        "capsule_height": (
            value: Float(1.8),
            default_value: Float(1.8),
            min: Some(0.8),
            max: Some(3.0),
            unit: Some("m"),
            description: "Player character capsule total height",
            human_tuned: false,
        ),
        "capsule_radius": (
            value: Float(0.4),
            default_value: Float(0.4),
            min: Some(0.2),
            max: Some(1.0),
            unit: Some("m"),
            description: "Player character capsule collision radius",
            human_tuned: false,
        ),
        "gravity": (
            value: Float(22.0),
            default_value: Float(22.0),
            min: Some(1.0),
            max: Some(60.0),
            unit: Some("m/s^2"),
            description: "Downward gravitational acceleration applied to player",
            human_tuned: false,
        ),
        "ground_accel": (
            value: Float(55.0),
            default_value: Float(55.0),
            min: Some(5.0),
            max: Some(200.0),
            unit: Some("m/s^2"),
            description: "Ground horizontal acceleration rate",
            human_tuned: false,
        ),
        "ground_friction": (
            value: Float(12.0),
            default_value: Float(12.0),
            min: Some(0.0),
            max: Some(50.0),
            unit: Some("1/s"),
            description: "Ground deceleration damping factor when no input is held",
            human_tuned: false,
        ),
        "jump_height": (
            value: Float(1.6),
            default_value: Float(1.6),
            min: Some(0.2),
            max: Some(6.0),
            unit: Some("m"),
            description: "Apex height of a standard grounded jump",
            human_tuned: false,
        ),
        "move_speed": (
            value: Float(7.5),
            default_value: Float(7.5),
            min: Some(1.0),
            max: Some(25.0),
            unit: Some("m/s"),
            description: "Maximum grounded horizontal movement speed",
            human_tuned: false,
        ),
        "step_offset": (
            value: Float(0.35),
            default_value: Float(0.35),
            min: Some(0.0),
            max: Some(0.8),
            unit: Some("m"),
            description: "Maximum stair or ledge height auto-stepped while moving",
            human_tuned: false,
        ),
    },
)
"#;

#[cfg(feature = "director")]
const STARTER_DASH_CONFIG_RON: &str = r#"(
    name: "dash",
    schema_version: 1,
    fields: {
        "dash_cooldown": (
            value: Float(1.1),
            default_value: Float(1.1),
            min: Some(0.1),
            max: Some(10.0),
            unit: Some("s"),
            description: "Cooldown duration before dash can trigger again",
            human_tuned: false,
        ),
        "dash_distance": (
            value: Float(5.5),
            default_value: Float(5.5),
            min: Some(1.0),
            max: Some(20.0),
            unit: Some("m"),
            description: "Target horizontal displacement covered during a single dash",
            human_tuned: false,
        ),
        "dash_duration": (
            value: Float(0.18),
            default_value: Float(0.18),
            min: Some(0.05),
            max: Some(1.0),
            unit: Some("s"),
            description: "Active burst duration of the player dash",
            human_tuned: false,
        ),
        "dash_end_momentum": (
            value: Float(0.55),
            default_value: Float(0.55),
            min: Some(0.0),
            max: Some(1.5),
            unit: Some("ratio"),
            description: "Fraction of dash velocity retained when dash completes",
            human_tuned: false,
        ),
        "dash_invuln_frames": (
            value: Int(8),
            default_value: Int(8),
            min: Some(0.0),
            max: Some(30.0),
            unit: Some("ticks"),
            description: "Fixed-sim ticks of projectile invulnerability during dash",
            human_tuned: false,
        ),
        "preserve_vertical": (
            value: Bool(false),
            default_value: Bool(false),
            min: None,
            max: None,
            unit: None,
            description: "Whether vertical velocity is preserved instead of zeroed on dash start",
            human_tuned: false,
        ),
    },
)
"#;

#[cfg(feature = "director")]
const STARTER_SLOTS_RON: &str = r#"AssetSlotManifest(
    schema_version: 1,
    slots: {
        "slot://char/player_avatar": AssetSlot(
            kind: Mesh3D,
            semantic_role: Character,
            bounds_local: Aabb(min: (-0.4, 0.0, -0.4), max: (0.4, 1.8, 0.4)),
            pivot: BottomCenter,
            collider: Capsule(radius: 0.4, half_height: 0.5),
            proxy_recipe: Capsule(segments: 16),
            sockets: [
                SocketDef(name: "head", local_pos: (0.0, 1.65, 0.0), local_rot_deg: (0.0, 0.0, 0.0)),
                SocketDef(name: "hand_r", local_pos: (0.42, 1.0, -0.15), local_rot_deg: (0.0, 0.0, 0.0)),
            ],
            budgets: MeshBudget(max_triangles_pc: 8000, max_triangles_mobile: 2500, max_tex_dim: 1024),
            override_policy: AllowHumanAndAi,
        ),
        "slot://env/arena_floor": AssetSlot(
            kind: Mesh3D,
            semantic_role: Environment,
            bounds_local: Aabb(min: (-2.0, -0.5, -2.0), max: (2.0, 0.0, 2.0)),
            pivot: BottomCenter,
            collider: Box(half_extents: (2.0, 0.25, 2.0)),
            proxy_recipe: ChamferedBox(bevel: 0.02, grid_scale_m: 1.0),
            sockets: [],
            budgets: MeshBudget(max_triangles_pc: 2000, max_triangles_mobile: 600, max_tex_dim: 1024),
            override_policy: AllowHumanAndAi,
        ),
        "slot://env/arena_wall": AssetSlot(
            kind: Mesh3D,
            semantic_role: Environment,
            bounds_local: Aabb(min: (-2.0, 0.0, -0.4), max: (2.0, 4.0, 0.4)),
            pivot: BottomCenter,
            collider: Box(half_extents: (2.0, 2.0, 0.4)),
            proxy_recipe: ChamferedBox(bevel: 0.06, grid_scale_m: 1.0),
            sockets: [],
            budgets: MeshBudget(max_triangles_pc: 3000, max_triangles_mobile: 900, max_tex_dim: 1024),
            override_policy: AllowHumanAndAi,
        ),
        "slot://env/courtyard_pillar": AssetSlot(
            kind: Mesh3D,
            semantic_role: Cover,
            bounds_local: Aabb(min: (-0.6, 0.0, -0.6), max: (0.6, 4.0, 0.6)),
            pivot: BottomCenter,
            collider: Box(half_extents: (0.6, 2.0, 0.6)),
            proxy_recipe: ChamferedBox(bevel: 0.08, grid_scale_m: 1.0),
            sockets: [],
            budgets: MeshBudget(max_triangles_pc: 4000, max_triangles_mobile: 1200, max_tex_dim: 1024),
            override_policy: AllowHumanAndAi,
        ),
        "slot://env/low_cover": AssetSlot(
            kind: Mesh3D,
            semantic_role: Cover,
            bounds_local: Aabb(min: (-1.4, 0.0, -0.45), max: (1.4, 1.15, 0.45)),
            pivot: BottomCenter,
            collider: Box(half_extents: (1.4, 0.575, 0.45)),
            proxy_recipe: ChamferedBox(bevel: 0.06, grid_scale_m: 0.5),
            sockets: [],
            budgets: MeshBudget(max_triangles_pc: 2500, max_triangles_mobile: 800, max_tex_dim: 1024),
            override_policy: AllowHumanAndAi,
        ),
        "slot://hazard/lava_pit": AssetSlot(
            kind: Mesh3D,
            semantic_role: Hazard,
            bounds_local: Aabb(min: (-2.0, -0.15, -1.5), max: (2.0, 0.02, 1.5)),
            pivot: BottomCenter,
            collider: Box(half_extents: (2.0, 0.085, 1.5)),
            proxy_recipe: ChamferedBox(bevel: 0.03, grid_scale_m: 1.0),
            sockets: [],
            budgets: MeshBudget(max_triangles_pc: 2000, max_triangles_mobile: 600, max_tex_dim: 1024),
            override_policy: AllowHumanAndAi,
        ),
        "slot://interactive/exit_gate": AssetSlot(
            kind: Mesh3D,
            semantic_role: Interactive,
            bounds_local: Aabb(min: (-1.8, 0.0, -0.4), max: (1.8, 3.6, 0.4)),
            pivot: BottomCenter,
            collider: Box(half_extents: (1.8, 1.8, 0.4)),
            proxy_recipe: Archway(thickness: 0.45),
            sockets: [],
            budgets: MeshBudget(max_triangles_pc: 5000, max_triangles_mobile: 1600, max_tex_dim: 1024),
            override_policy: AllowHumanAndAi,
        ),
        "slot://spawn/entry_pad": AssetSlot(
            kind: Mesh3D,
            semantic_role: Spawn,
            bounds_local: Aabb(min: (-1.25, 0.0, -1.25), max: (1.25, 0.12, 1.25)),
            pivot: BottomCenter,
            collider: Cylinder(radius: 1.25, half_height: 0.06),
            proxy_recipe: Cylinder(segments: 24),
            sockets: [],
            budgets: MeshBudget(max_triangles_pc: 2000, max_triangles_mobile: 600, max_tex_dim: 512),
            override_policy: AllowHumanAndAi,
        ),
    },
)
"#;

#[cfg(feature = "director")]
const STARTER_PLAYER_ARCHETYPE_RON: &str = r#"ObjectArchetypeManifest(
    schema_version: 2,
    archetype_id: "player_avatar",
    display_name: "Player Avatar",
    semantic_role: Character,
    config_refs: ["movement", "dash"],
    bounds_local: Aabb(min: (-0.4, 0.0, -0.4), max: (0.4, 1.8, 0.4)),
    pivot: BottomCenter,
    collider: Capsule(radius: 0.4, half_height: 0.5),
    assets: OwnedAssetSlots(
        mesh: MeshSlot(proxy_recipe: Capsule(segments: 16)),
    ),
    override_policy: AllowHumanAndAi,
    legacy_slot_alias: Some("slot://char/player_avatar"),
)
"#;

#[cfg(feature = "director")]
const STARTER_FLOOR_ARCHETYPE_RON: &str = r#"ObjectArchetypeManifest(
    schema_version: 2,
    archetype_id: "arena_floor",
    display_name: "Arena Floor",
    semantic_role: Environment,
    bounds_local: Aabb(min: (-2.0, -0.5, -2.0), max: (2.0, 0.0, 2.0)),
    pivot: BottomCenter,
    collider: Box(half_extents: (2.0, 0.25, 2.0)),
    assets: OwnedAssetSlots(
        mesh: MeshSlot(proxy_recipe: ChamferedBox(bevel: 0.02, grid_scale_m: 1.0)),
    ),
    override_policy: AllowHumanAndAi,
    legacy_slot_alias: Some("slot://env/arena_floor"),
)
"#;

#[cfg(feature = "director")]
const STARTER_ENTRY_PAD_ARCHETYPE_RON: &str = r#"ObjectArchetypeManifest(
    schema_version: 2,
    archetype_id: "entry_pad",
    display_name: "Entry Pad",
    semantic_role: Spawn,
    bounds_local: Aabb(min: (-1.25, 0.0, -1.25), max: (1.25, 0.12, 1.25)),
    pivot: BottomCenter,
    collider: Cylinder(radius: 1.25, half_height: 0.06),
    assets: OwnedAssetSlots(
        mesh: MeshSlot(proxy_recipe: Cylinder(segments: 24)),
    ),
    override_policy: AllowHumanAndAi,
    legacy_slot_alias: Some("slot://spawn/entry_pad"),
)
"#;

#[cfg(feature = "director")]
const STARTER_BOARD_JSONL: &str = "{\"seq\":1,\"timestamp_utc\":1700000000,\"author\":\"EngineSystem\",\"payload\":{\"LevelBlockoutPrompt\":{\"level_id\":\"world/levels/main.ron\",\"prompt_markdown\":\"# Starter Zone\\nBuild out level geometry inside `vol/starter_zone`.\",\"target_game_mode\":\"arena_standard\",\"volume_ids\":[\"vol/starter_zone\"],\"ref_images\":[]}}}\n";

#[cfg(feature = "director")]
const ARENA_3D_LEVEL_RON: &str = r#"LevelManifest(
  format_version: 2,
  tick: 0,
  game_mode: Some(GameModeRules(
    mode_id: "arena_standard",
    default_pawn_archetype: "player_avatar",
    player_count_min: 1,
    player_count_max: 4,
    respawn_delay_sec: 2.5,
    allow_spectator_fallback: true,
  )),
  entities: [
    EntityRecord(
      id: EntityId(1),
      local_transform: Some(LocalTransform(
        position: (0.0, -0.25, 0.0),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (16.0, 0.25, 16.0)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "ArenaFloor",
        role: "floor",
        slot_id: "slot://env/arena_floor",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["floor", "geometry"],
    ),
    EntityRecord(
      id: EntityId(2),
      local_transform: Some(LocalTransform(
        position: (0.0, 2.0, -15.6),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (15.2, 2.0, 0.4)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "WallNorth",
        role: "perimeter_wall",
        slot_id: "slot://env/arena_wall",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["barrier", "perimeter_wall"],
    ),
    EntityRecord(
      id: EntityId(3),
      local_transform: Some(LocalTransform(
        position: (0.0, 2.0, 15.6),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (15.2, 2.0, 0.4)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "WallSouth",
        role: "perimeter_wall",
        slot_id: "slot://env/arena_wall",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["barrier", "perimeter_wall"],
    ),
    EntityRecord(
      id: EntityId(4),
      local_transform: Some(LocalTransform(
        position: (15.6, 2.0, 0.0),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (0.4, 2.0, 15.2)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "WallEast",
        role: "perimeter_wall",
        slot_id: "slot://env/arena_wall",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["barrier", "perimeter_wall"],
    ),
    EntityRecord(
      id: EntityId(5),
      local_transform: Some(LocalTransform(
        position: (-15.6, 2.0, 0.0),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (0.4, 2.0, 15.2)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "WallWest",
        role: "perimeter_wall",
        slot_id: "slot://env/arena_wall",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["barrier", "perimeter_wall"],
    ),
    EntityRecord(
      id: EntityId(6),
      local_transform: Some(LocalTransform(
        position: (-5.5, 2.0, -3.5),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (0.6, 2.0, 0.6)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "PillarNW",
        role: "cover",
        slot_id: "slot://env/courtyard_pillar",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["cover", "pillar"],
    ),
    EntityRecord(
      id: EntityId(7),
      local_transform: Some(LocalTransform(
        position: (5.5, 2.0, -3.5),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (0.6, 2.0, 0.6)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "PillarNE",
        role: "cover",
        slot_id: "slot://env/courtyard_pillar",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["cover", "pillar"],
    ),
    EntityRecord(
      id: EntityId(8),
      local_transform: Some(LocalTransform(
        position: (0.0, 0.575, -1.0),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (1.4, 0.575, 0.45)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "CenterCover",
        role: "cover",
        slot_id: "slot://env/low_cover",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["cover", "barrier"],
    ),
    EntityRecord(
      id: EntityId(9),
      local_transform: Some(LocalTransform(
        position: (0.0, 0.05, 8.0),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      semantic_meta: Some(SemanticMeta(
        name: "SpawnPad",
        role: "spawn",
        slot_id: "slot://spawn/entry_pad",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      player_start: Some(PlayerStart(
        clearance_radius: 0.42,
        clearance_height: 1.8,
        spawn_yaw_rad: 3.1415927,
        player_index: 0,
        team_id: 0,
        flags: 0,
      )),
      tags: ["spawn"],
    ),
    EntityRecord(
      id: EntityId(10),
      local_transform: Some(LocalTransform(
        position: (0.0, 1.8, -12.5),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (1.8, 1.8, 0.4)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "NorthGate",
        role: "exit",
        slot_id: "slot://interactive/exit_gate",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["gate", "objective"],
    ),
    EntityRecord(
      id: EntityId(11),
      local_transform: Some(LocalTransform(
        position: (0.0, 1.0, 8.0),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      velocity: Some(Velocity(
        linear: (0.0, 0.0, 0.0),
        angular: (0.0, 0.0, 0.0),
      )),
      health: Some(Health(
        current: 100.0,
        max: 100.0,
      )),
      dash_state: Some(DashState(
        remaining_cd: 0.0,
        active_timer: 0.0,
      )),
      player_controlled: Some(PlayerControlled(
        move_speed: 6.0,
        jump_force: 7.5,
        grounded: false,
      )),
      physics_body: Some(PhysicsBody(
        kind: Dynamic,
        collider: Capsule(
          radius: 0.4,
          half_height: 0.5,
        ),
        ccd: true,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "Player",
        role: "player",
        slot_id: "slot://char/player_avatar",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
        config_refs: ["movement", "dash"],
      )),
      tags: ["Player"],
    ),
  ],
)
"#;

#[cfg(feature = "director")]
const EMPTY_SANDBOX_3D_LEVEL_RON: &str = r#"LevelManifest(
  format_version: 2,
  tick: 0,
  game_mode: Some(GameModeRules(
    mode_id: "sandbox_standard",
    default_pawn_archetype: "player_avatar",
    player_count_min: 1,
    player_count_max: 4,
    respawn_delay_sec: 2.0,
    allow_spectator_fallback: true,
  )),
  entities: [
    EntityRecord(
      id: EntityId(1),
      local_transform: Some(LocalTransform(
        position: (0.0, -0.25, 0.0),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      physics_body: Some(PhysicsBody(
        kind: Static,
        collider: Box(half_extents: (20.0, 0.25, 20.0)),
        ccd: false,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "SandboxFloor",
        role: "floor",
        slot_id: "slot://env/arena_floor",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      tags: ["floor", "geometry"],
    ),
    EntityRecord(
      id: EntityId(2),
      local_transform: Some(LocalTransform(
        position: (0.0, 0.05, 4.0),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      semantic_meta: Some(SemanticMeta(
        name: "SpawnPad",
        role: "spawn",
        slot_id: "slot://spawn/entry_pad",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
      )),
      player_start: Some(PlayerStart(
        clearance_radius: 0.42,
        clearance_height: 1.8,
        spawn_yaw_rad: 3.1415927,
        player_index: 0,
        team_id: 0,
        flags: 0,
      )),
      tags: ["spawn"],
    ),
    EntityRecord(
      id: EntityId(3),
      local_transform: Some(LocalTransform(
        position: (0.0, 1.0, 4.0),
        rotation: (0.0, 0.0, 0.0, 1.0),
        scale: (1.0, 1.0, 1.0),
      )),
      velocity: Some(Velocity(
        linear: (0.0, 0.0, 0.0),
        angular: (0.0, 0.0, 0.0),
      )),
      health: Some(Health(
        current: 100.0,
        max: 100.0,
      )),
      dash_state: Some(DashState(
        remaining_cd: 0.0,
        active_timer: 0.0,
      )),
      player_controlled: Some(PlayerControlled(
        move_speed: 6.0,
        jump_force: 7.5,
        grounded: false,
      )),
      physics_body: Some(PhysicsBody(
        kind: Dynamic,
        collider: Capsule(
          radius: 0.4,
          half_height: 0.5,
        ),
        ccd: true,
      )),
      semantic_meta: Some(SemanticMeta(
        name: "Player",
        role: "player",
        slot_id: "slot://char/player_avatar",
        volume_id: Some("vol/starter_zone"),
        blueprint_id: None,
        config_refs: ["movement", "dash"],
      )),
      tags: ["Player"],
    ),
  ],
)
"#;

#[cfg(feature = "director")]
const AGENT_QUICKSTART_MD: &str = r#"# Sagittarius Engine v2.0 — External CLI Agent Quickstart

Operate this project from any external CLI coding agent (Claude Code, Codex CLI, Gemini CLI, Cursor, OpenCode) via the `sag` binary and append-only `.sag/board.jsonl` Message Board. Never overwrite `TransformLock` / `InstanceLock` / `HumanLocked` entities or `human_tuned: true` config fields unless resolving an authorized Reviser ticket.

## Core CLI Loop (v2.0 Open-for-Connect Protocol)
1. `sag connect --agent <agent_id> [--token <session_token>]` — attach to a live Open-for-Connect Studio session (`90s` renewable lease).
2. `sag discover` — inspect active `GameMode`, `objects/*` archetypes, volumes, plugins, and open Revisers (`< 1 KB`).
3. `sag board list --unacked` — read unacknowledged prompts/requests from `.sag/board.jsonl` (`sag board read --unacked` is also accepted).
4. `sag archetype list` / `sag archetype inspect <slug>` — inspect Object-Owned `objects/<slug>/archetype.ron` bundles.
5. `sag world query --volume vol/starter_zone --budget 1500tok` — fetch token-budgeted scene state (`--instance pie-standalone` inspects live PIE).
6. `sag probe reachability` / `sag probe clipping` — verify level geometry before committing.
7. `sag world tx --file <patch.ron> --verify 120` — commit atomically via speculative CoW verification.
8. `sag pie verify --ticks 120` & `sag board ack 1 --note "Implemented & verified"` — verify CoW PIE and acknowledge board items.

## Conventions
- Author reusable objects in `objects/<slug>/archetype.ron` (`ObjectArchetypeManifest` v2).
- All Euler rotations use intrinsic **`EulerRot::YXZ` (`[yaw_deg, pitch_deg, roll_deg]`)**.
- Bind tunable numbers via `@cfg.<field>` (`configs/*.ron`).
- Read `volumes/<id>/volume.ron` + `brief.md` before modifying level geometry.
"#;

#[cfg(all(test, feature = "director"))]
mod tests {
    use super::*;
    use crate::engine::{EngineRunner, InputFrame};
    use sag_kernel::DEFAULT_FIXED_DT;

    fn temp_parent_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "sag_scaffold_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn scaffold_arena_and_sandbox_templates_load_and_simulate() {
        let parent = temp_parent_dir("templates");

        let arena_dir = scaffold_new_project(&parent, "My Test Arena", ProjectTemplate::Arena3D)
            .expect("Arena3D scaffold must succeed");
        assert!(arena_dir.join("project.sag.ron").is_file());
        assert!(arena_dir.join("volumes/starter_zone/volume.ron").is_file());
        assert!(arena_dir.join("volumes/starter_zone/brief.md").is_file());
        assert!(arena_dir.join("configs/movement.ron").is_file());
        assert!(arena_dir.join("configs/dash.ron").is_file());
        assert!(arena_dir.join("assets/slots.ron").is_file());
        assert!(arena_dir.join("assets/overrides/.gitkeep").is_file());
        assert!(arena_dir.join("blueprints").is_dir());
        assert!(arena_dir.join("world/levels/main.ron").is_file());
        assert!(arena_dir.join(".sag/AGENT_QUICKSTART.md").is_file());

        let mut arena_engine = EngineRunner::load(&arena_dir, false).expect("Arena3D must load");
        assert_eq!(arena_engine.project_name(), "My Test Arena");
        assert_eq!(arena_engine.entity_count(), 11);
        #[cfg(feature = "bus")]
        {
            let rt_arc = arena_engine.shared_runtime();
            let rt = rt_arc.read();
            let player_refs = rt
                .world
                .entities()
                .into_iter()
                .find(|&eid| rt.world.get_player_controlled(eid).is_some())
                .and_then(|eid| rt.world.get_semantic_meta(eid))
                .map(|m| m.config_refs.clone())
                .unwrap_or_default();
            assert_eq!(player_refs, vec!["movement".to_string(), "dash".to_string()]);
        }
        for _ in 0..10 {
            arena_engine.step_fixed(&InputFrame::default(), DEFAULT_FIXED_DT, false);
        }

        let sandbox_dir =
            scaffold_new_project(&parent, "Empty Sandbox", ProjectTemplate::EmptySandbox3D)
                .expect("EmptySandbox3D scaffold must succeed");
        let mut sandbox_engine =
            EngineRunner::load(&sandbox_dir, false).expect("EmptySandbox3D must load");
        assert_eq!(sandbox_engine.project_name(), "Empty Sandbox");
        assert_eq!(sandbox_engine.entity_count(), 3);
        #[cfg(feature = "bus")]
        {
            let rt_arc = sandbox_engine.shared_runtime();
            let rt = rt_arc.read();
            let player_refs = rt
                .world
                .entities()
                .into_iter()
                .find(|&eid| rt.world.get_player_controlled(eid).is_some())
                .and_then(|eid| rt.world.get_semantic_meta(eid))
                .map(|m| m.config_refs.clone())
                .unwrap_or_default();
            assert_eq!(player_refs, vec!["movement".to_string(), "dash".to_string()]);
        }
        for _ in 0..10 {
            sandbox_engine.step_fixed(&InputFrame::default(), DEFAULT_FIXED_DT, false);
        }

        let _ = fs::remove_dir_all(&parent);
    }

    #[test]
    fn locate_bundled_sample_finds_arena_proving_ground() {
        let found = locate_bundled_sample().expect("bundled sample must be located in repo");
        assert!(found.join("project.sag.ron").is_file());
    }
}
