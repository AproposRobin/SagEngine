//! Informative Volume schemas and deterministic on-disk persistence (`volumes/<id>/volume.ron`).

use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Coarse 3D spatial shape for an [`InformativeVolume`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VolumeShape {
    OrientedBox {
        center: [f32; 3],
        half_extents: [f32; 3],
        #[serde(default)]
        yaw_deg: f32,
    },
    Cylinder {
        center: [f32; 3],
        radius: f32,
        half_height: f32,
    },
    SplinePrism {
        points: Vec<[f32; 2]>,
        base_y: f32,
        height: f32,
    },
}

impl Default for VolumeShape {
    fn default() -> Self {
        Self::OrientedBox {
            center: [0.0, 2.0, 0.0],
            half_extents: [8.0, 4.0, 8.0],
            yaw_deg: 0.0,
        }
    }
}

impl VolumeShape {
    /// Returns the approximate world-space center of this volume.
    pub fn center(&self) -> Vec3 {
        match self {
            VolumeShape::OrientedBox { center, .. } => Vec3::from_array(*center),
            VolumeShape::Cylinder { center, .. } => Vec3::from_array(*center),
            VolumeShape::SplinePrism {
                points,
                base_y,
                height,
            } => {
                if points.is_empty() {
                    return Vec3::new(0.0, *base_y + *height * 0.5, 0.0);
                }
                let (mut sx, mut sz) = (0.0f32, 0.0f32);
                for p in points {
                    sx += p[0];
                    sz += p[1];
                }
                let n = points.len() as f32;
                Vec3::new(sx / n, *base_y + *height * 0.5, sz / n)
            }
        }
    }

    /// Returns a conservative world-space `(min, max)` AABB enclosing this volume.
    pub fn aabb(&self) -> (Vec3, Vec3) {
        match self {
            VolumeShape::OrientedBox {
                center,
                half_extents,
                yaw_deg,
            } => {
                let c = Vec3::from_array(*center);
                let he = Vec3::from_array(*half_extents).abs();
                let rad = yaw_deg.to_radians();
                let cos = rad.cos().abs();
                let sin = rad.sin().abs();
                let rx = he.x * cos + he.z * sin;
                let rz = he.x * sin + he.z * cos;
                let ext = Vec3::new(rx, he.y, rz);
                (c - ext, c + ext)
            }
            VolumeShape::Cylinder {
                center,
                radius,
                half_height,
            } => {
                let c = Vec3::from_array(*center);
                let ext = Vec3::new(radius.abs(), half_height.abs(), radius.abs());
                (c - ext, c + ext)
            }
            VolumeShape::SplinePrism {
                points,
                base_y,
                height,
            } => {
                if points.is_empty() {
                    let lo = Vec3::new(0.0, *base_y, 0.0);
                    let hi = Vec3::new(0.0, *base_y + height.max(0.0), 0.0);
                    return (lo, hi);
                }
                let mut min_x = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut min_z = f32::INFINITY;
                let mut max_z = f32::NEG_INFINITY;
                for p in points {
                    min_x = min_x.min(p[0]);
                    max_x = max_x.max(p[0]);
                    min_z = min_z.min(p[1]);
                    max_z = max_z.max(p[1]);
                }
                (
                    Vec3::new(min_x, *base_y, min_z),
                    Vec3::new(max_x, *base_y + height.max(0.0), max_z),
                )
            }
        }
    }

    /// Tests whether world-space `point` lies inside (or on the boundary of) this volume.
    pub fn contains_point(&self, point: Vec3) -> bool {
        match self {
            VolumeShape::OrientedBox {
                center,
                half_extents,
                yaw_deg,
            } => {
                let rel = point - Vec3::from_array(*center);
                let rad = (-yaw_deg).to_radians();
                let (sin, cos) = rad.sin_cos();
                let local_x = rel.x * cos - rel.z * sin;
                let local_z = rel.x * sin + rel.z * cos;
                let he = Vec3::from_array(*half_extents).abs();
                local_x.abs() <= he.x && rel.y.abs() <= he.y && local_z.abs() <= he.z
            }
            VolumeShape::Cylinder {
                center,
                radius,
                half_height,
            } => {
                let rel = point - Vec3::from_array(*center);
                let horiz_sq = rel.x * rel.x + rel.z * rel.z;
                rel.y.abs() <= half_height.abs() && horiz_sq <= radius.abs() * radius.abs()
            }
            VolumeShape::SplinePrism {
                points,
                base_y,
                height,
            } => {
                if points.len() < 3 {
                    return false;
                }
                if point.y < *base_y || point.y > *base_y + height.max(0.0) {
                    return false;
                }
                point_in_polygon_2d(point.x, point.z, points)
            }
        }
    }
}

fn point_in_polygon_2d(x: f32, z: f32, poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i][0];
        let zi = poly[i][1];
        let xj = poly[j][0];
        let zj = poly[j][1];
        let denom = zj - zi;
        if (zi > z) != (zj > z) && denom.abs() > 1e-8 {
            let x_cross = (xj - xi) * (z - zi) / denom + xi;
            if x < x_cross {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Named spatial entry/exit marker on a volume boundary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortalDef {
    pub name: String,
    pub pos: [f32; 3],
    #[serde(default)]
    pub facing_deg: f32,
}

/// Reference mood/architecture image with optional caption file for text-only local LLMs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefImage {
    pub file: String,
    #[serde(default)]
    pub caption_file: String,
}

/// Gameplay and traversal constraints attached to an [`InformativeVolume`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VolumeConstraints {
    #[serde(default = "default_traversal_clearance")]
    pub traversal_clearance_min_m: f32,
    #[serde(default)]
    pub max_jump_gap_m: f32,
    #[serde(default = "default_max_dynamic_entities")]
    pub max_dynamic_entities: u32,
    #[serde(default)]
    pub role_tags: Vec<String>,
    #[serde(default)]
    pub portals: Vec<PortalDef>,
}

fn default_traversal_clearance() -> f32 {
    1.2
}

fn default_max_dynamic_entities() -> u32 {
    32
}

impl Default for VolumeConstraints {
    fn default() -> Self {
        Self {
            traversal_clearance_min_m: default_traversal_clearance(),
            max_jump_gap_m: 0.0,
            max_dynamic_entities: default_max_dynamic_entities(),
            role_tags: Vec::new(),
            portals: Vec::new(),
        }
    }
}

/// Human-authored 3D spatial design region carrying Markdown design intent, reference images,
/// and gameplay constraints (`volumes/<id>/volume.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InformativeVolume {
    pub id: String,
    pub name: String,
    pub shape: VolumeShape,
    #[serde(default = "default_brief_path")]
    pub brief_path: String,
    #[serde(default)]
    pub ref_images: Vec<RefImage>,
    #[serde(default)]
    pub constraints: VolumeConstraints,
    #[serde(default)]
    pub locked: bool,
}

fn default_brief_path() -> String {
    "brief.md".to_string()
}

/// Maps a canonical volume ID (e.g., `"vol/south_entry"`) to its on-disk directory slug (`"south_entry"`).
pub fn volume_dir_slug(volume_id: &str) -> String {
    let trimmed = volume_id.strip_prefix("vol/").unwrap_or(volume_id);
    trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Returns the canonical directory path `<project_root>/volumes/<slug>`.
pub fn volume_dir_path(project_root: &Path, volume_id: &str) -> PathBuf {
    project_root.join("volumes").join(volume_dir_slug(volume_id))
}

/// Loads all `volumes/*/volume.ron` manifests in deterministic sorted path order.
pub fn load_volumes_from_project(
    project_root: &Path,
) -> Result<BTreeMap<String, InformativeVolume>, String> {
    let volumes_dir = project_root.join("volumes");
    if !volumes_dir.exists() {
        return Ok(BTreeMap::new());
    }

    let mut subdirs = Vec::new();
    for entry in std::fs::read_dir(&volumes_dir).map_err(|e| format!("read volumes dir: {e}"))? {
        let entry = entry.map_err(|e| format!("read volumes entry: {e}"))?;
        let path = entry.path();
        if path.is_dir() {
            subdirs.push(path);
        }
    }
    subdirs.sort();

    let mut volumes = BTreeMap::new();
    for dir in subdirs {
        let ron_path = dir.join("volume.ron");
        if !ron_path.is_file() {
            continue;
        }
        let raw = std::fs::read_to_string(&ron_path)
            .map_err(|e| format!("read {}: {e}", ron_path.display()))?;
        let vol: InformativeVolume =
            ron::de::from_str(&raw).map_err(|e| format!("parse {}: {e}", ron_path.display()))?;
        volumes.insert(vol.id.clone(), vol);
    }

    Ok(volumes)
}

/// Saves `volume` deterministically to `<project_root>/volumes/<slug>/volume.ron`
/// and optionally writes `brief.md` and creates `refs/`.
pub fn save_volume_to_project(
    project_root: &Path,
    volume: &InformativeVolume,
    brief_markdown: Option<&str>,
) -> Result<PathBuf, String> {
    let dir = volume_dir_path(project_root, &volume.id);
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let refs_dir = dir.join("refs");
    if !volume.ref_images.is_empty() {
        std::fs::create_dir_all(&refs_dir)
            .map_err(|e| format!("create {}: {e}", refs_dir.display()))?;
    }

    let pretty = ron::ser::PrettyConfig::new()
        .struct_names(true)
        .indentor("    ".to_string())
        .new_line("\n".to_string());
    let encoded =
        ron::ser::to_string_pretty(volume, pretty).map_err(|e| format!("serialize volume: {e}"))?;
    let ron_path = dir.join("volume.ron");
    std::fs::write(&ron_path, encoded)
        .map_err(|e| format!("write {}: {e}", ron_path.display()))?;

    if let Some(brief) = brief_markdown {
        let brief_rel = if volume.brief_path.is_empty() {
            "brief.md"
        } else {
            &volume.brief_path
        };
        let brief_path = dir.join(brief_rel);
        std::fs::write(&brief_path, brief)
            .map_err(|e| format!("write {}: {e}", brief_path.display()))?;
    }

    Ok(ron_path)
}

/// Deletes `<project_root>/volumes/<slug>` recursively from disk if present.
/// Returns `Ok(true)` if a directory was removed, `Ok(false)` if it did not exist.
pub fn delete_volume_from_project(project_root: &Path, volume_id: &str) -> Result<bool, String> {
    let dir = volume_dir_path(project_root, volume_id);
    if !dir.exists() {
        return Ok(false);
    }
    std::fs::remove_dir_all(&dir).map_err(|e| format!("delete {}: {e}", dir.display()))?;
    Ok(true)
}

/// Reads the Markdown design brief for `volume`, if present on disk.
pub fn load_volume_brief(project_root: &Path, volume: &InformativeVolume) -> Option<String> {
    let dir = volume_dir_path(project_root, &volume.id);
    let brief_rel = if volume.brief_path.is_empty() {
        "brief.md"
    } else {
        &volume.brief_path
    };
    std::fs::read_to_string(dir.join(brief_rel)).ok()
}

/// Loads any reference-image caption files for text-only LLMs (`(image_file, caption_text)`).
pub fn load_volume_ref_captions(
    project_root: &Path,
    volume: &InformativeVolume,
) -> Vec<(String, String)> {
    let dir = volume_dir_path(project_root, &volume.id);
    let mut out = Vec::new();
    for img in &volume.ref_images {
        if !img.caption_file.is_empty() {
            if let Ok(caption) = std::fs::read_to_string(dir.join(&img.caption_file)) {
                out.push((img.file.clone(), caption));
            }
        }
    }
    out
}

/// Returns a compact JSON schema + minimal RON example for `sag schema volume`.
pub fn volume_schema_json() -> serde_json::Value {
    serde_json::json!({
        "title": "InformativeVolume",
        "kind": "volume",
        "fields": {
            "id": "String (e.g. 'vol/sunken_courtyard')",
            "name": "String",
            "shape": "OrientedBox { center, half_extents, yaw_deg } | Cylinder { center, radius, half_height } | SplinePrism { points, base_y, height }",
            "brief_path": "String (default 'brief.md')",
            "ref_images": "Vec<RefImage { file, caption_file }>",
            "constraints": "VolumeConstraints { traversal_clearance_min_m, max_jump_gap_m, max_dynamic_entities, role_tags, portals }",
            "locked": "bool"
        },
        "example": "InformativeVolume(\n    id: \"vol/courtyard\",\n    name: \"Courtyard\",\n    shape: OrientedBox(center: (0.0, 4.0, -18.0), half_extents: (16.0, 6.0, 14.0), yaw_deg: 0.0),\n    brief_path: \"brief.md\",\n    ref_images: [],\n    constraints: VolumeConstraints(\n        traversal_clearance_min_m: 1.2,\n        max_jump_gap_m: 3.5,\n        max_dynamic_entities: 40,\n        role_tags: [\"combat_arena\"],\n        portals: [],\n    ),\n    locked: false,\n)"
    })
}
