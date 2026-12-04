use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::AssetError;

/// Compact 32-bit deterministic hash of a semantic slot path (e.g. `"slot://env/courtyard_pillar"`),
/// used for compact network replication and runtime lookup.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotId(pub u32);

impl SlotId {
    /// Computes a deterministic 32-bit `SlotId` from a slot identifier string via BLAKE3.
    pub fn from_slot_path(slot_path: &str) -> Self {
        let hash = blake3::hash(slot_path.as_bytes());
        let bytes = hash.as_bytes();
        Self(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

/// Gameplay role of an asset slot, determining its semantic proxy palette color.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SemanticRole {
    Cover,
    Hazard,
    Interactive,
    Spawn,
    Character,
    #[default]
    Environment,
}

impl SemanticRole {
    /// Returns the linear-space RGBA proxy tint color assigned to this semantic role:
    /// - `Cover`: Slate
    /// - `Hazard`: Amber
    /// - `Interactive`: Cyan
    /// - `Spawn`: Emerald
    /// - `Character`: Indigo
    /// - `Environment`: WarmGrey
    pub const fn proxy_rgba(&self) -> [f32; 4] {
        match self {
            SemanticRole::Cover => [0.36, 0.44, 0.54, 1.0],
            SemanticRole::Hazard => [0.95, 0.60, 0.12, 1.0],
            SemanticRole::Interactive => [0.14, 0.78, 0.88, 1.0],
            SemanticRole::Spawn => [0.16, 0.78, 0.46, 1.0],
            SemanticRole::Character => [0.35, 0.36, 0.86, 1.0],
            SemanticRole::Environment => [0.58, 0.56, 0.53, 1.0],
        }
    }
}

/// Asset media category represented by a slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AssetKind {
    #[default]
    Mesh3D,
    Sprite2D,
    Texture,
    Audio,
}

/// Canonical local-space pivot convention for an asset slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PivotKind {
    #[default]
    BottomCenter,
    Center,
}

/// Procedural parametric greybox recipe used to generate the fallback proxy mesh.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ProxyRecipe {
    ChamferedBox { bevel: f32, grid_scale_m: f32 },
    Cylinder { segments: u32 },
    Capsule { segments: u32 },
    StairRamp { steps: u32 },
    Archway { thickness: f32 },
    Plane,
}

impl Default for ProxyRecipe {
    fn default() -> Self {
        Self::ChamferedBox {
            bevel: 0.05,
            grid_scale_m: 1.0,
        }
    }
}

/// Axis-aligned bounding box in local space.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for Aabb {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Aabb {
    /// Zero-sized bounding box at the origin.
    pub const ZERO: Self = Self {
        min: [0.0, 0.0, 0.0],
        max: [0.0, 0.0, 0.0],
    };

    /// Creates a new AABB from minimum and maximum corners.
    pub const fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    /// Returns the full `[width, height, depth]` extents (`max - min`).
    pub fn extents(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    /// Returns half-extents (`(max - min) * 0.5`).
    pub fn half_extents(&self) -> [f32; 3] {
        [
            (self.max[0] - self.min[0]) * 0.5,
            (self.max[1] - self.min[1]) * 0.5,
            (self.max[2] - self.min[2]) * 0.5,
        ]
    }

    /// Returns the center point `(min + max) * 0.5`.
    pub fn center(&self) -> [f32; 3] {
        [
            (self.min[0] + self.max[0]) * 0.5,
            (self.min[1] + self.max[1]) * 0.5,
            (self.min[2] + self.max[2]) * 0.5,
        ]
    }

    /// Computes the tightest AABB enclosing all provided 3D points.
    /// Returns [`Aabb::ZERO`] if the iterator yields no points.
    pub fn from_points<I>(points: I) -> Self
    where
        I: IntoIterator,
        I::Item: Borrow<[f32; 3]>,
    {
        let mut iter = points.into_iter();
        let Some(first) = iter.next() else {
            return Self::ZERO;
        };
        let p0 = *first.borrow();
        let mut min = p0;
        let mut max = p0;

        for item in iter {
            let p = *item.borrow();
            for i in 0..3 {
                if p[i] < min[i] {
                    min[i] = p[i];
                }
                if p[i] > max[i] {
                    max[i] = p[i];
                }
            }
        }

        Self { min, max }
    }
}

/// Named local attachment point required or provided by a slot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SocketDef {
    pub name: String,
    pub local_pos: [f32; 3],
    pub local_rot_deg: [f32; 3],
}

/// Triangle and texture resolution budgets enforced by the contract validator.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshBudget {
    pub max_triangles_pc: u32,
    pub max_triangles_mobile: u32,
    pub max_tex_dim: u32,
}

impl Default for MeshBudget {
    fn default() -> Self {
        Self {
            max_triangles_pc: 4000,
            max_triangles_mobile: 1200,
            max_tex_dim: 1024,
        }
    }
}

/// Canonical gameplay collision shape bound to the slot contract.
#[derive(Copy, Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub enum ColliderSpec {
    #[default]
    None,
    Box {
        half_extents: [f32; 3],
    },
    Capsule {
        radius: f32,
        half_height: f32,
    },
    Cylinder {
        radius: f32,
        half_height: f32,
    },
    ConvexHull,
    TriMesh,
}

/// Controls which art sources are permitted to override a slot's procedural proxy.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum OverridePolicy {
    #[default]
    AllowHumanAndAi,
    HumanOnly,
    ProxyOnly,
}

/// Resolved source backing an active asset in [`crate::registry::AssetRegistry`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AssetSource {
    ProceduralProxy,
    AiPlaceholder(PathBuf),
    HumanOverride(PathBuf),
}

/// Typed asset slot contract stored inside `assets/slots.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssetSlot {
    pub kind: AssetKind,
    pub semantic_role: SemanticRole,
    pub bounds_local: Aabb,
    #[serde(default)]
    pub pivot: PivotKind,
    #[serde(default)]
    pub collider: ColliderSpec,
    #[serde(default)]
    pub proxy_recipe: ProxyRecipe,
    #[serde(default)]
    pub sockets: Vec<SocketDef>,
    #[serde(default)]
    pub budgets: MeshBudget,
    #[serde(default)]
    pub override_policy: OverridePolicy,
}

/// Root manifest persisted as deterministic RON (`assets/slots.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssetSlotManifest {
    pub schema_version: u32,
    pub slots: BTreeMap<String, AssetSlot>,
}

impl Default for AssetSlotManifest {
    fn default() -> Self {
        Self::new()
    }
}

impl AssetSlotManifest {
    /// Current schema version for `assets/slots.ron`.
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;

    /// Creates an empty manifest at [`Self::CURRENT_SCHEMA_VERSION`].
    pub fn new() -> Self {
        Self {
            schema_version: Self::CURRENT_SCHEMA_VERSION,
            slots: BTreeMap::new(),
        }
    }

    /// Serializes this manifest to deterministic, human-readable RON.
    pub fn to_ron_string(&self) -> Result<String, AssetError> {
        let config = ron::ser::PrettyConfig::default()
            .struct_names(true)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        Ok(ron::ser::to_string_pretty(self, config)?)
    }

    /// Parses a manifest from a RON string.
    pub fn from_ron_str(input: &str) -> Result<Self, AssetError> {
        Ok(ron::from_str(input)?)
    }

    /// Loads a manifest from disk (e.g. `assets/slots.ron`).
    pub fn load_from_file(path: &Path) -> Result<Self, AssetError> {
        let content = std::fs::read_to_string(path).map_err(|source| AssetError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_ron_str(&content)
    }

    /// Saves this manifest deterministically to disk, creating parent directories if needed.
    pub fn save_to_file(&self, path: &Path) -> Result<(), AssetError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|source| AssetError::Io {
                    path: parent.to_path_buf(),
                    source,
                })?;
            }
        }
        let encoded = self.to_ron_string()?;
        std::fs::write(path, encoded).map_err(|source| AssetError::Io {
            path: path.to_path_buf(),
            source,
        })
    }
}
