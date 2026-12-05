//! v2.0 Object-Owned Asset Bundles (`objects/<archetype_id>/archetype.ron`),
//! PBR `MaterialSlot`s, `AudioSlot`s, `VfxSlot`s, and full-`Quat` `SocketTransform`s (`TDD-005` §3).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use crate::error::AssetError;
use crate::slots::{
    Aabb, AssetKind, AssetSlot, ColliderSpec, MeshBudget, OverridePolicy, PivotKind, ProxyRecipe,
    SemanticRole, SocketDef,
};

/// Full 3D socket transform preserving translation, `Quat` orientation, and scale (`OQ-14`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SocketTransform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for SocketTransform {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl SocketTransform {
    #[inline]
    pub fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            ..Self::default()
        }
    }

    #[inline]
    pub fn from_matrix(mat: Mat4) -> Self {
        let (scale, rotation, translation) = mat.to_scale_rotation_translation();
        Self {
            translation,
            rotation: rotation.normalize(),
            scale,
        }
    }

    #[inline]
    pub fn to_matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

/// Mesh auto-fit scaling policy (`OQ-15` — defaults to uniform aspect-preserving fit!).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AutoFitMode {
    #[default]
    UniformPreserveAspect,
    StretchExactBox,
}

/// glTF 2.0 Metallic-Roughness surface alpha blending mode (`OQ-02`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum AlphaMode {
    #[default]
    Opaque,
    Mask(f32),
    Blend,
}

/// Scalar PBR metallic-roughness factors (`TDD-005` §3).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PbrFactors {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: f32,
}

impl Default for PbrFactors {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.05,
            roughness: 0.65,
            emissive: 0.0,
        }
    }
}

/// Authored PBR material slot inside [`OwnedAssetSlots`] (`TDD-005` §3 & `OQ-02`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MaterialSlot {
    #[serde(default)]
    pub base_color_tex: Option<String>,
    #[serde(default)]
    pub normal_tex: Option<String>,
    #[serde(default)]
    pub orm_tex: Option<String>,
    #[serde(default)]
    pub emissive_tex: Option<String>,
    #[serde(default)]
    pub factors: PbrFactors,
    #[serde(default = "default_uv_scale_offset")]
    pub uv_scale_offset: [f32; 4],
    #[serde(default)]
    pub alpha_mode: AlphaMode,
    #[serde(default)]
    pub double_sided: bool,
}

const fn default_uv_scale_offset() -> [f32; 4] {
    [1.0, 1.0, 0.0, 0.0]
}

/// Built-in procedural acoustic synthesizer presets so greybox scenes sound alive before `.wav` art is dropped in (`TDD-007` §1, §6).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioFallbackSynth {
    #[default]
    StoneThud,
    LaserZap,
    Footstep,
    Explosion,
    PortalHum,
    DashWhoosh,
    MetalClang,
    AmbientWind,
}

/// Owned 3D audio slot inside [`OwnedAssetSlots`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioSlot {
    #[serde(default)]
    pub fallback_synth: AudioFallbackSynth,
    #[serde(default)]
    pub override_file: Option<String>,
    #[serde(default)]
    pub gain_db: f32,
    #[serde(default = "default_audio_max_distance")]
    pub max_distance_m: f32,
}

const fn default_audio_max_distance() -> f32 {
    32.0
}

impl Default for AudioSlot {
    fn default() -> Self {
        Self {
            fallback_synth: AudioFallbackSynth::StoneThud,
            override_file: None,
            gain_db: 0.0,
            max_distance_m: default_audio_max_distance(),
        }
    }
}

/// Owned VFX emitter slot inside [`OwnedAssetSlots`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VfxSlot {
    #[serde(default)]
    pub emitter_path: Option<String>,
}

/// Primary 3D mesh slot inside [`OwnedAssetSlots`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshSlot {
    #[serde(default)]
    pub proxy_recipe: ProxyRecipe,
    #[serde(default)]
    pub override_file: Option<String>,
    #[serde(default)]
    pub auto_fit_mode: AutoFitMode,
    #[serde(default)]
    pub budgets: MeshBudget,
}

/// Complete Object-Owned asset slots embedded inside `objects/<archetype_id>/archetype.ron` (`TDD-005` §3).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OwnedAssetSlots {
    #[serde(default)]
    pub mesh: MeshSlot,
    #[serde(default)]
    pub materials: BTreeMap<String, MaterialSlot>,
    #[serde(default)]
    pub audio: BTreeMap<String, AudioSlot>,
    #[serde(default)]
    pub vfx: BTreeMap<String, VfxSlot>,
}

/// Socket definition inside `objects/<archetype_id>/archetype.ron` preserving full `Quat` orientation (`TDD-005` §3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename = "SocketDef")]
pub struct ObjectSocketDef {
    pub name: String,
    #[serde(default)]
    pub translation: [f32; 3],
    #[serde(default = "default_identity_quat")]
    pub rotation_quat: [f32; 4],
    #[serde(default = "default_unit_scale")]
    pub scale: [f32; 3],
}

const fn default_identity_quat() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

const fn default_unit_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

impl ObjectSocketDef {
    pub fn to_socket_transform(&self) -> SocketTransform {
        SocketTransform {
            translation: Vec3::from(self.translation),
            rotation: Quat::from_array(self.rotation_quat).normalize(),
            scale: Vec3::from(self.scale),
        }
    }

    pub fn to_legacy_socket_def(&self) -> SocketDef {
        let q = Quat::from_array(self.rotation_quat).normalize();
        let (yaw, pitch, roll) = q.to_euler(EulerRot::YXZ);
        SocketDef {
            name: self.name.clone(),
            local_pos: self.translation,
            local_rot_deg: [yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees()],
        }
    }

    pub fn from_legacy_socket_def(legacy: &SocketDef) -> Self {
        let q = Quat::from_euler(
            EulerRot::YXZ,
            legacy.local_rot_deg[0].to_radians(),
            legacy.local_rot_deg[1].to_radians(),
            legacy.local_rot_deg[2].to_radians(),
        );
        Self {
            name: legacy.name.clone(),
            translation: legacy.local_pos,
            rotation_quat: q.to_array(),
            scale: [1.0, 1.0, 1.0],
        }
    }
}

const fn default_schema_v2() -> u32 {
    2
}

/// Validates that an `archetype_id` is a safe single-directory slug (`[a-zA-Z0-9_-]`, non-empty,
/// no `.`, `..`, `/`, `\`, or `:`) so `objects/<archetype_id>/` operations can never traverse paths.
pub fn is_valid_archetype_slug(slug: &str) -> bool {
    !slug.is_empty()
        && slug.len() <= 96
        && slug != "."
        && slug != ".."
        && slug
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

struct FlexMapKey(String);

impl<'de> Deserialize<'de> for FlexMapKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = FlexMapKey;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or RON struct field identifier")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(FlexMapKey(v.to_string()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(FlexMapKey(v))
            }
        }
        deserializer.deserialize_any(KeyVisitor)
    }
}

struct FlexJsonValue(serde_json::Value);

impl<'de> Deserialize<'de> for FlexJsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ValVisitor;
        impl<'de> Visitor<'de> for ValVisitor {
            type Value = FlexJsonValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON or RON component value")
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(FlexJsonValue(serde_json::Value::Bool(v)))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(FlexJsonValue(serde_json::Value::Number(v.into())))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(FlexJsonValue(serde_json::Value::Number(v.into())))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                let n = serde_json::Number::from_f64(v)
                    .ok_or_else(|| E::custom("non-finite float in component default"))?;
                Ok(FlexJsonValue(serde_json::Value::Number(n)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(FlexJsonValue(serde_json::Value::String(v.to_string())))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(FlexJsonValue(serde_json::Value::String(v)))
            }
            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(FlexJsonValue(serde_json::Value::Null))
            }
            fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
                FlexJsonValue::deserialize(d)
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(FlexJsonValue(serde_json::Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut vec = Vec::new();
                while let Some(elem) = seq.next_element::<FlexJsonValue>()? {
                    vec.push(elem.0);
                }
                Ok(FlexJsonValue(serde_json::Value::Array(vec)))
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut obj = serde_json::Map::new();
                while let Some((k, v)) = map.next_entry::<FlexMapKey, FlexJsonValue>()? {
                    obj.insert(k.0, v.0);
                }
                Ok(FlexJsonValue(serde_json::Value::Object(obj)))
            }
        }
        deserializer.deserialize_any(ValVisitor)
    }
}

fn deserialize_components_map<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, serde_json::Value>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = BTreeMap::<String, FlexJsonValue>::deserialize(deserializer)?;
    Ok(raw.into_iter().map(|(k, v)| (k, v.0)).collect())
}

/// Canonical v2.0 `objects/<archetype_id>/archetype.ron` bundle manifest (`TDD-005` §3).
///
/// Serializes with RON struct name `ObjectArchetypeManifest` so disk files match `TDD-005` §3 verbatim!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename = "ObjectArchetypeManifest")]
pub struct ObjectBundleManifest {
    #[serde(default = "default_schema_v2")]
    pub schema_version: u32,
    pub archetype_id: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub semantic_role: SemanticRole,
    #[serde(default)]
    pub config_refs: Vec<String>,
    #[serde(default)]
    pub bounds_local: Aabb,
    #[serde(default)]
    pub pivot: PivotKind,
    #[serde(default)]
    pub collider: ColliderSpec,
    #[serde(default, deserialize_with = "deserialize_components_map")]
    pub components: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub assets: OwnedAssetSlots,
    #[serde(default)]
    pub sockets: Vec<ObjectSocketDef>,
    #[serde(default)]
    pub override_policy: OverridePolicy,
    /// Optional legacy `slot://...` alias (e.g. `"slot://env/courtyard_pillar"`) for 100% seamless migration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_slot_alias: Option<String>,
}

impl ObjectBundleManifest {
    pub const CURRENT_SCHEMA_VERSION: u32 = 2;

    /// Converts an `ObjectBundleManifest` to an `AssetSlot` contract for procedural proxy generation & validation.
    pub fn to_asset_slot(&self) -> AssetSlot {
        AssetSlot {
            kind: AssetKind::Mesh3D,
            semantic_role: self.semantic_role,
            bounds_local: self.bounds_local,
            pivot: self.pivot,
            collider: self.collider,
            proxy_recipe: self.assets.mesh.proxy_recipe,
            sockets: self
                .sockets
                .iter()
                .map(ObjectSocketDef::to_legacy_socket_def)
                .collect(),
            budgets: self.assets.mesh.budgets,
            override_policy: self.override_policy,
        }
    }

    /// Creates a v2.0 `ObjectBundleManifest` from a legacy v1 `AssetSlot`.
    pub fn from_legacy_slot(
        archetype_id: impl Into<String>,
        display_name: impl Into<String>,
        legacy_slot_id: Option<String>,
        slot: &AssetSlot,
    ) -> Self {
        Self {
            schema_version: Self::CURRENT_SCHEMA_VERSION,
            archetype_id: archetype_id.into(),
            display_name: display_name.into(),
            semantic_role: slot.semantic_role,
            config_refs: Vec::new(),
            bounds_local: slot.bounds_local,
            pivot: slot.pivot,
            collider: slot.collider,
            components: BTreeMap::new(),
            assets: OwnedAssetSlots {
                mesh: MeshSlot {
                    proxy_recipe: slot.proxy_recipe,
                    override_file: None,
                    auto_fit_mode: AutoFitMode::UniformPreserveAspect,
                    budgets: slot.budgets,
                },
                materials: BTreeMap::new(),
                audio: BTreeMap::new(),
                vfx: BTreeMap::new(),
            },
            sockets: slot
                .sockets
                .iter()
                .map(ObjectSocketDef::from_legacy_socket_def)
                .collect(),
            override_policy: slot.override_policy,
            legacy_slot_alias: legacy_slot_id,
        }
    }

    pub fn to_ron_string(&self) -> Result<String, AssetError> {
        let pretty = ron::ser::PrettyConfig::default()
            .struct_names(true)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        Ok(ron::ser::to_string_pretty(self, pretty)?)
    }

    pub fn from_ron_str(raw: &str) -> Result<Self, AssetError> {
        let ron_opts = ron::Options::default()
            .with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME);
        Ok(ron_opts.from_str(raw)?)
    }

    pub fn load_from_file(path: &Path) -> Result<Self, AssetError> {
        let raw = fs::read_to_string(path).map_err(|source| AssetError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_ron_str(&raw)
    }

    /// Saves `objects/<archetype_id>/archetype.ron` atomically (`temp` + `rename`) and ensures `overrides/` exists.
    pub fn save_to_objects_dir(&self, objects_root: &Path) -> Result<PathBuf, AssetError> {
        if !is_valid_archetype_slug(&self.archetype_id) {
            return Err(AssetError::InvalidArchetypeId(self.archetype_id.clone()));
        }
        let bundle_dir = objects_root.join(&self.archetype_id);
        let overrides_dir = bundle_dir.join("overrides");
        fs::create_dir_all(&overrides_dir).map_err(|source| AssetError::Io {
            path: overrides_dir,
            source,
        })?;
        let target = bundle_dir.join("archetype.ron");
        let tmp = bundle_dir.join(".archetype.ron.tmp");
        let encoded = self.to_ron_string()?;
        fs::write(&tmp, encoded).map_err(|source| AssetError::Io {
            path: tmp.clone(),
            source,
        })?;
        if let Err(err) = fs::rename(&tmp, &target) {
            let _ = fs::remove_file(&tmp);
            return Err(AssetError::Io {
                path: target,
                source: err,
            });
        }
        Ok(target)
    }
}

/// Scans `<project_root>/objects/*/archetype.ron` in deterministic sorted slug order.
pub fn load_object_bundles_from_dir(
    objects_root: &Path,
) -> Result<BTreeMap<String, ObjectBundleManifest>, AssetError> {
    let mut out = BTreeMap::new();
    if !objects_root.is_dir() {
        return Ok(out);
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(objects_root)
        .map_err(|source| AssetError::Io {
            path: objects_root.to_path_buf(),
            source,
        })?
        .filter_map(|e| e.ok().map(|d| d.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();

    for dir in entries {
        let manifest_path = dir.join("archetype.ron");
        if manifest_path.is_file() {
            let mut bundle = ObjectBundleManifest::load_from_file(&manifest_path)?;
            if bundle.archetype_id.is_empty() {
                if let Some(slug) = dir.file_name().and_then(|s| s.to_str()) {
                    bundle.archetype_id = slug.to_string();
                }
            }
            if bundle.display_name.is_empty() {
                bundle.display_name = bundle.archetype_id.clone();
            }
            out.insert(bundle.archetype_id.clone(), bundle);
        }
    }
    Ok(out)
}
