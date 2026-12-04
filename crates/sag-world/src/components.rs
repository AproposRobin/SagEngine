use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Bitmask type identifying the set of core components present on an archetype.
pub type ComponentMask = u64;

pub const COMP_BIT_LOCAL_TRANSFORM: u8 = 0;
pub const COMP_BIT_GLOBAL_TRANSFORM: u8 = 1;
pub const COMP_BIT_VELOCITY: u8 = 2;
pub const COMP_BIT_HEALTH: u8 = 3;
pub const COMP_BIT_DASH_STATE: u8 = 4;
pub const COMP_BIT_PLAYER_CONTROLLED: u8 = 5;
pub const COMP_BIT_PHYSICS_BODY: u8 = 6;
pub const COMP_BIT_SEMANTIC_META: u8 = 7;

pub const COMP_LOCAL_TRANSFORM: ComponentMask = 1 << COMP_BIT_LOCAL_TRANSFORM;
pub const COMP_GLOBAL_TRANSFORM: ComponentMask = 1 << COMP_BIT_GLOBAL_TRANSFORM;
pub const COMP_VELOCITY: ComponentMask = 1 << COMP_BIT_VELOCITY;
pub const COMP_HEALTH: ComponentMask = 1 << COMP_BIT_HEALTH;
pub const COMP_DASH_STATE: ComponentMask = 1 << COMP_BIT_DASH_STATE;
pub const COMP_PLAYER_CONTROLLED: ComponentMask = 1 << COMP_BIT_PLAYER_CONTROLLED;
pub const COMP_PHYSICS_BODY: ComponentMask = 1 << COMP_BIT_PHYSICS_BODY;
pub const COMP_SEMANTIC_META: ComponentMask = 1 << COMP_BIT_SEMANTIC_META;

/// Local-space TRS transform relative to the entity's parent (or world origin for roots).
#[derive(Copy, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct LocalTransform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for LocalTransform {
    #[inline]
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl LocalTransform {
    /// Construct a transform at `position` with identity rotation and unit scale.
    #[inline]
    pub fn from_position(position: Vec3) -> Self {
        Self {
            position,
            ..Self::default()
        }
    }

    /// Convert this TRS transform into a 4x4 homogeneous transform matrix.
    #[inline]
    pub fn to_matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hash_vec3(hasher, self.position);
        hash_quat(hasher, self.rotation);
        hash_vec3(hasher, self.scale);
    }
}

/// World-space 4x4 transform matrix computed by `HierarchyGraph::sync_transforms`.
#[derive(Copy, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GlobalTransform {
    pub matrix: Mat4,
}

impl Default for GlobalTransform {
    #[inline]
    fn default() -> Self {
        Self {
            matrix: Mat4::IDENTITY,
        }
    }
}

impl GlobalTransform {
    #[inline]
    pub fn from_matrix(matrix: Mat4) -> Self {
        Self { matrix }
    }

    /// Extract world-space translation from the matrix's 4th column.
    #[inline]
    pub fn translation(&self) -> Vec3 {
        self.matrix.w_axis.truncate()
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        for f in self.matrix.to_cols_array() {
            hash_f32(hasher, f);
        }
    }
}

/// Linear and angular velocity in world space (m/s and rad/s).
#[derive(Copy, Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct Velocity {
    pub linear: Vec3,
    pub angular: Vec3,
}

impl Velocity {
    #[inline]
    pub fn linear(linear: Vec3) -> Self {
        Self {
            linear,
            angular: Vec3::ZERO,
        }
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hash_vec3(hasher, self.linear);
        hash_vec3(hasher, self.angular);
    }
}

/// Entity health pool.
#[derive(Copy, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Health {
    pub current: f32,
    pub max: f32,
}

impl Default for Health {
    fn default() -> Self {
        Self {
            current: 100.0,
            max: 100.0,
        }
    }
}

impl Health {
    #[inline]
    pub fn new(max: f32) -> Self {
        Self { current: max, max }
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hash_f32(hasher, self.current);
        hash_f32(hasher, self.max);
    }
}

/// Dash ability state used by player movement / Tier-2 WASM dash plugin.
#[derive(Copy, Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct DashState {
    pub remaining_cd: f32,
    pub active_timer: f32,
}

impl DashState {
    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hash_f32(hasher, self.remaining_cd);
        hash_f32(hasher, self.active_timer);
    }
}

/// Marker & locomotion parameters for player-controlled characters.
#[derive(Copy, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct PlayerControlled {
    pub move_speed: f32,
    pub jump_force: f32,
    pub grounded: bool,
}

impl Default for PlayerControlled {
    fn default() -> Self {
        Self {
            move_speed: 6.0,
            jump_force: 7.5,
            grounded: false,
        }
    }
}

impl PlayerControlled {
    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hash_f32(hasher, self.move_speed);
        hash_f32(hasher, self.jump_force);
        hasher.update(&[u8::from(self.grounded)]);
    }
}

/// Geometric collider shape specification.
#[derive(Copy, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum ColliderSpec {
    Box { half_extents: Vec3 },
    Capsule { radius: f32, half_height: f32 },
    Sphere { radius: f32 },
}

impl Default for ColliderSpec {
    fn default() -> Self {
        Self::Box {
            half_extents: Vec3::splat(0.5),
        }
    }
}

impl ColliderSpec {
    /// Conservative local-space AABB half-extents for spatial probes.
    #[inline]
    pub fn half_extents_aabb(self) -> Vec3 {
        match self {
            ColliderSpec::Box { half_extents } => half_extents.abs(),
            ColliderSpec::Capsule {
                radius,
                half_height,
            } => Vec3::new(radius.abs(), half_height.abs() + radius.abs(), radius.abs()),
            ColliderSpec::Sphere { radius } => Vec3::splat(radius.abs()),
        }
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        match *self {
            ColliderSpec::Box { half_extents } => {
                hasher.update(&[0]);
                hash_vec3(hasher, half_extents);
            }
            ColliderSpec::Capsule {
                radius,
                half_height,
            } => {
                hasher.update(&[1]);
                hash_f32(hasher, radius);
                hash_f32(hasher, half_height);
            }
            ColliderSpec::Sphere { radius } => {
                hasher.update(&[2]);
                hash_f32(hasher, radius);
            }
        }
    }
}

/// Rigid-body motion class for Rapier3D simulation.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default, Serialize, Deserialize)]
pub enum BodyKind {
    #[default]
    Static,
    Dynamic,
    Kinematic,
}

/// Rigid-body + collider configuration bridged to `rapier3d`.
#[derive(Copy, Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct PhysicsBody {
    pub kind: BodyKind,
    pub collider: ColliderSpec,
    pub ccd: bool,
}

impl PhysicsBody {
    #[inline]
    pub fn static_box(half_extents: Vec3) -> Self {
        Self {
            kind: BodyKind::Static,
            collider: ColliderSpec::Box { half_extents },
            ccd: false,
        }
    }

    #[inline]
    pub fn dynamic_box(half_extents: Vec3, ccd: bool) -> Self {
        Self {
            kind: BodyKind::Dynamic,
            collider: ColliderSpec::Box { half_extents },
            ccd,
        }
    }

    #[inline]
    pub fn dynamic_capsule(radius: f32, half_height: f32, ccd: bool) -> Self {
        Self {
            kind: BodyKind::Dynamic,
            collider: ColliderSpec::Capsule {
                radius,
                half_height,
            },
            ccd,
        }
    }

    #[inline]
    pub fn dynamic_sphere(radius: f32, ccd: bool) -> Self {
        Self {
            kind: BodyKind::Dynamic,
            collider: ColliderSpec::Sphere { radius },
            ccd,
        }
    }

    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        let kind_tag: u8 = match self.kind {
            BodyKind::Static => 0,
            BodyKind::Dynamic => 1,
            BodyKind::Kinematic => 2,
        };
        hasher.update(&[kind_tag]);
        self.collider.hash_into(hasher);
        hasher.update(&[u8::from(self.ccd)]);
    }
}

/// AI-readable semantic metadata binding an entity to asset slots, volumes, blueprints, and shared configs.
#[derive(Clone, Eq, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct SemanticMeta {
    pub name: String,
    pub role: String,
    pub slot_id: String,
    pub volume_id: Option<String>,
    pub blueprint_id: Option<String>,
    #[serde(default)]
    pub config_refs: Vec<String>,
}

impl SemanticMeta {
    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hash_str(hasher, &self.name);
        hash_str(hasher, &self.role);
        hash_str(hasher, &self.slot_id);
        hash_opt_str(hasher, self.volume_id.as_deref());
        hash_opt_str(hasher, self.blueprint_id.as_deref());
        hasher.update(&(self.config_refs.len() as u64).to_le_bytes());
        for cfg_ref in &self.config_refs {
            hash_str(hasher, cfg_ref);
        }
    }
}

/// Canonicalize `f32` before hashing (`-0.0 -> +0.0`, canonical NaN bit pattern).
#[inline]
pub(crate) fn hash_f32(hasher: &mut blake3::Hasher, value: f32) {
    let bits = if value == 0.0 {
        0.0f32.to_bits()
    } else if value.is_nan() {
        0x7FC0_0000u32
    } else {
        value.to_bits()
    };
    hasher.update(&bits.to_le_bytes());
}

#[inline]
pub(crate) fn hash_vec3(hasher: &mut blake3::Hasher, v: Vec3) {
    hash_f32(hasher, v.x);
    hash_f32(hasher, v.y);
    hash_f32(hasher, v.z);
}

#[inline]
pub(crate) fn hash_quat(hasher: &mut blake3::Hasher, q: Quat) {
    hash_f32(hasher, q.x);
    hash_f32(hasher, q.y);
    hash_f32(hasher, q.z);
    hash_f32(hasher, q.w);
}

#[inline]
pub(crate) fn hash_str(hasher: &mut blake3::Hasher, s: &str) {
    hasher.update(&(s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

#[inline]
pub(crate) fn hash_opt_str(hasher: &mut blake3::Hasher, s: Option<&str>) {
    match s {
        Some(v) => {
            hasher.update(&[1]);
            hash_str(hasher, v);
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_meta_config_refs_serde_default_and_hash() {
        // Legacy RON without config_refs must deserialize cleanly with empty Vec.
        let legacy_ron = r#"SemanticMeta(
            name: "Pillar",
            role: "cover",
            slot_id: "slot://env/pillar",
            volume_id: None,
            blueprint_id: None,
        )"#;
        let legacy: SemanticMeta = ron::from_str(legacy_ron).expect("legacy SemanticMeta");
        assert!(legacy.config_refs.is_empty());

        let mut with_refs = legacy.clone();
        with_refs.config_refs = vec!["movement".to_string(), "dash".to_string()];

        let ron_out = ron::to_string(&with_refs).expect("serialize");
        let roundtrip: SemanticMeta = ron::from_str(&ron_out).expect("deserialize");
        assert_eq!(roundtrip.config_refs, vec!["movement", "dash"]);

        // Hash must change when config_refs changes and remain deterministic.
        let hash_of = |m: &SemanticMeta| {
            let mut h = blake3::Hasher::new();
            m.hash_into(&mut h);
            *h.finalize().as_bytes()
        };
        assert_ne!(hash_of(&legacy), hash_of(&with_refs));
        assert_eq!(hash_of(&with_refs), hash_of(&roundtrip));

        let mut reordered = with_refs.clone();
        reordered.config_refs.reverse();
        assert_ne!(hash_of(&with_refs), hash_of(&reordered));
    }
}
