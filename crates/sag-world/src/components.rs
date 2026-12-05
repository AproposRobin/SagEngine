//! Core ECS components, dynamic `ComponentTypeInfo` descriptors (`0..=65,534`),
//! `SocketDef`, and `ObjectArchetypeManifest` (`TDD-004`).

use std::any::TypeId;
use std::collections::BTreeMap;
use std::mem::{align_of, size_of};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use sag_sdk::PawnInputState;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::cell::WorldPos;
use crate::entity::{
    ArchetypeNetIndex, ComponentId, ObjectArchetypeId, SocketHash, FLAG16_INSTANCE_LOCKED,
};
use crate::gameplay::{Pawn, PlayerController, PlayerStart};

/// Bitmask type identifying the set of low-64 components present on an archetype.
pub type ComponentMask = u64;

pub const COMP_BIT_LOCAL_TRANSFORM: u8 = 0;
pub const COMP_BIT_GLOBAL_TRANSFORM: u8 = 1;
pub const COMP_BIT_VELOCITY: u8 = 2;
pub const COMP_BIT_HEALTH: u8 = 3;
pub const COMP_BIT_DASH_STATE: u8 = 4;
pub const COMP_BIT_PLAYER_CONTROLLED: u8 = 5;
pub const COMP_BIT_PHYSICS_BODY: u8 = 6;
pub const COMP_BIT_SEMANTIC_META: u8 = 7;
pub const COMP_BIT_WORLD_POS: u8 = 8;
pub const COMP_BIT_PREV_GLOBAL_TRANSFORM: u8 = 9;
pub const COMP_BIT_PAWN_INPUT: u8 = 10;
pub const COMP_BIT_ARCHETYPE_INSTANCE: u8 = 11;
pub const COMP_BIT_PLAYER_START: u8 = 12;
pub const COMP_BIT_PLAYER_CONTROLLER: u8 = 13;
pub const COMP_BIT_PAWN: u8 = 14;

pub const COMP_ID_LOCAL_TRANSFORM: ComponentId = ComponentId(0);
pub const COMP_ID_GLOBAL_TRANSFORM: ComponentId = ComponentId(1);
pub const COMP_ID_VELOCITY: ComponentId = ComponentId(2);
pub const COMP_ID_HEALTH: ComponentId = ComponentId(3);
pub const COMP_ID_DASH_STATE: ComponentId = ComponentId(4);
pub const COMP_ID_PLAYER_CONTROLLED: ComponentId = ComponentId(5);
pub const COMP_ID_PHYSICS_BODY: ComponentId = ComponentId(6);
pub const COMP_ID_SEMANTIC_META: ComponentId = ComponentId(7);
pub const COMP_ID_WORLD_POS: ComponentId = ComponentId(8);
pub const COMP_ID_PREV_GLOBAL_TRANSFORM: ComponentId = ComponentId(9);
pub const COMP_ID_PAWN_INPUT: ComponentId = ComponentId(10);
pub const COMP_ID_ARCHETYPE_INSTANCE: ComponentId = ComponentId(11);
pub const COMP_ID_PLAYER_START: ComponentId = ComponentId(12);
pub const COMP_ID_PLAYER_CONTROLLER: ComponentId = ComponentId(13);
pub const COMP_ID_PAWN: ComponentId = ComponentId(14);

/// First `ComponentId` available for dynamic user/plugin `Pod` components (`15..=65,534`).
pub const FIRST_DYNAMIC_COMPONENT_ID: u16 = 15;

pub const COMP_LOCAL_TRANSFORM: ComponentMask = 1 << COMP_BIT_LOCAL_TRANSFORM;
pub const COMP_GLOBAL_TRANSFORM: ComponentMask = 1 << COMP_BIT_GLOBAL_TRANSFORM;
pub const COMP_VELOCITY: ComponentMask = 1 << COMP_BIT_VELOCITY;
pub const COMP_HEALTH: ComponentMask = 1 << COMP_BIT_HEALTH;
pub const COMP_DASH_STATE: ComponentMask = 1 << COMP_BIT_DASH_STATE;
pub const COMP_PLAYER_CONTROLLED: ComponentMask = 1 << COMP_BIT_PLAYER_CONTROLLED;
pub const COMP_PHYSICS_BODY: ComponentMask = 1 << COMP_BIT_PHYSICS_BODY;
pub const COMP_SEMANTIC_META: ComponentMask = 1 << COMP_BIT_SEMANTIC_META;
pub const COMP_WORLD_POS: ComponentMask = 1 << COMP_BIT_WORLD_POS;
pub const COMP_PREV_GLOBAL_TRANSFORM: ComponentMask = 1 << COMP_BIT_PREV_GLOBAL_TRANSFORM;
pub const COMP_PAWN_INPUT: ComponentMask = 1 << COMP_BIT_PAWN_INPUT;
pub const COMP_ARCHETYPE_INSTANCE: ComponentMask = 1 << COMP_BIT_ARCHETYPE_INSTANCE;
pub const COMP_PLAYER_START: ComponentMask = 1 << COMP_BIT_PLAYER_START;
pub const COMP_PLAYER_CONTROLLER: ComponentMask = 1 << COMP_BIT_PLAYER_CONTROLLER;
pub const COMP_PAWN: ComponentMask = 1 << COMP_BIT_PAWN;

/// Local-space TRS transform relative to the entity's parent (or world/cell origin for roots).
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
    #[inline]
    pub fn from_position(position: Vec3) -> Self {
        Self {
            position,
            ..Self::default()
        }
    }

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
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Debug, Pod, Zeroable, Serialize, Deserialize)]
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

/// Previous-tick world-space 4x4 transform matrix for butter-smooth `120–240 Hz` `alpha()` render interpolation.
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Debug, Pod, Zeroable, Serialize, Deserialize)]
pub struct PrevGlobalTransform {
    pub matrix: Mat4,
}

impl Default for PrevGlobalTransform {
    #[inline]
    fn default() -> Self {
        Self {
            matrix: Mat4::IDENTITY,
        }
    }
}

/// Linear and angular velocity in world space (m/s and rad/s).
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Debug, Default, Pod, Zeroable, Serialize, Deserialize)]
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
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Debug, Pod, Zeroable, Serialize, Deserialize)]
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
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Debug, Default, Pod, Zeroable, Serialize, Deserialize)]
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

/// Links an instantiated entity back to its authored `objects/<slug>/archetype.ron` bundle (`XDRIFT-10`).
#[repr(C)]
#[derive(Copy, Clone, Eq, PartialEq, Debug, Default, Pod, Zeroable, Serialize, Deserialize)]
pub struct ArchetypeInstance {
    pub archetype_id: ObjectArchetypeId,
    /// Per-component override bitmask protecting explicitly customized instance fields during `propagate`.
    pub override_mask: u64,
}

/// Named socket transform on an [`ObjectArchetypeManifest`] (`"muzzle"`, `"head"`, `"seat_driver"`, `OQ-004-11`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SocketDef {
    pub name: String,
    pub name_hash: SocketHash,
    pub local_transform: LocalTransform,
}

impl SocketDef {
    pub fn new(name: impl Into<String>, local_transform: LocalTransform) -> Self {
        let name = name.into();
        let name_hash = SocketHash::from_name(&name);
        Self {
            name,
            name_hash,
            local_transform,
        }
    }
}

/// Authored Object Archetype manifest (`objects/<slug>/archetype.ron`, `XDRIFT-10`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ObjectArchetypeManifest {
    pub slug: String,
    pub id: ObjectArchetypeId,
    pub net_index: ArchetypeNetIndex,
    pub sockets: Vec<SocketDef>,
    pub default_collider: Option<PhysicsBody>,
    pub default_health: Option<Health>,
    pub config_refs: Vec<String>,
}

impl ObjectArchetypeManifest {
    pub fn new(slug: impl Into<String>, net_index: u32) -> Self {
        let slug = slug.into();
        let id = ObjectArchetypeId::from_slug(&slug);
        Self {
            slug,
            id,
            net_index: ArchetypeNetIndex(net_index),
            sockets: Vec::new(),
            default_collider: None,
            default_health: None,
            config_refs: Vec::new(),
        }
    }

    pub fn socket_matrix(&self, hash: SocketHash) -> Option<Mat4> {
        self.sockets
            .iter()
            .find(|s| s.name_hash == hash)
            .map(|s| s.local_transform.to_matrix())
    }
}

/// Registry mapping `ObjectArchetypeId(u64) <-> ArchetypeNetIndex(u32)` and resolving sockets in headless & client builds.
#[derive(Clone, Debug, Default)]
pub struct ArchetypeRegistry {
    by_id: BTreeMap<ObjectArchetypeId, ObjectArchetypeManifest>,
    by_slug: BTreeMap<String, ObjectArchetypeId>,
}

impl ArchetypeRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, mut manifest: ObjectArchetypeManifest) -> ObjectArchetypeId {
        if manifest.id == ObjectArchetypeId::NONE {
            manifest.id = ObjectArchetypeId::from_slug(&manifest.slug);
        }
        if manifest.net_index.0 == 0 && !self.by_id.contains_key(&manifest.id) {
            manifest.net_index = ArchetypeNetIndex((self.by_id.len() + 1) as u32);
        }
        let id = manifest.id;
        self.by_slug.insert(manifest.slug.clone(), id);
        self.by_id.insert(id, manifest);
        id
    }

    #[inline]
    pub fn get(&self, id: ObjectArchetypeId) -> Option<&ObjectArchetypeManifest> {
        self.by_id.get(&id)
    }

    #[inline]
    pub fn get_by_slug(&self, slug: &str) -> Option<&ObjectArchetypeManifest> {
        let &id = self.by_slug.get(slug)?;
        self.by_id.get(&id)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&ObjectArchetypeId, &ObjectArchetypeManifest)> {
        self.by_id.iter()
    }

    pub fn remove(&mut self, id: ObjectArchetypeId) -> Option<ObjectArchetypeManifest> {
        let removed = self.by_id.remove(&id)?;
        self.by_slug.remove(&removed.slug);
        Some(removed)
    }

    /// Propagates updated defaults from `manifest` across all matching `EditorAuthored` instances
    /// (`TDD-004` §6 & `OQ-004-04`):
    /// - **`FLAG16_TRANSFORM_LOCKED`:** Protects entity transforms (`LocalTransform` / `WorldPos`)
    ///   while **permitting** `default_collider`, `default_health`, and `config_refs` propagation!
    /// - **`FLAG16_INSTANCE_LOCKED` / `override_mask`:** Skips explicitly overridden fields/instances!
    pub fn propagate(&self, world: &mut crate::world::World, id: ObjectArchetypeId) -> usize {
        let Some(manifest) = self.by_id.get(&id).cloned() else {
            return 0;
        };
        let matching = world.entities_of_object_archetype(id);
        let mut updated_count = 0usize;
        for eid in matching {
            let flags = world.flags_u16(eid);
            if (flags & FLAG16_INSTANCE_LOCKED) != 0 {
                continue;
            }
            let override_mask = world
                .get_archetype_instance(eid)
                .map(|ai| ai.override_mask)
                .unwrap_or(0);

            if let Some(pb) = manifest.default_collider {
                if (override_mask & COMP_PHYSICS_BODY) == 0 {
                    let _ = world.set_physics_body(eid, pb);
                }
            }
            if let Some(hp) = manifest.default_health {
                if (override_mask & COMP_HEALTH) == 0 {
                    let _ = world.set_health(eid, hp);
                }
            }
            if !manifest.config_refs.is_empty() && (override_mask & COMP_SEMANTIC_META) == 0 {
                if let Some(sem) = world.get_semantic_meta_mut(eid) {
                    sem.config_refs = manifest.config_refs.clone();
                }
            }
            updated_count += 1;
        }
        updated_count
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

// =============================================================================
// Dynamic `65,535`-Component Runtime Descriptor Registry (`TDD-004` §3.1)
// =============================================================================

/// Function pointer that hashes one initialized element at `row_ptr` into `blake3::Hasher`
/// (canonicalizing `-0.0` / NaN and skipping any struct padding bytes!).
pub type RowHashFn = unsafe fn(*const u8, usize, &mut blake3::Hasher);

/// Function pointer that writes the component's `Default` value into `dst_ptr`.
pub type RowInitFn = unsafe fn(*mut u8, usize);

/// Runtime layout, initialization, and canonical hashing metadata for any `ComponentId(0..=65,534)`.
#[derive(Clone)]
pub struct ComponentTypeInfo {
    pub id: ComponentId,
    pub name: String,
    pub name_hash_u32: u32,
    pub type_id: Option<TypeId>,
    pub elem_size: usize,
    pub elem_align: usize,
    pub is_pod: bool,
    pub default_bytes: SmallVec<[u8; 64]>,
    /// Sorted byte offsets of `f32` scalar/vector/matrix words inside dynamic `Pod` structs
    /// so `hash_row` canonicalizes `-0.0 -> +0.0` and `NaN -> 0x7FC0_0000` without touching integer fields!
    pub f32_byte_offsets: SmallVec<[u16; 8]>,
    pub init_fn: Option<RowInitFn>,
    pub hash_fn: RowHashFn,
}

impl ComponentTypeInfo {
    /// Hashes one component value at `ptr` (`elem_size` bytes), canonicalizing IEEE-754 `-0.0` and
    /// `NaN` bit patterns on any declared `f32` field offsets.
    ///
    /// # Safety
    /// Caller guarantees `ptr` points to at least `elem_size` initialized bytes.
    #[inline]
    pub unsafe fn hash_row(&self, ptr: *const u8, elem_size: usize, hasher: &mut blake3::Hasher) {
        if self.f32_byte_offsets.is_empty() {
            unsafe {
                (self.hash_fn)(ptr, elem_size, hasher);
            }
            return;
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr, elem_size) };
        let mut cursor = 0usize;
        for &off_u16 in &self.f32_byte_offsets {
            let off = off_u16 as usize;
            if off < cursor || off.saturating_add(4) > elem_size {
                continue;
            }
            if off > cursor {
                hasher.update(&slice[cursor..off]);
            }
            let f = f32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]]);
            hash_f32(hasher, f);
            cursor = off + 4;
        }
        if cursor < elem_size {
            hasher.update(&slice[cursor..elem_size]);
        }
    }
}

/// Extracts sorted 4-byte `f32` word offsets from `(field_ty, byte_offset, byte_size)` schema triples.
pub fn extract_f32_byte_offsets<'a>(
    fields: impl IntoIterator<Item = (&'a str, u16, u16)>,
) -> SmallVec<[u16; 8]> {
    let mut offsets = SmallVec::<[u16; 8]>::new();
    for (raw_ty, byte_offset, byte_size) in fields {
        let ty = raw_ty.trim();
        let is_f32_composite = ty == "f32"
            || ty.starts_with("[f32;")
            || ty == "Vec2"
            || ty.ends_with("::Vec2")
            || ty == "Vec3"
            || ty.ends_with("::Vec3")
            || ty == "Vec3A"
            || ty.ends_with("::Vec3A")
            || ty == "Vec4"
            || ty.ends_with("::Vec4")
            || ty == "Quat"
            || ty.ends_with("::Quat")
            || ty == "Mat2"
            || ty.ends_with("::Mat2")
            || ty == "Mat3"
            || ty.ends_with("::Mat3")
            || ty == "Mat4"
            || ty.ends_with("::Mat4");
        if is_f32_composite && byte_size >= 4 {
            let words = (byte_size / 4) as usize;
            for w in 0..words {
                offsets.push(byte_offset.saturating_add((w * 4) as u16));
            }
        }
    }
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

impl std::fmt::Debug for ComponentTypeInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComponentTypeInfo")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("elem_size", &self.elem_size)
            .field("elem_align", &self.elem_align)
            .field("is_pod", &self.is_pod)
            .finish()
    }
}

unsafe fn hash_pod_f32_canonical(ptr: *const u8, elem_size: usize, hasher: &mut blake3::Hasher) {
    let slice = unsafe { std::slice::from_raw_parts(ptr, elem_size) };
    // Hash exact bytes (Pod types have zero uninitialized padding bytes!)
    hasher.update(slice);
}

unsafe fn init_typed<T: Default>(ptr: *mut u8, _elem_size: usize) {
    unsafe {
        (ptr as *mut T).write(T::default());
    }
}

unsafe fn hash_local_transform(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const LocalTransform) };
    v.hash_into(h);
}
unsafe fn hash_global_transform(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const GlobalTransform) };
    v.hash_into(h);
}
unsafe fn hash_prev_global_transform(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const PrevGlobalTransform) };
    for f in v.matrix.to_cols_array() {
        hash_f32(h, f);
    }
}
unsafe fn hash_velocity(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const Velocity) };
    v.hash_into(h);
}
unsafe fn hash_health(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const Health) };
    v.hash_into(h);
}
unsafe fn hash_dash_state(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const DashState) };
    v.hash_into(h);
}
unsafe fn hash_player_controlled(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const PlayerControlled) };
    v.hash_into(h);
}
unsafe fn hash_physics_body(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const PhysicsBody) };
    v.hash_into(h);
}
unsafe fn hash_world_pos(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const WorldPos) };
    for c in v.cell {
        h.update(&c.to_le_bytes());
    }
    for l in v.local {
        hash_f32(h, l);
    }
}
unsafe fn hash_pawn_input(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const PawnInputState) };
    for a in v.move_axis {
        hash_f32(h, a);
    }
    h.update(&v.action_bits.to_le_bytes());
    h.update(&v.prev_action_bits.to_le_bytes());
    hash_f32(h, v.aim_yaw_rad);
    hash_f32(h, v.aim_pitch_rad);
    h.update(&v.possession_seq.to_le_bytes());
}
unsafe fn hash_arch_instance(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const ArchetypeInstance) };
    h.update(&v.archetype_id.0.to_le_bytes());
    h.update(&v.override_mask.to_le_bytes());
}
unsafe fn hash_player_start(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const PlayerStart) };
    v.hash_into(h);
}
unsafe fn hash_player_controller(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const PlayerController) };
    v.hash_into(h);
}
unsafe fn hash_pawn(ptr: *const u8, _sz: usize, h: &mut blake3::Hasher) {
    let v = unsafe { &*(ptr as *const Pawn) };
    v.hash_into(h);
}

/// Deterministic registry of all built-in and dynamically registered `ComponentId(u16)` columns.
#[derive(Clone, Debug)]
pub struct ComponentRegistry {
    infos: Vec<ComponentTypeInfo>,
    by_name: BTreeMap<String, ComponentId>,
    by_type: BTreeMap<TypeId, ComponentId>,
}

impl Default for ComponentRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl ComponentRegistry {
    pub fn with_builtins() -> Self {
        let mut reg = Self {
            infos: Vec::with_capacity(16),
            by_name: BTreeMap::new(),
            by_type: BTreeMap::new(),
        };

        reg.push_builtin::<LocalTransform>("LocalTransform", false, hash_local_transform); // 0
        reg.push_builtin::<GlobalTransform>("GlobalTransform", true, hash_global_transform); // 1
        reg.push_builtin::<Velocity>("Velocity", true, hash_velocity); // 2
        reg.push_builtin::<Health>("Health", true, hash_health); // 3
        reg.push_builtin::<DashState>("DashState", true, hash_dash_state); // 4
        reg.push_builtin::<PlayerControlled>("PlayerControlled", false, hash_player_controlled); // 5
        reg.push_builtin::<PhysicsBody>("PhysicsBody", false, hash_physics_body); // 6
        // Slot 7 = SemanticMeta (stored in CoW Vec<SemanticMeta> side column on chunk, elem_size = 0 in Pod page)
        let sem_id = ComponentId(7);
        reg.by_name.insert("SemanticMeta".to_string(), sem_id);
        reg.by_type.insert(TypeId::of::<SemanticMeta>(), sem_id);
        reg.infos.push(ComponentTypeInfo {
            id: sem_id,
            name: "SemanticMeta".to_string(),
            name_hash_u32: sag_sdk::fnv1a_u32("SemanticMeta"),
            type_id: Some(TypeId::of::<SemanticMeta>()),
            elem_size: 0,
            elem_align: 1,
            is_pod: false,
            default_bytes: SmallVec::new(),
            f32_byte_offsets: SmallVec::new(),
            init_fn: None,
            hash_fn: hash_pod_f32_canonical,
        });

        reg.push_builtin::<WorldPos>("WorldPos", true, hash_world_pos); // 8
        reg.push_builtin::<PrevGlobalTransform>(
            "PrevGlobalTransform",
            true,
            hash_prev_global_transform,
        ); // 9
        reg.push_builtin::<PawnInputState>("PawnInputState", true, hash_pawn_input); // 10
        reg.push_builtin::<ArchetypeInstance>("ArchetypeInstance", true, hash_arch_instance); // 11
        reg.push_builtin::<PlayerStart>("PlayerStart", true, hash_player_start); // 12
        reg.push_builtin::<PlayerController>("PlayerController", true, hash_player_controller); // 13
        reg.push_builtin::<Pawn>("Pawn", true, hash_pawn); // 14

        debug_assert_eq!(reg.infos.len(), FIRST_DYNAMIC_COMPONENT_ID as usize);
        reg
    }

    fn push_builtin<T: Default + 'static>(
        &mut self,
        name: &str,
        is_pod: bool,
        hash_fn: RowHashFn,
    ) {
        let id = ComponentId(self.infos.len() as u16);
        let tid = TypeId::of::<T>();
        self.by_name.insert(name.to_string(), id);
        self.by_type.insert(tid, id);
        self.infos.push(ComponentTypeInfo {
            id,
            name: name.to_string(),
            name_hash_u32: sag_sdk::fnv1a_u32(name),
            type_id: Some(tid),
            elem_size: size_of::<T>(),
            elem_align: align_of::<T>(),
            is_pod,
            default_bytes: SmallVec::new(),
            f32_byte_offsets: SmallVec::new(),
            init_fn: Some(init_typed::<T>),
            hash_fn,
        });
    }

    /// Registers a static Rust `#[repr(C)] Pod` component type (idempotent if already registered!).
    pub fn register_pod<T: Pod + Default + Send + Sync + 'static>(&mut self, name: &str) -> ComponentId {
        if let Some(&existing) = self.by_type.get(&TypeId::of::<T>()) {
            return existing;
        }
        if let Some(&existing_by_name) = self.by_name.get(name) {
            self.by_type.insert(TypeId::of::<T>(), existing_by_name);
            return existing_by_name;
        }
        assert!(
            self.infos.len() < (u16::MAX as usize),
            "exceeded 65,535 dynamic ECS ComponentIds"
        );
        let id = ComponentId(self.infos.len() as u16);
        let def_val = T::default();
        let def_bytes = SmallVec::from_slice(bytemuck::bytes_of(&def_val));
        let tid = TypeId::of::<T>();

        self.by_name.insert(name.to_string(), id);
        self.by_type.insert(tid, id);
        self.infos.push(ComponentTypeInfo {
            id,
            name: name.to_string(),
            name_hash_u32: sag_sdk::fnv1a_u32(name),
            type_id: Some(tid),
            elem_size: size_of::<T>(),
            elem_align: align_of::<T>(),
            is_pod: true,
            default_bytes: def_bytes,
            f32_byte_offsets: SmallVec::new(),
            init_fn: Some(init_typed::<T>),
            hash_fn: hash_pod_f32_canonical,
        });
        id
    }

    /// Registers a `#[sag_component]` `Pod` type, automatically extracting `f32` field byte offsets
    /// for IEEE-754 `-0.0` / `NaN` canonical `state_hash()` digests!
    pub fn register_sag_component<
        T: Pod + Default + sag_sdk::SagComponentMeta + Send + Sync + 'static,
    >(
        &mut self,
    ) -> ComponentId {
        let id = self.register_pod::<T>(T::COMPONENT_NAME);
        let schemas = T::field_schemas();
        let f32_offs = extract_f32_byte_offsets(
            schemas
                .iter()
                .map(|s| (s.ty, s.byte_offset, s.byte_size)),
        );
        self.set_f32_byte_offsets(id, &f32_offs);
        id
    }

    /// Updates the canonical `f32` word byte offsets for a dynamic `Pod` component (`id >= 12`).
    pub fn set_f32_byte_offsets(&mut self, id: ComponentId, offsets: &[u16]) {
        if let Some(info) = self.infos.get_mut(id.index()) {
            if info.id.0 >= FIRST_DYNAMIC_COMPONENT_ID {
                info.f32_byte_offsets = SmallVec::from_slice(offsets);
                info.f32_byte_offsets.sort_unstable();
                info.f32_byte_offsets.dedup();
            }
        }
    }

    /// Registers a dynamic `Pod` component declared by a WASM plugin's `PluginManifestDto`!
    pub fn register_raw_pod(
        &mut self,
        name: &str,
        elem_size: usize,
        elem_align: usize,
        default_bytes: Option<&[u8]>,
    ) -> ComponentId {
        if let Some(&existing) = self.by_name.get(name) {
            let info = &mut self.infos[existing.index()];
            // Allow live binary migration to update size/align when hot-swapping!
            if info.id.0 >= FIRST_DYNAMIC_COMPONENT_ID {
                info.elem_size = elem_size;
                info.elem_align = elem_align.max(1);
                if let Some(db) = default_bytes {
                    info.default_bytes = SmallVec::from_slice(db);
                } else {
                    info.default_bytes.resize(elem_size, 0);
                }
            }
            return existing;
        }
        assert!(
            self.infos.len() < (u16::MAX as usize),
            "exceeded 65,535 dynamic ECS ComponentIds"
        );
        let id = ComponentId(self.infos.len() as u16);
        let mut def = SmallVec::new();
        if let Some(db) = default_bytes {
            def.extend_from_slice(db);
        } else {
            def.resize(elem_size, 0);
        }
        self.by_name.insert(name.to_string(), id);
        self.infos.push(ComponentTypeInfo {
            id,
            name: name.to_string(),
            name_hash_u32: sag_sdk::fnv1a_u32(name),
            type_id: None,
            elem_size,
            elem_align: elem_align.max(1),
            is_pod: true,
            default_bytes: def,
            f32_byte_offsets: SmallVec::new(),
            init_fn: None,
            hash_fn: hash_pod_f32_canonical,
        });
        id
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.infos.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.infos.is_empty()
    }

    #[inline]
    pub fn get(&self, id: ComponentId) -> Option<&ComponentTypeInfo> {
        self.infos.get(id.index())
    }

    #[inline]
    pub fn id_by_name(&self, name: &str) -> Option<ComponentId> {
        self.by_name.get(name).copied()
    }

    #[inline]
    pub fn id_by_type<T: 'static>(&self) -> Option<ComponentId> {
        self.by_type.get(&TypeId::of::<T>()).copied()
    }
}

/// Canonicalize `f32` before hashing (`-0.0 -> +0.0`, canonical NaN bit pattern).
#[inline]
pub(crate) fn hash_f32(hasher: &mut blake3::Hasher, value: f32) {
    let bits = sag_kernel::math::canonicalize_f32_bits(value);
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
