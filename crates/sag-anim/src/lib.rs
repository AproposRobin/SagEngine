//! `sag-anim` — Bobby Anguelov Esoterica-Inspired Data-Oriented Skeletal Animation &
//! Procedural Creature Locomotion (`TDD-007` v2.1).
//!
//! Architectural pillars:
//! 1. **Strict Separation of Runtime Pod/SoA Data vs. Authoring Tools:**
//!    - Runtime memory holds only flat topological [`SkeletonAsset`]s, quantized SoA [`AnimClip`]s
//!      with normalized [`SyncTrack`] phase markers, and compiled flat bytecode [`AnimGraphDef`]s.
//!    - Authoring schemas ([`AuthoringGraphDefinition`]) compile into [`AnimGraphDef`] offline or
//!      on hot-reload with zero virtual OOP node pointers or runtime AST allocations.
//! 2. **Deferred `PoseTaskQueue` & Recycled `PoseBufferPool` Scratchpads:**
//!    - Evaluating an [`AnimGraphInstance`] emits lightweight [`PoseTask`] commands executed in
//!      cache-linear SoA passes over pre-allocated [`PoseBuffer`] slots (`0` heap allocs/frame).
//! 3. **Analytical 2-Bone Foot/Limb IK, Damped Look-At IK, Root Motion & Dual Skinning:**
//!    - Outputs both `48 B/bone` [`GpuBoneMat3x4`] transpose affine palettes and `32 B/bone`
//!      volume-preserving antipodal-safe [`GpuDualQuat`] skinning palettes + animated bone sockets.
//! 4. **Procedural Wildlife & FPS Pawn Gait / Idle-Breathing Synthesizers:**
//!    - Deterministic `libm`-backed quadruped (walk/trot/gallop), avian (wing-beat/glide/bank),
//!      and biped (stride + FPS breathing/weapon sway) synthesizers.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec2, Vec3};
use half::f16;
use sag_assets::SocketTransform;
use sag_kernel::math;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use thiserror::Error;

/// Maximum bones per skeleton supported by a single `u16` joint index (`<= 256` nominal).
pub const MAX_SKELETON_BONES: usize = 256;

#[derive(Debug, Error)]
pub enum AnimError {
    #[error("invalid skeleton topology: {0}")]
    InvalidSkeleton(String),
    #[error("animation graph compilation failed: {0}")]
    GraphCompile(String),
    #[error("pose buffer pool exhausted (capacity {0})")]
    PosePoolExhausted(usize),
}

/// 48-byte transpose affine GPU skinning matrix (`3x4` floats, saves 25% bandwidth vs `Mat4`, `TDD-007` §3).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct GpuBoneMat3x4(pub [[f32; 4]; 3]);

const _: () = assert!(std::mem::size_of::<GpuBoneMat3x4>() == 48);

impl Default for GpuBoneMat3x4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl GpuBoneMat3x4 {
    pub const IDENTITY: Self = Self([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);

    /// Packs a column-major `glam::Mat4` affine transform into row-major `3x4` (`[row0, row1, row2]`).
    #[inline]
    pub fn from_mat4(m: Mat4) -> Self {
        let cols = m.to_cols_array_2d();
        Self([
            [cols[0][0], cols[1][0], cols[2][0], cols[3][0]],
            [cols[0][1], cols[1][1], cols[2][1], cols[3][1]],
            [cols[0][2], cols[1][2], cols[2][2], cols[3][2]],
        ])
    }

    #[inline]
    pub fn transform_point3(&self, p: Vec3) -> Vec3 {
        let r0 = self.0[0];
        let r1 = self.0[1];
        let r2 = self.0[2];
        Vec3::new(
            r0[0] * p.x + r0[1] * p.y + r0[2] * p.z + r0[3],
            r1[0] * p.x + r1[1] * p.y + r1[2] * p.z + r1[3],
            r2[0] * p.x + r2[1] * p.y + r2[2] * p.z + r2[3],
        )
    }
}

/// 32-byte volume-preserving Dual Quaternion (`real` unit rotation + `dual` translation encoding)
/// eliminating candy-wrapper collapse on twisted shoulders, wrists, and quadruped haunches!
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct GpuDualQuat {
    pub real_xyzw: [f32; 4],
    pub dual_xyzw: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuDualQuat>() == 32);

impl Default for GpuDualQuat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl GpuDualQuat {
    pub const IDENTITY: Self = Self {
        real_xyzw: [0.0, 0.0, 0.0, 1.0],
        dual_xyzw: [0.0, 0.0, 0.0, 0.0],
    };

    /// Encodes rigid `(rotation, translation)` as a unit Dual Quaternion (`q_dual = 0.5 * t_quat * q_real`).
    #[inline]
    pub fn from_rotation_translation(rot: Quat, trans: Vec3) -> Self {
        let q = Quat::from_array(math::quat_normalize_det(rot.to_array()));
        // Pure quaternion (tx, ty, tz, 0) * (qx, qy, qz, qw) * 0.5:
        let dx = 0.5 * (trans.x * q.w + trans.y * q.z - trans.z * q.y);
        let dy = 0.5 * (-trans.x * q.z + trans.y * q.w + trans.z * q.x);
        let dz = 0.5 * (trans.x * q.y - trans.y * q.x + trans.z * q.w);
        let dw = 0.5 * (-trans.x * q.x - trans.y * q.y - trans.z * q.z);
        Self {
            real_xyzw: q.to_array(),
            dual_xyzw: [dx, dy, dz, dw],
        }
    }

    /// Transforms a 3D point using unit Dual Quaternion skinning math (matches WGSL skinning).
    #[inline]
    pub fn transform_point3(self, p: Vec3) -> Vec3 {
        let qr = Quat::from_array(self.real_xyzw).normalize();
        let qd = self.dual_xyzw;
        // Reconstruct translation t = 2 * q_dual * conj(q_real)
        let tx = 2.0 * (-qd[3] * qr.x + qd[0] * qr.w - qd[1] * qr.z + qd[2] * qr.y);
        let ty = 2.0 * (-qd[3] * qr.y + qd[0] * qr.z + qd[1] * qr.w - qd[2] * qr.x);
        let tz = 2.0 * (-qd[3] * qr.z - qd[0] * qr.y + qd[1] * qr.x + qd[2] * qr.w);
        qr * p + Vec3::new(tx, ty, tz)
    }

    /// Blends multiple weighted dual quaternions with antipodality sign alignment (`dot(q0, qi) < 0`).
    pub fn blend_weighted(joints: &[(GpuDualQuat, f32)]) -> Self {
        if joints.is_empty() {
            return Self::IDENTITY;
        }
        let ref_r = Quat::from_array(joints[0].0.real_xyzw);
        let mut sum_r = [0.0f32; 4];
        let mut sum_d = [0.0f32; 4];
        for &(dq, w) in joints {
            if w <= 0.0 {
                continue;
            }
            let r = Quat::from_array(dq.real_xyzw);
            let sign = if ref_r.dot(r) < 0.0 { -w } else { w };
            for k in 0..4 {
                sum_r[k] += dq.real_xyzw[k] * sign;
                sum_d[k] += dq.dual_xyzw[k] * sign;
            }
        }
        let norm_sq =
            sum_r[0] * sum_r[0] + sum_r[1] * sum_r[1] + sum_r[2] * sum_r[2] + sum_r[3] * sum_r[3];
        if norm_sq <= 1e-10 {
            return Self::IDENTITY;
        }
        let inv = 1.0 / math::sqrt_f32(norm_sq);
        Self {
            real_xyzw: [
                sum_r[0] * inv,
                sum_r[1] * inv,
                sum_r[2] * inv,
                sum_r[3] * inv,
            ],
            dual_xyzw: [
                sum_d[0] * inv,
                sum_d[1] * inv,
                sum_d[2] * inv,
                sum_d[3] * inv,
            ],
        }
    }
}

/// Compact 8-Byte replicated animation state (`TDD-007` §3, `ServerAuthoritative`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct AnimSyncState {
    pub state_id: u16,
    pub normalized_time_unorm16: u16,
    pub move_blend_x_i8: i8,
    pub move_blend_y_i8: i8,
    pub aim_pitch_i8: i8,
    pub montage_trigger_seq: u8,
}

const _: () = assert!(std::mem::size_of::<AnimSyncState>() == 8);

/// Local-space joint TRS transform.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointTrs {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for JointTrs {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl JointTrs {
    #[inline]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    #[inline]
    pub fn lerp_slerp(self, other: Self, t: f32) -> Self {
        let a = t.clamp(0.0, 1.0);
        let q0 = self.rotation.normalize();
        let mut q1 = other.rotation.normalize();
        if q0.dot(q1) < 0.0 {
            q1 = -q1;
        }
        Self {
            translation: self.translation.lerp(other.translation, a),
            rotation: q0.slerp(q1, a).normalize(),
            scale: self.scale.lerp(other.scale, a),
        }
    }
}

/// Immutable runtime skeleton asset (`parent_indices[i] < i` topological ordering guaranteed!).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkeletonAsset {
    pub name: String,
    pub bone_names: Vec<String>,
    /// `-1` for root joints, otherwise strictly `< bone_index` so FK resolves in 1 linear sweep.
    pub parent_indices: Vec<i16>,
    pub bind_local_poses: Vec<JointTrs>,
    pub inverse_bind_matrices: Vec<Mat4>,
    pub sockets: BTreeMap<String, (u16, SocketTransform)>,
}

impl SkeletonAsset {
    pub fn new(
        name: impl Into<String>,
        bone_names: Vec<String>,
        parent_indices: Vec<i16>,
        bind_local_poses: Vec<JointTrs>,
        sockets: BTreeMap<String, (u16, SocketTransform)>,
    ) -> Result<Self, AnimError> {
        let n = bone_names.len();
        if n == 0 || n > MAX_SKELETON_BONES {
            return Err(AnimError::InvalidSkeleton(format!(
                "bone count {n} outside 1..={MAX_SKELETON_BONES}"
            )));
        }
        if parent_indices.len() != n || bind_local_poses.len() != n {
            return Err(AnimError::InvalidSkeleton(
                "mismatched bone_names / parent_indices / bind_local_poses lengths".into(),
            ));
        }
        for (i, &p) in parent_indices.iter().enumerate() {
            if p >= i as i16 || p < -1 {
                return Err(AnimError::InvalidSkeleton(format!(
                    "bone {i} has non-topological parent index {p} (must be -1 or < {i})"
                )));
            }
        }

        let mut model_mats = vec![Mat4::IDENTITY; n];
        let mut inv_bind = vec![Mat4::IDENTITY; n];
        for i in 0..n {
            let local = bind_local_poses[i].to_mat4();
            let p = parent_indices[i];
            model_mats[i] = if p >= 0 {
                model_mats[p as usize] * local
            } else {
                local
            };
            inv_bind[i] = model_mats[i].inverse();
        }

        Ok(Self {
            name: name.into(),
            bone_names,
            parent_indices,
            bind_local_poses,
            inverse_bind_matrices: inv_bind,
            sockets,
        })
    }

    #[inline]
    pub fn bone_count(&self) -> usize {
        self.bone_names.len()
    }

    pub fn find_bone(&self, name: &str) -> Option<u16> {
        self.bone_names
            .iter()
            .position(|b| b == name)
            .map(|i| i as u16)
    }

    /// Canonical procedural Biped / Humanoid FPS Pawn skeleton (`18` topological joints with full
    /// 3-joint `upper -> mid -> end` arms & legs for analytical 2-Bone IK + `"hand_r"`, `"muzzle"`, `"head"` sockets).
    pub fn preset_biped_humanoid() -> Self {
        let names: Vec<String> = [
            "root",        // 0
            "pelvis",      // 1
            "spine",       // 2
            "chest",       // 3
            "neck",        // 4
            "head",        // 5
            "upper_arm_l", // 6
            "forearm_l",   // 7
            "hand_l",      // 8
            "upper_arm_r", // 9
            "forearm_r",   // 10
            "hand_r",      // 11
            "thigh_l",     // 12
            "shin_l",      // 13
            "foot_l",      // 14
            "thigh_r",     // 15
            "shin_r",      // 16
            "foot_r",      // 17
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parents = vec![
            -1, 0, 1, 2, 3, 4, 3, 6, 7, 3, 9, 10, 1, 12, 13, 1, 15, 16,
        ];
        let positions = [
            Vec3::ZERO,
            Vec3::new(0.0, 0.92, 0.0),
            Vec3::new(0.0, 0.18, 0.0),
            Vec3::new(0.0, 0.24, 0.0),
            Vec3::new(0.0, 0.20, 0.0),
            Vec3::new(0.0, 0.14, 0.0),
            Vec3::new(-0.20, 0.16, 0.0),
            Vec3::new(-0.22, -0.22, -0.02),
            Vec3::new(-0.16, -0.18, 0.18),
            Vec3::new(0.20, 0.16, 0.0),
            Vec3::new(0.22, -0.22, -0.02),
            Vec3::new(0.16, -0.18, 0.22),
            Vec3::new(-0.14, -0.06, 0.0),
            Vec3::new(0.0, -0.43, -0.03),
            Vec3::new(0.0, -0.43, 0.03),
            Vec3::new(0.14, -0.06, 0.0),
            Vec3::new(0.0, -0.43, -0.03),
            Vec3::new(0.0, -0.43, 0.03),
        ];
        let bind: Vec<JointTrs> = positions
            .into_iter()
            .map(|t| JointTrs {
                translation: t,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            })
            .collect();
        let mut sockets = BTreeMap::new();
        sockets.insert("hand_r".into(), (11, SocketTransform::default()));
        sockets.insert(
            "muzzle".into(),
            (
                11,
                SocketTransform::from_translation(Vec3::new(0.0, 0.06, -0.45)),
            ),
        );
        sockets.insert("head".into(), (5, SocketTransform::default()));
        Self::new("biped_humanoid", names, parents, bind, sockets).unwrap()
    }

    /// Canonical Quadruped Wildlife skeleton (deer / stag / wolf: `18` topological joints with full
    /// 3-joint `upper -> lower -> foot` chains on all 4 legs for sloped-terrain 2-Bone Foot IK!).
    pub fn preset_quadruped_wildlife() -> Self {
        let names: Vec<String> = [
            "root",          // 0
            "pelvis",        // 1
            "spine_mid",     // 2
            "chest",         // 3
            "neck",          // 4
            "head",          // 5
            "front_upper_l", // 6
            "front_lower_l", // 7
            "front_foot_l",  // 8
            "front_upper_r", // 9
            "front_lower_r", // 10
            "front_foot_r",  // 11
            "hind_upper_l",  // 12
            "hind_lower_l",  // 13
            "hind_foot_l",   // 14
            "hind_upper_r",  // 15
            "hind_lower_r",  // 16
            "hind_foot_r",   // 17
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parents = vec![
            -1, 0, 1, 2, 3, 4, 3, 6, 7, 3, 9, 10, 1, 12, 13, 1, 15, 16,
        ];
        let positions = [
            Vec3::ZERO,
            Vec3::new(0.0, 0.95, 0.45),
            Vec3::new(0.0, 0.02, -0.42),
            Vec3::new(0.0, 0.04, -0.44),
            Vec3::new(0.0, 0.28, -0.24),
            Vec3::new(0.0, 0.22, -0.20),
            Vec3::new(-0.16, -0.10, -0.05),
            Vec3::new(0.0, -0.42, 0.02),
            Vec3::new(0.0, -0.43, -0.02),
            Vec3::new(0.16, -0.10, -0.05),
            Vec3::new(0.0, -0.42, 0.02),
            Vec3::new(0.0, -0.43, -0.02),
            Vec3::new(-0.16, -0.08, 0.05),
            Vec3::new(0.0, -0.43, 0.04),
            Vec3::new(0.0, -0.44, -0.04),
            Vec3::new(0.16, -0.08, 0.05),
            Vec3::new(0.0, -0.43, 0.04),
            Vec3::new(0.0, -0.44, -0.04),
        ];
        let bind = positions
            .into_iter()
            .map(|t| JointTrs {
                translation: t,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            })
            .collect();
        let mut sockets = BTreeMap::new();
        sockets.insert("head".into(), (5, SocketTransform::default()));
        Self::new("quadruped_wildlife", names, parents, bind, sockets).unwrap()
    }

    /// Canonical Avian Wildlife skeleton (forest eagle / raven / owl: `9` joints).
    pub fn preset_avian_bird() -> Self {
        let names: Vec<String> = [
            "root",
            "body",
            "head",
            "tail",
            "wing_inner_l",
            "wing_tip_l",
            "wing_inner_r",
            "wing_tip_r",
            "talons",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parents = vec![-1, 0, 1, 1, 1, 4, 1, 6, 1];
        let positions = [
            Vec3::ZERO,
            Vec3::new(0.0, 0.15, 0.0),
            Vec3::new(0.0, 0.06, -0.22),
            Vec3::new(0.0, 0.0, 0.24),
            Vec3::new(-0.12, 0.04, -0.02),
            Vec3::new(-0.48, 0.0, 0.02),
            Vec3::new(0.12, 0.04, -0.02),
            Vec3::new(0.48, 0.0, 0.02),
            Vec3::new(0.0, -0.14, 0.02),
        ];
        let bind = positions
            .into_iter()
            .map(|t| JointTrs {
                translation: t,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            })
            .collect();
        Self::new("avian_bird", names, parents, bind, BTreeMap::new()).unwrap()
    }
}

/// Esoterica-style normalized `SyncTrack` stride phase event (`0.0..=1.0` normalized clip time).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SyncTrackMarker {
    pub event_id: u16,
    pub normalized_time: f32,
}

/// Compressed SoA `AnimClip`: stores `num_frames * num_bones` quantized `f16` translations/scales
/// and `snorm16x4` quaternions in cache-linear SoA arrays + `SyncTrack` markers + root motion!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimClip {
    pub name: String,
    pub duration_sec: f32,
    pub sample_rate_hz: f32,
    pub num_bones: u16,
    pub num_frames: u32,
    pub looping: bool,
    /// Quantized `f16` `[tx, ty, tz]` (`num_frames * num_bones * 3` `u16`s).
    pub translations_f16: Vec<[u16; 3]>,
    /// Quantized `snorm16` `[qx, qy, qz, qw]` (`num_frames * num_bones * 4` `i16`s).
    pub rotations_snorm16: Vec<[i16; 4]>,
    /// Quantized `f16` `[sx, sy, sz]`.
    pub scales_f16: Vec<[u16; 3]>,
    /// Deterministic constant or average local root-motion linear velocity (m/s) & yaw rate (rad/s).
    pub root_linear_vel_mps: [f32; 3],
    pub root_yaw_rate_rps: f32,
    /// Esoterica-inspired `SyncTrack` markers for phase-synchronized locomotion blending (`0` foot-sliding!).
    pub sync_track: SmallVec<[SyncTrackMarker; 8]>,
}

impl AnimClip {
    /// Compresses raw per-frame `JointTrs` poses (`frames[frame_idx][bone_idx]`) into SoA quantized storage.
    pub fn from_raw_frames(
        name: impl Into<String>,
        duration_sec: f32,
        looping: bool,
        frames: &[Vec<JointTrs>],
        root_linear_vel_mps: [f32; 3],
        sync_track: SmallVec<[SyncTrackMarker; 8]>,
    ) -> Result<Self, AnimError> {
        if frames.is_empty() || frames[0].is_empty() {
            return Err(AnimError::GraphCompile(
                "AnimClip requires at least 1 frame and 1 bone".into(),
            ));
        }
        let num_frames = frames.len() as u32;
        let num_bones = frames[0].len() as u16;
        let total = (num_frames as usize) * (num_bones as usize);
        let mut translations_f16 = Vec::with_capacity(total);
        let mut rotations_snorm16 = Vec::with_capacity(total);
        let mut scales_f16 = Vec::with_capacity(total);

        for frame in frames {
            if frame.len() != num_bones as usize {
                return Err(AnimError::GraphCompile("inconsistent frame bone count".into()));
            }
            for trs in frame {
                translations_f16.push([
                    f16::from_f32(trs.translation.x).to_bits(),
                    f16::from_f32(trs.translation.y).to_bits(),
                    f16::from_f32(trs.translation.z).to_bits(),
                ]);
                let q = Quat::from_array(math::quat_normalize_det(trs.rotation.to_array()));
                rotations_snorm16.push([
                    (q.x.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                    (q.y.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                    (q.z.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                    (q.w.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                ]);
                scales_f16.push([
                    f16::from_f32(trs.scale.x).to_bits(),
                    f16::from_f32(trs.scale.y).to_bits(),
                    f16::from_f32(trs.scale.z).to_bits(),
                ]);
            }
        }

        let dur = duration_sec.max(1e-3);
        let sample_rate_hz = if num_frames > 1 {
            (num_frames - 1) as f32 / dur
        } else {
            30.0
        };

        Ok(Self {
            name: name.into(),
            duration_sec: dur,
            sample_rate_hz,
            num_bones,
            num_frames,
            looping,
            translations_f16,
            rotations_snorm16,
            scales_f16,
            root_linear_vel_mps,
            root_yaw_rate_rps: 0.0,
            sync_track,
        })
    }

    #[inline]
    fn decode_joint(&self, frame_idx: u32, bone_idx: usize) -> JointTrs {
        let idx = (frame_idx as usize) * (self.num_bones as usize) + bone_idx;
        let t = self.translations_f16[idx];
        let r = self.rotations_snorm16[idx];
        let s = self.scales_f16[idx];
        let q = Quat::from_xyzw(
            r[0] as f32 / 32767.0,
            r[1] as f32 / 32767.0,
            r[2] as f32 / 32767.0,
            r[3] as f32 / 32767.0,
        )
        .normalize();
        JointTrs {
            translation: Vec3::new(
                f16::from_bits(t[0]).to_f32(),
                f16::from_bits(t[1]).to_f32(),
                f16::from_bits(t[2]).to_f32(),
            ),
            rotation: q,
            scale: Vec3::new(
                f16::from_bits(s[0]).to_f32(),
                f16::from_bits(s[1]).to_f32(),
                f16::from_bits(s[2]).to_f32(),
            ),
        }
    }

    /// Samples this compressed SoA clip at `normalized_time` (`0.0..=1.0`) directly into `dst`!
    pub fn sample_into(&self, normalized_time: f32, dst: &mut PoseBuffer) {
        let count = dst.locals.len().min(self.num_bones as usize);
        if self.num_frames == 0 || count == 0 {
            return;
        }
        if self.num_frames == 1 {
            for (b, slot) in dst.locals.iter_mut().enumerate().take(count) {
                *slot = self.decode_joint(0, b);
            }
            return;
        }
        let nt = if self.looping {
            normalized_time.rem_euclid(1.0)
        } else {
            normalized_time.clamp(0.0, 1.0)
        };
        let f_pos = nt * ((self.num_frames - 1) as f32);
        let f0 = (f_pos.floor() as u32).min(self.num_frames - 1);
        let f1 = if self.looping {
            (f0 + 1) % self.num_frames
        } else {
            (f0 + 1).min(self.num_frames - 1)
        };
        let alpha = (f_pos - f0 as f32).clamp(0.0, 1.0);
        for (b, slot) in dst.locals.iter_mut().enumerate().take(count) {
            let p0 = self.decode_joint(f0, b);
            let p1 = self.decode_joint(f1, b);
            *slot = p0.lerp_slerp(p1, alpha);
        }
    }
}

/// Procedural wildlife & FPS pawn locomotion synthesizer kind (`TDD-007` v2.1).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProceduralGaitKind {
    /// Biped walk/jog/sprint + chest idle breathing + subtle FPS weapon sway.
    BipedHumanoid,
    /// Quadruped deer/stag/wolf walk -> trot -> canter/gallop + spine flexion + ribcage breathing.
    QuadrupedWildlife,
    /// Avian eagle/raven wing-beat with primary/tip phase lag, banking roll & soaring glide tuck.
    AvianBird,
}

/// Pre-allocated SoA scratchpad slot holding local joint TRS transforms during graph evaluation.
#[derive(Clone, Debug)]
pub struct PoseBuffer {
    pub locals: Vec<JointTrs>,
    pub root_delta_local: Vec3,
}

impl PoseBuffer {
    pub fn from_skeleton(skel: &SkeletonAsset) -> Self {
        Self {
            locals: skel.bind_local_poses.clone(),
            root_delta_local: Vec3::ZERO,
        }
    }

    pub fn reset_to_bind(&mut self, skel: &SkeletonAsset) {
        self.locals.resize(skel.bone_count(), JointTrs::default());
        self.locals.copy_from_slice(&skel.bind_local_poses);
        self.root_delta_local = Vec3::ZERO;
    }
}

/// Reusable arena pool of [`PoseBuffer`]s (`0` scratchpad heap allocations during steady-state `PoseTaskQueue` execution!).
#[derive(Debug)]
pub struct PoseBufferPool {
    buffers: Vec<PoseBuffer>,
    ik_scratch_models: Vec<Mat4>,
}

impl PoseBufferPool {
    pub fn with_capacity(slot_count: usize, skel: &SkeletonAsset) -> Self {
        let n = slot_count.max(4);
        Self {
            buffers: (0..n).map(|_| PoseBuffer::from_skeleton(skel)).collect(),
            ik_scratch_models: vec![Mat4::IDENTITY; skel.bone_count()],
        }
    }

    pub fn reset_all(&mut self, skel: &SkeletonAsset) {
        for buf in &mut self.buffers {
            buf.reset_to_bind(skel);
        }
        self.ik_scratch_models.resize(skel.bone_count(), Mat4::IDENTITY);
    }
}

/// Per-bone blend weight mask (`0.0..=1.0`, e.g. upper-body aim/fire additive overlay).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoneMask {
    pub name: String,
    pub weights_unorm8: Vec<u8>,
}

impl BoneMask {
    pub fn full_body(num_bones: usize) -> Self {
        Self {
            name: "full_body".into(),
            weights_unorm8: vec![255u8; num_bones],
        }
    }

    #[inline]
    pub fn weight(&self, bone_idx: usize) -> f32 {
        self.weights_unorm8.get(bone_idx).copied().unwrap_or(255) as f32 / 255.0
    }
}

/// Deferred Esoterica-inspired [`PoseTask`] recorded by [`AnimGraphVm`] and batch-executed over [`PoseBufferPool`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PoseTask {
    ResetBind {
        dst_slot: u8,
    },
    SampleClip {
        dst_slot: u8,
        clip_idx: u16,
        normalized_time: f32,
        dt_sec: f32,
    },
    SynthesizeProceduralGait {
        dst_slot: u8,
        kind: ProceduralGaitKind,
        phase_01: f32,
        speed_norm: f32,
        strafe_bank: f32,
        breath_phase_rad: f32,
        dt_sec: f32,
    },
    BlendPoses {
        dst_slot: u8,
        src_a: u8,
        src_b: u8,
        weight: f32,
        mask_idx: Option<u8>,
    },
    SolveTwoBoneIk {
        slot: u8,
        root_bone: u16,
        mid_bone: u16,
        end_bone: u16,
        target_model_pos: Vec3,
        pole_model_dir: Vec3,
        weight: f32,
    },
    SolveLookAtIk {
        slot: u8,
        bone: u16,
        target_model_pos: Vec3,
        max_angle_rad: f32,
        weight: f32,
    },
}

/// Thread-local deferred command buffer of [`PoseTask`]s (`0` virtual calls).
#[derive(Clone, Debug, Default)]
pub struct PoseTaskQueue {
    pub tasks: SmallVec<[PoseTask; 16]>,
}

impl PoseTaskQueue {
    #[inline]
    pub fn clear(&mut self) {
        self.tasks.clear();
    }

    #[inline]
    pub fn push(&mut self, task: PoseTask) {
        self.tasks.push(task);
    }

    /// Executes all queued [`PoseTask`]s in order over `pool` and returns final `output_slot` pose.
    pub fn execute(
        &self,
        skel: &SkeletonAsset,
        clips: &[AnimClip],
        masks: &[BoneMask],
        pool: &mut PoseBufferPool,
        output_slot: u8,
    ) -> Result< EvaluatedSkeletonPose, AnimError> {
        let cap = pool.buffers.len();
        let check_slot = |s: u8| -> Result<usize, AnimError> {
            let idx = s as usize;
            if idx >= cap {
                Err(AnimError::PosePoolExhausted(cap))
            } else {
                Ok(idx)
            }
        };

        for &task in &self.tasks {
            match task {
                PoseTask::ResetBind { dst_slot } => {
                    let d = check_slot(dst_slot)?;
                    pool.buffers[d].reset_to_bind(skel);
                }
                PoseTask::SampleClip {
                    dst_slot,
                    clip_idx,
                    normalized_time,
                    dt_sec,
                } => {
                    let d = check_slot(dst_slot)?;
                    pool.buffers[d].reset_to_bind(skel);
                    if let Some(clip) = clips.get(clip_idx as usize) {
                        clip.sample_into(normalized_time, &mut pool.buffers[d]);
                        pool.buffers[d].root_delta_local =
                            Vec3::from(clip.root_linear_vel_mps) * dt_sec.max(0.0);
                    }
                }
                PoseTask::SynthesizeProceduralGait {
                    dst_slot,
                    kind,
                    phase_01,
                    speed_norm,
                    strafe_bank,
                    breath_phase_rad,
                    dt_sec,
                } => {
                    let d = check_slot(dst_slot)?;
                    synthesize_procedural_pose(
                        skel,
                        kind,
                        phase_01,
                        speed_norm,
                        strafe_bank,
                        breath_phase_rad,
                        dt_sec,
                        &mut pool.buffers[d],
                    );
                }
                PoseTask::BlendPoses {
                    dst_slot,
                    src_a,
                    src_b,
                    weight,
                    mask_idx,
                } => {
                    let d = check_slot(dst_slot)?;
                    let a = check_slot(src_a)?;
                    let b = check_slot(src_b)?;
                    let w = weight.clamp(0.0, 1.0);
                    let mask = mask_idx.and_then(|m| masks.get(m as usize));
                    let bone_n = skel.bone_count();
                    if pool.buffers[d].locals.len() < bone_n {
                        pool.buffers[d].locals.resize(bone_n, JointTrs::default());
                    }
                    // Zero-allocation in-place SoA joint blending!
                    for i in 0..bone_n {
                        let mw = mask.map(|m| m.weight(i) * w).unwrap_or(w);
                        let ja = pool.buffers[a].locals[i];
                        let jb = pool.buffers[b].locals[i];
                        pool.buffers[d].locals[i] = ja.lerp_slerp(jb, mw);
                    }
                    let rm_a = pool.buffers[a].root_delta_local;
                    let rm_b = pool.buffers[b].root_delta_local;
                    pool.buffers[d].root_delta_local = rm_a.lerp(rm_b, w);
                }
                PoseTask::SolveTwoBoneIk {
                    slot,
                    root_bone,
                    mid_bone,
                    end_bone,
                    target_model_pos,
                    pole_model_dir,
                    weight,
                } => {
                    let s = check_slot(slot)?;
                    solve_two_bone_ik_with_scratch(
                        skel,
                        &mut pool.buffers[s],
                        &mut pool.ik_scratch_models,
                        root_bone,
                        mid_bone,
                        end_bone,
                        target_model_pos,
                        pole_model_dir,
                        weight,
                    );
                }
                PoseTask::SolveLookAtIk {
                    slot,
                    bone,
                    target_model_pos,
                    max_angle_rad,
                    weight,
                } => {
                    let s = check_slot(slot)?;
                    solve_look_at_ik_with_scratch(
                        skel,
                        &mut pool.buffers[s],
                        &mut pool.ik_scratch_models,
                        bone,
                        target_model_pos,
                        max_angle_rad,
                        weight,
                    );
                }
            }
        }

        let out_idx = check_slot(output_slot)?;
        Ok(build_evaluated_pose(skel, &pool.buffers[out_idx]))
    }
}

/// Complete evaluated skeleton output: model matrices, `48B/bone` `3x4` GPU palette, `32B/bone`
/// Dual-Quaternion palette, resolved bone sockets, and deterministic local root-motion delta!
#[derive(Clone, Debug)]
pub struct EvaluatedSkeletonPose {
    pub model_matrices: Vec<Mat4>,
    pub skin_matrices_3x4: Vec<GpuBoneMat3x4>,
    pub skin_dual_quats: Vec<GpuDualQuat>,
    pub sockets_model: BTreeMap<String, SocketTransform>,
    pub root_delta_local: Vec3,
}

impl EvaluatedSkeletonPose {
    /// Resolves an animated bone socket (`"hand_r"`, `"muzzle"`, `"head"`) into world space for `entity` in `world`.
    pub fn world_socket_for_entity(
        &self,
        world: &sag_world::World,
        entity: sag_world::EntityId,
        socket_name: &str,
    ) -> Option<SocketTransform> {
        let model_sock = self.sockets_model.get(socket_name).copied()?;
        let world_mat = if let Some(gt) = world.get_global_transform(entity) {
            gt.matrix
        } else if let Some(lt) = world.get_local_transform(entity) {
            Mat4::from_scale_rotation_translation(lt.scale, lt.rotation, lt.position)
        } else {
            Mat4::IDENTITY
        };
        Some(SocketTransform::from_matrix(world_mat * model_sock.to_matrix()))
    }
}

fn compute_model_matrices_into(skel: &SkeletonAsset, locals: &[JointTrs], out: &mut Vec<Mat4>) {
    let n = skel.bone_count();
    out.resize(n, Mat4::IDENTITY);
    for i in 0..n {
        let lm = locals.get(i).copied().unwrap_or_default().to_mat4();
        let p = skel.parent_indices[i];
        out[i] = if p >= 0 { out[p as usize] * lm } else { lm };
    }
}

fn compute_model_matrices(skel: &SkeletonAsset, locals: &[JointTrs]) -> Vec<Mat4> {
    let mut model = Vec::with_capacity(skel.bone_count());
    compute_model_matrices_into(skel, locals, &mut model);
    model
}

fn build_evaluated_pose(skel: &SkeletonAsset, buf: &PoseBuffer) -> EvaluatedSkeletonPose {
    let n = skel.bone_count();
    let model_matrices = compute_model_matrices(skel, &buf.locals);
    let mut skin_matrices_3x4 = Vec::with_capacity(n);
    let mut skin_dual_quats = Vec::with_capacity(n);

    for i in 0..n {
        let skin_mat = model_matrices[i] * skel.inverse_bind_matrices[i];
        skin_matrices_3x4.push(GpuBoneMat3x4::from_mat4(skin_mat));
        let (_s, rot, trans) = skin_mat.to_scale_rotation_translation();
        skin_dual_quats.push(GpuDualQuat::from_rotation_translation(rot, trans));
    }

    let mut sockets_model = BTreeMap::new();
    for (sock_name, &(bone_idx, local_sock)) in &skel.sockets {
        if let Some(&bm) = model_matrices.get(bone_idx as usize) {
            let combined = bm * local_sock.to_matrix();
            sockets_model.insert(sock_name.clone(), SocketTransform::from_matrix(combined));
        }
    }

    EvaluatedSkeletonPose {
        model_matrices,
        skin_matrices_3x4,
        skin_dual_quats,
        sockets_model,
        root_delta_local: buf.root_delta_local,
    }
}

/// Deterministic `libm`-backed procedural Quadruped / Avian / Biped gait & idle-breathing synthesizer!
#[allow(clippy::too_many_arguments)]
pub fn synthesize_procedural_pose(
    skel: &SkeletonAsset,
    kind: ProceduralGaitKind,
    phase_01: f32,
    speed_norm: f32,
    strafe_bank: f32,
    breath_phase_rad: f32,
    dt_sec: f32,
    dst: &mut PoseBuffer,
) {
    dst.reset_to_bind(skel);
    let spd = speed_norm.clamp(0.0, 1.5);
    let tau_phase = phase_01.rem_euclid(1.0) * std::f32::consts::TAU;
    let breath = math::sin_f32(breath_phase_rad);
    let bank = strafe_bank.clamp(-1.0, 1.0);

    match kind {
        ProceduralGaitKind::BipedHumanoid => {
            // Subtle idle chest breathing + stride bob + counter-rotating limbs
            let stride_amp = (spd * 0.68).clamp(0.0, 0.90);
            let s = math::sin_f32(tau_phase);
            let c2 = math::cos_f32(tau_phase * 2.0);
            if let Some(pelvis) = dst.locals.get_mut(1) {
                pelvis.translation.y += 0.035 * c2 * spd + 0.008 * breath;
                pelvis.rotation = Quat::from_rotation_y(-0.08 * s * spd)
                    * Quat::from_rotation_z(0.06 * bank);
            }
            if let Some(chest) = dst.locals.get_mut(3) {
                chest.rotation = Quat::from_rotation_x(0.025 * breath + 0.12 * spd)
                    * Quat::from_rotation_y(0.10 * s * spd);
                chest.scale = Vec3::new(1.0 + 0.012 * breath, 1.0, 1.0 + 0.015 * breath);
            }
            // Arms swing opposite to legs (18-bone topological layout: 6/7/8 arm_l, 9/10/11 arm_r, 12/13/14 leg_l, 15/16/17 leg_r)
            if let Some(arm_l) = dst.locals.get_mut(6) {
                arm_l.rotation = Quat::from_rotation_x(-stride_amp * 0.65 * s);
            }
            if let Some(fore_l) = dst.locals.get_mut(7) {
                fore_l.rotation = Quat::from_rotation_x((-s).max(0.0) * stride_amp * 0.35);
            }
            if let Some(arm_r) = dst.locals.get_mut(9) {
                arm_r.rotation = Quat::from_rotation_x(stride_amp * 0.65 * s);
            }
            if let Some(fore_r) = dst.locals.get_mut(10) {
                fore_r.rotation = Quat::from_rotation_x(s.max(0.0) * stride_amp * 0.35);
            }
            if let Some(thigh_l) = dst.locals.get_mut(12) {
                thigh_l.rotation = Quat::from_rotation_x(stride_amp * s);
            }
            if let Some(shin_l) = dst.locals.get_mut(13) {
                let knee = (-s).max(0.0) * stride_amp * 0.85;
                shin_l.rotation = Quat::from_rotation_x(-knee);
            }
            if let Some(foot_l) = dst.locals.get_mut(14) {
                foot_l.rotation = Quat::from_rotation_x(s * stride_amp * 0.25);
            }
            if let Some(thigh_r) = dst.locals.get_mut(15) {
                thigh_r.rotation = Quat::from_rotation_x(-stride_amp * s);
            }
            if let Some(shin_r) = dst.locals.get_mut(16) {
                let knee = s.max(0.0) * stride_amp * 0.85;
                shin_r.rotation = Quat::from_rotation_x(-knee);
            }
            if let Some(foot_r) = dst.locals.get_mut(17) {
                foot_r.rotation = Quat::from_rotation_x(-s * stride_amp * 0.25);
            }
            dst.root_delta_local = Vec3::new(0.0, 0.0, -spd * 5.2 * dt_sec.max(0.0));
        }
        ProceduralGaitKind::QuadrupedWildlife => {
            // Walk/Trot (< 0.75) uses diagonal pairs; Canter/Gallop (>= 0.75) transitions to bounding phase + spine flexion!
            let gallop_blend = ((spd - 0.65) / 0.45).clamp(0.0, 1.0);
            let leg_amp = (spd * 0.62).clamp(0.0, 0.88);
            // Phase offsets [FL (6..=8), FR (9..=11), HL (12..=14), HR (15..=17)]:
            let phases = [
                0.0 * (1.0 - gallop_blend) + 0.52 * gallop_blend, // FL
                0.5 * (1.0 - gallop_blend) + 0.64 * gallop_blend, // FR
                0.5 * (1.0 - gallop_blend) + 0.00 * gallop_blend, // HL
                0.0 * (1.0 - gallop_blend) + 0.12 * gallop_blend, // HR
            ];
            let spine_wave = math::sin_f32(tau_phase);
            if let Some(pelvis) = dst.locals.get_mut(1) {
                pelvis.translation.y += 0.045 * spine_wave * gallop_blend + 0.007 * breath;
                pelvis.rotation = Quat::from_rotation_x(0.10 * spine_wave * gallop_blend)
                    * Quat::from_rotation_z(0.12 * bank);
            }
            if let Some(spine) = dst.locals.get_mut(2) {
                spine.rotation = Quat::from_rotation_x(-0.14 * spine_wave * gallop_blend);
                spine.scale = Vec3::new(1.0 + 0.018 * breath, 1.0 + 0.014 * breath, 1.0);
            }
            if let Some(neck) = dst.locals.get_mut(4) {
                neck.rotation =
                    Quat::from_rotation_x(0.08 * math::cos_f32(tau_phase) * spd + 0.03 * breath);
            }
            let leg_bones = [(6usize, 7usize, 8usize), (9, 10, 11), (12, 13, 14), (15, 16, 17)];
            for (li, &(upper, lower, foot)) in leg_bones.iter().enumerate() {
                let ang = tau_phase + phases[li] * std::f32::consts::TAU;
                let swing = math::sin_f32(ang) * leg_amp;
                let knee_fold = (-math::cos_f32(ang)).max(0.0) * leg_amp * 0.75;
                if let Some(u) = dst.locals.get_mut(upper) {
                    u.rotation = Quat::from_rotation_x(swing);
                }
                if let Some(l) = dst.locals.get_mut(lower) {
                    l.rotation = Quat::from_rotation_x(-knee_fold);
                }
                if let Some(f) = dst.locals.get_mut(foot) {
                    f.rotation = Quat::from_rotation_x(knee_fold * 0.45);
                }
            }
            dst.root_delta_local = Vec3::new(0.0, 0.0, -spd * 7.5 * dt_sec.max(0.0));
        }
        ProceduralGaitKind::AvianBird => {
            // Wing-beat amplitude blends down smoothly when gliding (low flap effort at steady soar)
            let flap_amp = (0.25 + 0.65 * spd).clamp(0.15, 0.95);
            let inner_flap = math::sin_f32(tau_phase) * flap_amp;
            // Outer primary feathers lag inner wing by -0.85 rad for realistic aerodynamic whip!
            let tip_flap = math::sin_f32(tau_phase - 0.85) * flap_amp * 0.65;
            if let Some(body) = dst.locals.get_mut(1) {
                body.translation.y += -0.04 * math::sin_f32(tau_phase) * flap_amp;
                body.rotation = Quat::from_rotation_z(0.45 * bank)
                    * Quat::from_rotation_x(-0.08 * spd);
            }
            if let Some(wing_l) = dst.locals.get_mut(4) {
                wing_l.rotation = Quat::from_rotation_z(inner_flap);
            }
            if let Some(tip_l) = dst.locals.get_mut(5) {
                tip_l.rotation = Quat::from_rotation_z(tip_flap);
            }
            if let Some(wing_r) = dst.locals.get_mut(6) {
                wing_r.rotation = Quat::from_rotation_z(-inner_flap);
            }
            if let Some(tip_r) = dst.locals.get_mut(7) {
                tip_r.rotation = Quat::from_rotation_z(-tip_flap);
            }
            dst.root_delta_local = Vec3::new(0.0, 0.0, -spd.max(0.35) * 9.0 * dt_sec.max(0.0));
        }
    }
}

/// Analytical Law-of-Cosines **2-Bone Limb/Foot IK** solver (`0` iterative loops, NaN-proof reach clamp!).
#[allow(clippy::too_many_arguments)]
pub fn solve_two_bone_ik_in_place(
    skel: &SkeletonAsset,
    buf: &mut PoseBuffer,
    root_bone: u16,
    mid_bone: u16,
    end_bone: u16,
    target_model_pos: Vec3,
    pole_model_dir: Vec3,
    weight: f32,
) {
    let mut scratch = Vec::with_capacity(skel.bone_count());
    solve_two_bone_ik_with_scratch(
        skel,
        buf,
        &mut scratch,
        root_bone,
        mid_bone,
        end_bone,
        target_model_pos,
        pole_model_dir,
        weight,
    );
}

#[allow(clippy::too_many_arguments)]
fn solve_two_bone_ik_with_scratch(
    skel: &SkeletonAsset,
    buf: &mut PoseBuffer,
    models: &mut Vec<Mat4>,
    root_bone: u16,
    mid_bone: u16,
    end_bone: u16,
    target_model_pos: Vec3,
    pole_model_dir: Vec3,
    weight: f32,
) {
    let w = weight.clamp(0.0, 1.0);
    let n = skel.bone_count();
    let (r_i, m_i, e_i) = (root_bone as usize, mid_bone as usize, end_bone as usize);
    if w <= 1e-4
        || r_i >= n
        || m_i >= n
        || e_i >= n
        || r_i == m_i
        || m_i == e_i
        || !target_model_pos.is_finite()
    {
        return;
    }

    compute_model_matrices_into(skel, &buf.locals, models);
    let p_root = models[r_i].col(3).truncate();
    let p_mid = models[m_i].col(3).truncate();
    let p_end = models[e_i].col(3).truncate();

    let l1 = (p_mid - p_root).length();
    let l2 = (p_end - p_mid).length();
    if l1 <= 1e-4 || l2 <= 1e-4 {
        return;
    }

    let blended_target = p_end.lerp(target_model_pos, w);
    let to_target = blended_target - p_root;
    let raw_dist = to_target.length();
    if raw_dist <= 1e-5 {
        return;
    }

    // Clamp reach safely inside `[(|l1 - l2| + eps), (l1 + l2) * 0.9995]` so acos never NaNs!
    let min_d = (l1 - l2).abs() + 1e-3;
    let max_d = (l1 + l2) * 0.9995;
    let d = raw_dist.clamp(min_d.min(max_d), max_d);
    let dir_target = to_target / raw_dist;

    // Law of cosines for interior angle at root (`alpha`) between `dir_target` and upper bone:
    let cos_alpha = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_alpha = math::sqrt_f32((1.0 - cos_alpha * cos_alpha).max(0.0));

    // Ortho-normalize pole direction perpendicular to `dir_target`
    let fallback_pole = if dir_target.z.abs() < 0.9 {
        Vec3::Z
    } else {
        Vec3::X
    };
    let raw_pole = if pole_model_dir.is_finite() && pole_model_dir.length_squared() > 1e-6 {
        pole_model_dir
    } else {
        fallback_pole
    };
    let mut bend_normal = dir_target.cross(raw_pole);
    if bend_normal.length_squared() < 1e-6 {
        bend_normal = dir_target.cross(fallback_pole);
    }
    bend_normal = bend_normal.normalize_or_zero();
    let pole_ortho = bend_normal.cross(dir_target).normalize_or_zero();

    let desired_mid_model = p_root + (dir_target * cos_alpha + pole_ortho * sin_alpha) * l1;
    let desired_end_model = p_root + dir_target * d;

    // 1. Rotate root_bone in model space so `(p_mid - p_root)` aligns with `(desired_mid_model - p_root)`
    let cur_upper_dir = (p_mid - p_root) / l1;
    let new_upper_dir = (desired_mid_model - p_root).normalize_or_zero();
    let delta_root_model = Quat::from_rotation_arc(cur_upper_dir, new_upper_dir);

    let parent_root_rot = {
        let pr = skel.parent_indices[r_i];
        if pr >= 0 {
            let (_, r, _) = models[pr as usize].to_scale_rotation_translation();
            r.normalize()
        } else {
            Quat::IDENTITY
        }
    };
    let (_, cur_root_model_rot, _) = models[r_i].to_scale_rotation_translation();
    let new_root_model_rot = (delta_root_model * cur_root_model_rot.normalize()).normalize();
    buf.locals[r_i].rotation = (parent_root_rot.inverse() * new_root_model_rot).normalize();

    // 2. Recompute mid_bone model pose after root rotation, then align lower bone toward `desired_end_model`
    compute_model_matrices_into(skel, &buf.locals, models);
    let p_mid_after = models[m_i].col(3).truncate();
    let p_end_after = models[e_i].col(3).truncate();
    let cur_lower_dir = (p_end_after - p_mid_after).normalize_or_zero();
    let new_lower_dir = (desired_end_model - p_mid_after).normalize_or_zero();
    if cur_lower_dir.length_squared() > 0.25 && new_lower_dir.length_squared() > 0.25 {
        let delta_mid_model = Quat::from_rotation_arc(cur_lower_dir, new_lower_dir);
        let parent_mid = skel.parent_indices[m_i];
        let parent_mid_rot = if parent_mid >= 0 {
            let (_, r, _) = models[parent_mid as usize].to_scale_rotation_translation();
            r.normalize()
        } else {
            Quat::IDENTITY
        };
        let (_, cur_mid_model_rot, _) = models[m_i].to_scale_rotation_translation();
        let new_mid_model_rot = (delta_mid_model * cur_mid_model_rot.normalize()).normalize();
        buf.locals[m_i].rotation = (parent_mid_rot.inverse() * new_mid_model_rot).normalize();
    }
}

/// Damped angular-cone **Look-At / Head-Aim IK** solver (`bone` `-Z` forward aims toward `target_model_pos`).
pub fn solve_look_at_ik_in_place(
    skel: &SkeletonAsset,
    buf: &mut PoseBuffer,
    bone: u16,
    target_model_pos: Vec3,
    max_angle_rad: f32,
    weight: f32,
) {
    let mut scratch = Vec::with_capacity(skel.bone_count());
    solve_look_at_ik_with_scratch(skel, buf, &mut scratch, bone, target_model_pos, max_angle_rad, weight);
}

fn solve_look_at_ik_with_scratch(
    skel: &SkeletonAsset,
    buf: &mut PoseBuffer,
    models: &mut Vec<Mat4>,
    bone: u16,
    target_model_pos: Vec3,
    max_angle_rad: f32,
    weight: f32,
) {
    let b_i = bone as usize;
    let w = weight.clamp(0.0, 1.0);
    if w <= 1e-4 || b_i >= skel.bone_count() || !target_model_pos.is_finite() {
        return;
    }
    compute_model_matrices_into(skel, &buf.locals, models);
    let bone_pos = models[b_i].col(3).truncate();
    let to_target = target_model_pos - bone_pos;
    if to_target.length_squared() <= 1e-6 {
        return;
    }
    let desired_fwd = to_target.normalize();
    let (_, cur_model_rot, _) = models[b_i].to_scale_rotation_translation();
    let cur_rot = cur_model_rot.normalize();
    let cur_fwd = (cur_rot * Vec3::NEG_Z).normalize_or_zero();

    let full_arc = Quat::from_rotation_arc(cur_fwd, desired_fwd);
    let (axis, angle) = full_arc.to_axis_angle();
    let clamped_angle = angle.clamp(-max_angle_rad.max(0.05), max_angle_rad.max(0.05)) * w;
    let clamped_delta = if axis.is_finite() && axis.length_squared() > 0.25 {
        Quat::from_axis_angle(axis.normalize(), clamped_angle)
    } else {
        Quat::IDENTITY
    };

    let parent_rot = {
        let p = skel.parent_indices[b_i];
        if p >= 0 {
            let (_, r, _) = models[p as usize].to_scale_rotation_translation();
            r.normalize()
        } else {
            Quat::IDENTITY
        }
    };
    let new_model_rot = (clamped_delta * cur_rot).normalize();
    buf.locals[b_i].rotation = (parent_rot.inverse() * new_model_rot).normalize();
}

// ============================================================================
// Flat Bytecode `AnimGraphDef` & Authoring Compiler (Esoterica Separation!)
// ============================================================================

/// 1D Blend Space sample point (`param_x` -> `clip_idx`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlendSample1D {
    pub threshold: f32,
    pub clip_idx: u16,
}

/// 2D Directional Blend Space sample point (`(move_x, move_y)` -> `clip_idx`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlendSample2D {
    pub coord_xy: [f32; 2],
    pub clip_idx: u16,
}

/// Flat runtime bytecode state node (zero AST/virtual dispatch).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RuntimeStateMotion {
    SingleClip {
        clip_idx: u16,
    },
    BlendSpace1D {
        samples: SmallVec<[BlendSample1D; 6]>,
        sync_phase_locked: bool,
    },
    BlendSpace2D {
        samples: SmallVec<[BlendSample2D; 8]>,
        sync_phase_locked: bool,
    },
    ProceduralGait {
        kind: ProceduralGaitKind,
        cycle_freq_hz: f32,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TransitionCmpOp {
    Greater,
    LessEq,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AnimParamSlot {
    SpeedNorm,
    GroundedBool,
    AimWeight,
}

/// Flat compiled state-machine transition rule.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimeTransition {
    pub from_state: u16,
    pub to_state: u16,
    pub param: AnimParamSlot,
    pub op: TransitionCmpOp,
    pub threshold: f32,
    pub crossfade_sec: f32,
}

/// Immutable compiled runtime Animation Graph (`Pod`/flat vectors, shared across 10,000+ entities).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimGraphDef {
    pub id: String,
    pub initial_state: u16,
    pub states: Vec<(String, RuntimeStateMotion)>,
    pub transitions: Vec<RuntimeTransition>,
}

/// Authoring-only declarative RON Animation Graph (`*.anim.ron`) compiled into [`AnimGraphDef`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuthoringGraphDefinition {
    pub id: String,
    pub initial_state: String,
    pub states: BTreeMap<String, RuntimeStateMotion>,
    pub transitions: Vec<(String, String, AnimParamSlot, TransitionCmpOp, f32, f32)>,
}

impl AuthoringGraphDefinition {
    /// Compiles authoring string-keyed graph nodes into a flat index-addressed [`AnimGraphDef`].
    pub fn compile_to_runtime(&self) -> Result<AnimGraphDef, AnimError> {
        if self.states.is_empty() {
            return Err(AnimError::GraphCompile("graph has zero states".into()));
        }
        let mut name_to_idx = BTreeMap::new();
        let mut states = Vec::with_capacity(self.states.len());
        for (idx, (name, motion)) in self.states.iter().enumerate() {
            name_to_idx.insert(name.as_str(), idx as u16);
            states.push((name.clone(), motion.clone()));
        }
        let Some(&initial_state) = name_to_idx.get(self.initial_state.as_str()) else {
            return Err(AnimError::GraphCompile(format!(
                "unknown initial_state '{}'",
                self.initial_state
            )));
        };

        let mut transitions = Vec::with_capacity(self.transitions.len());
        for (from, to, param, op, threshold, fade) in &self.transitions {
            let Some(&f_idx) = name_to_idx.get(from.as_str()) else {
                return Err(AnimError::GraphCompile(format!(
                    "unknown transition source '{from}'"
                )));
            };
            let Some(&t_idx) = name_to_idx.get(to.as_str()) else {
                return Err(AnimError::GraphCompile(format!(
                    "unknown transition target '{to}'"
                )));
            };
            transitions.push(RuntimeTransition {
                from_state: f_idx,
                to_state: t_idx,
                param: *param,
                op: *op,
                threshold: *threshold,
                crossfade_sec: fade.max(0.01),
            });
        }

        Ok(AnimGraphDef {
            id: self.id.clone(),
            initial_state,
            states,
            transitions,
        })
    }
}

/// Runtime parameters fed per entity to [`AnimGraphInstance::evaluate`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AnimGraphParams {
    pub speed_norm: f32,
    pub move_xy: Vec2,
    pub strafe_bank: f32,
    pub grounded: bool,
    pub look_at_target_model: Option<Vec3>,
    pub left_foot_ik_model: Option<(u16, u16, u16, Vec3)>,
    pub right_foot_ik_model: Option<(u16, u16, u16, Vec3)>,
}

/// Compact per-entity runtime animation state (`28` bytes, `Copy`!).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimGraphInstance {
    pub current_state: u16,
    pub prev_state: Option<u16>,
    /// Shared Esoterica-style `SyncTrack` normalized phase `[0.0, 1.0)` preserved across transitions!
    pub sync_phase_01: f32,
    pub crossfade_elapsed_sec: f32,
    pub crossfade_duration_sec: f32,
    pub breath_phase_rad: f32,
    pub montage_seq: u8,
}

impl Default for AnimGraphInstance {
    fn default() -> Self {
        Self::new(0)
    }
}

impl AnimGraphInstance {
    pub const fn new(initial_state: u16) -> Self {
        Self {
            current_state: initial_state,
            prev_state: None,
            sync_phase_01: 0.0,
            crossfade_elapsed_sec: 0.0,
            crossfade_duration_sec: 0.2,
            breath_phase_rad: 0.0,
            montage_seq: 0,
        }
    }

    /// Packs into the 8-byte wire [`AnimSyncState`] component (`TDD-007` §3).
    pub fn to_sync_state(&self, move_xy: Vec2, aim_pitch_rad: f32) -> AnimSyncState {
        AnimSyncState {
            state_id: self.current_state,
            normalized_time_unorm16: (self.sync_phase_01.rem_euclid(1.0) * 65535.0).round() as u16,
            move_blend_x_i8: (move_xy.x.clamp(-1.0, 1.0) * 127.0).round() as i8,
            move_blend_y_i8: (move_xy.y.clamp(-1.0, 1.0) * 127.0).round() as i8,
            aim_pitch_i8: ((aim_pitch_rad / std::f32::consts::FRAC_PI_2).clamp(-1.0, 1.0) * 127.0)
                .round() as i8,
            montage_trigger_seq: self.montage_seq,
        }
    }

    /// Steps transitions, records deferred [`PoseTask`]s (including 1D/2D `SyncTrack`-locked blend
    /// spaces, crossfade root-motion blending, and 2-bone/look-at IK), and executes them on `pool`!
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_evaluate(
        &mut self,
        graph: &AnimGraphDef,
        skel: &SkeletonAsset,
        clips: &[AnimClip],
        masks: &[BoneMask],
        params: &AnimGraphParams,
        dt_sec: f32,
        queue: &mut PoseTaskQueue,
        pool: &mut PoseBufferPool,
    ) -> Result<EvaluatedSkeletonPose, AnimError> {
        let dt = dt_sec.max(0.0);
        self.breath_phase_rad =
            (self.breath_phase_rad + dt * (1.8 + params.speed_norm.clamp(0.0, 1.5) * 2.4))
                .rem_euclid(std::f32::consts::TAU);

        // 1. Evaluate bytecode state transitions when not already mid-crossfade
        if self.prev_state.is_none() {
            for tr in &graph.transitions {
                if tr.from_state != self.current_state {
                    continue;
                }
                let val = match tr.param {
                    AnimParamSlot::SpeedNorm => params.speed_norm,
                    AnimParamSlot::GroundedBool => {
                        if params.grounded {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    AnimParamSlot::AimWeight => {
                        if params.look_at_target_model.is_some() {
                            1.0
                        } else {
                            0.0
                        }
                    }
                };
                let fired = match tr.op {
                    TransitionCmpOp::Greater => val > tr.threshold,
                    TransitionCmpOp::LessEq => val <= tr.threshold,
                };
                if fired {
                    self.prev_state = Some(self.current_state);
                    self.current_state = tr.to_state;
                    self.crossfade_elapsed_sec = 0.0;
                    self.crossfade_duration_sec = tr.crossfade_sec.max(0.01);
                    break;
                }
            }
        } else {
            self.crossfade_elapsed_sec += dt;
            if self.crossfade_elapsed_sec >= self.crossfade_duration_sec {
                self.prev_state = None;
            }
        }

        // Advance shared normalized `SyncTrack` phase so walk <-> run never foot-slides!
        let rate_hz = self.effective_cycle_rate_hz(graph, clips, params);
        self.sync_phase_01 = (self.sync_phase_01 + dt * rate_hz).rem_euclid(1.0);

        queue.clear();
        self.emit_state_tasks(graph, params, dt, self.current_state, 0, 1, queue);

        let final_slot = if let Some(prev) = self.prev_state {
            self.emit_state_tasks(graph, params, dt, prev, 2, 3, queue);
            let alpha = (self.crossfade_elapsed_sec / self.crossfade_duration_sec).clamp(0.0, 1.0);
            // Smoothstep inertialized transition weight
            let smooth_alpha = alpha * alpha * (3.0 - 2.0 * alpha);
            queue.push(PoseTask::BlendPoses {
                dst_slot: 0,
                src_a: 2,
                src_b: 0,
                weight: smooth_alpha,
                mask_idx: None,
            });
            0u8
        } else {
            0u8
        };

        // Append optional post-graph IK tasks (`TwoBoneIk` feet + `LookAtIk` head)
        if let Some((r, m, e, target)) = params.left_foot_ik_model {
            queue.push(PoseTask::SolveTwoBoneIk {
                slot: final_slot,
                root_bone: r,
                mid_bone: m,
                end_bone: e,
                target_model_pos: target,
                pole_model_dir: Vec3::NEG_Z,
                weight: 1.0,
            });
        }
        if let Some((r, m, e, target)) = params.right_foot_ik_model {
            queue.push(PoseTask::SolveTwoBoneIk {
                slot: final_slot,
                root_bone: r,
                mid_bone: m,
                end_bone: e,
                target_model_pos: target,
                pole_model_dir: Vec3::NEG_Z,
                weight: 1.0,
            });
        }
        if let Some(look_target) = params.look_at_target_model {
            if let Some(head_bone) = skel.find_bone("head") {
                queue.push(PoseTask::SolveLookAtIk {
                    slot: final_slot,
                    bone: head_bone,
                    target_model_pos: look_target,
                    max_angle_rad: 1.05,
                    weight: 0.85,
                });
            }
        }

        queue.execute(skel, clips, masks, pool, final_slot)
    }

    fn effective_cycle_rate_hz(
        &self,
        graph: &AnimGraphDef,
        clips: &[AnimClip],
        params: &AnimGraphParams,
    ) -> f32 {
        let Some((_, motion)) = graph.states.get(self.current_state as usize) else {
            return 1.0;
        };
        match motion {
            RuntimeStateMotion::SingleClip { clip_idx } => clips
                .get(*clip_idx as usize)
                .map(|c| 1.0 / c.duration_sec.max(0.05))
                .unwrap_or(1.0),
            RuntimeStateMotion::BlendSpace1D { samples, .. } => {
                if samples.is_empty() {
                    1.0
                } else {
                    let (i0, i1, t) = eval_1d_weights(samples, params.speed_norm);
                    let r0 = clips
                        .get(samples[i0].clip_idx as usize)
                        .map(|c| 1.0 / c.duration_sec.max(0.05))
                        .unwrap_or(1.0);
                    let r1 = clips
                        .get(samples[i1].clip_idx as usize)
                        .map(|c| 1.0 / c.duration_sec.max(0.05))
                        .unwrap_or(1.0);
                    r0 + (r1 - r0) * t
                }
            }
            RuntimeStateMotion::BlendSpace2D { samples, .. } => samples
                .first()
                .and_then(|s| clips.get(s.clip_idx as usize))
                .map(|c| 1.0 / c.duration_sec.max(0.05))
                .unwrap_or(1.2),
            RuntimeStateMotion::ProceduralGait { cycle_freq_hz, .. } => {
                (cycle_freq_hz * (0.45 + 0.85 * params.speed_norm.clamp(0.0, 1.5))).max(0.25)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_state_tasks(
        &self,
        graph: &AnimGraphDef,
        params: &AnimGraphParams,
        dt: f32,
        state_idx: u16,
        dst_slot: u8,
        scratch_slot: u8,
        queue: &mut PoseTaskQueue,
    ) {
        let Some((_, motion)) = graph.states.get(state_idx as usize) else {
            queue.push(PoseTask::ResetBind { dst_slot });
            return;
        };
        match motion {
            RuntimeStateMotion::SingleClip { clip_idx } => {
                queue.push(PoseTask::SampleClip {
                    dst_slot,
                    clip_idx: *clip_idx,
                    normalized_time: self.sync_phase_01,
                    dt_sec: dt,
                });
            }
            RuntimeStateMotion::BlendSpace1D { samples, .. } => {
                if samples.is_empty() {
                    queue.push(PoseTask::ResetBind { dst_slot });
                    return;
                }
                let (i0, i1, t) = eval_1d_weights(samples, params.speed_norm);
                queue.push(PoseTask::SampleClip {
                    dst_slot,
                    clip_idx: samples[i0].clip_idx,
                    normalized_time: self.sync_phase_01,
                    dt_sec: dt,
                });
                if i0 != i1 && t > 1e-4 {
                    queue.push(PoseTask::SampleClip {
                        dst_slot: scratch_slot,
                        clip_idx: samples[i1].clip_idx,
                        normalized_time: self.sync_phase_01,
                        dt_sec: dt,
                    });
                    queue.push(PoseTask::BlendPoses {
                        dst_slot,
                        src_a: dst_slot,
                        src_b: scratch_slot,
                        weight: t,
                        mask_idx: None,
                    });
                }
            }
            RuntimeStateMotion::BlendSpace2D { samples, .. } => {
                if samples.is_empty() {
                    queue.push(PoseTask::ResetBind { dst_slot });
                    return;
                }
                // Inverse-distance Shepards blend across top-2 closest 2D directional samples
                let (i0, i1, w1) = eval_2d_top2_weights(samples, params.move_xy);
                queue.push(PoseTask::SampleClip {
                    dst_slot,
                    clip_idx: samples[i0].clip_idx,
                    normalized_time: self.sync_phase_01,
                    dt_sec: dt,
                });
                if i0 != i1 && w1 > 1e-4 {
                    queue.push(PoseTask::SampleClip {
                        dst_slot: scratch_slot,
                        clip_idx: samples[i1].clip_idx,
                        normalized_time: self.sync_phase_01,
                        dt_sec: dt,
                    });
                    queue.push(PoseTask::BlendPoses {
                        dst_slot,
                        src_a: dst_slot,
                        src_b: scratch_slot,
                        weight: w1,
                        mask_idx: None,
                    });
                }
            }
            RuntimeStateMotion::ProceduralGait { kind, .. } => {
                queue.push(PoseTask::SynthesizeProceduralGait {
                    dst_slot,
                    kind: *kind,
                    phase_01: self.sync_phase_01,
                    speed_norm: params.speed_norm,
                    strafe_bank: params.strafe_bank,
                    breath_phase_rad: self.breath_phase_rad,
                    dt_sec: dt,
                });
            }
        }
    }
}

fn eval_1d_weights(samples: &[BlendSample1D], x: f32) -> (usize, usize, f32) {
    if samples.len() == 1 || x <= samples[0].threshold {
        return (0, 0, 0.0);
    }
    let last = samples.len() - 1;
    if x >= samples[last].threshold {
        return (last, last, 0.0);
    }
    for i in 0..last {
        let a = samples[i].threshold;
        let b = samples[i + 1].threshold;
        if x >= a && x <= b {
            let span = (b - a).max(1e-5);
            return (i, i + 1, ((x - a) / span).clamp(0.0, 1.0));
        }
    }
    (0, 0, 0.0)
}

fn eval_2d_top2_weights(samples: &[BlendSample2D], pt: Vec2) -> (usize, usize, f32) {
    if samples.len() == 1 {
        return (0, 0, 0.0);
    }
    let mut best0 = (0usize, f32::INFINITY);
    let mut best1 = (0usize, f32::INFINITY);
    for (i, s) in samples.iter().enumerate() {
        let d = (Vec2::from(s.coord_xy) - pt).length();
        if d < best0.1 {
            best1 = best0;
            best0 = (i, d);
        } else if d < best1.1 {
            best1 = (i, d);
        }
    }
    if best0.1 <= 1e-4 {
        return (best0.0, best0.0, 0.0);
    }
    let inv0 = 1.0 / best0.1;
    let inv1 = 1.0 / best1.1.max(1e-4);
    let w1 = (inv1 / (inv0 + inv1)).clamp(0.0, 1.0);
    (best0.0, best1.0, w1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn esoterica_graph_pose_task_queue_ik_dual_quat_and_creature_gaits() {
        let skel = SkeletonAsset::preset_biped_humanoid();
        assert_eq!(skel.bone_count(), 18);
        let thigh_l = skel.find_bone("thigh_l").unwrap();
        let shin_l = skel.find_bone("shin_l").unwrap();
        let foot_l = skel.find_bone("foot_l").unwrap();

        // Compile authoring RON graph -> flat runtime bytecode AnimGraphDef
        let mut states = BTreeMap::new();
        states.insert(
            "Idle".into(),
            RuntimeStateMotion::ProceduralGait {
                kind: ProceduralGaitKind::BipedHumanoid,
                cycle_freq_hz: 0.8,
            },
        );
        states.insert(
            "Locomotion".into(),
            RuntimeStateMotion::ProceduralGait {
                kind: ProceduralGaitKind::BipedHumanoid,
                cycle_freq_hz: 1.9,
            },
        );
        let authoring = AuthoringGraphDefinition {
            id: "anim/fps_pawn".into(),
            initial_state: "Idle".into(),
            states,
            transitions: vec![
                (
                    "Idle".into(),
                    "Locomotion".into(),
                    AnimParamSlot::SpeedNorm,
                    TransitionCmpOp::Greater,
                    0.1,
                    0.18,
                ),
                (
                    "Locomotion".into(),
                    "Idle".into(),
                    AnimParamSlot::SpeedNorm,
                    TransitionCmpOp::LessEq,
                    0.05,
                    0.20,
                ),
            ],
        };
        let graph = authoring.compile_to_runtime().expect("compile graph");

        let mut inst = AnimGraphInstance::new(graph.initial_state);
        let mut queue = PoseTaskQueue::default();
        let mut pool = PoseBufferPool::with_capacity(6, &skel);

        // Trigger Idle -> Locomotion transition + real 3-joint 2-bone left foot IK (`thigh_l -> shin_l -> foot_l`) + head look-at IK!
        let foot_target = Vec3::new(-0.14, 0.25, -0.18);
        let params = AnimGraphParams {
            speed_norm: 0.9,
            move_xy: Vec2::new(0.0, 1.0),
            strafe_bank: 0.15,
            grounded: true,
            look_at_target_model: Some(Vec3::new(2.0, 1.6, -3.0)),
            left_foot_ik_model: Some((thigh_l, shin_l, foot_l, foot_target)),
            right_foot_ik_model: None,
        };
        let pose = inst
            .step_and_evaluate(&graph, &skel, &[], &[], &params, 1.0 / 60.0, &mut queue, &mut pool)
            .expect("evaluate pose");
        assert_eq!(pose.skin_matrices_3x4.len(), 18);
        assert_eq!(pose.skin_dual_quats.len(), 18);
        assert!(pose.sockets_model.contains_key("muzzle"));
        assert!(pose.root_delta_local.z < 0.0, "forward locomotion must produce negative-Z root motion");
        let solved_foot = pose.model_matrices[foot_l as usize].col(3).truncate();
        assert!(
            (solved_foot - foot_target).length() < 1e-3,
            "preset_biped_humanoid 2-bone foot IK {solved_foot:?} missed target {foot_target:?}"
        );

        // Verify Quadruped Wildlife preset ALSO supports real 2-bone sloped-terrain foot IK!
        let quad_ik_skel = SkeletonAsset::preset_quadruped_wildlife();
        let mut quad_ik_buf = PoseBuffer::from_skeleton(&quad_ik_skel);
        let q_fl_u = quad_ik_skel.find_bone("front_upper_l").unwrap();
        let q_fl_m = quad_ik_skel.find_bone("front_lower_l").unwrap();
        let q_fl_f = quad_ik_skel.find_bone("front_foot_l").unwrap();
        let q_target = Vec3::new(-0.16, 0.35, -0.55);
        solve_two_bone_ik_in_place(&quad_ik_skel, &mut quad_ik_buf, q_fl_u, q_fl_m, q_fl_f, q_target, Vec3::Z, 1.0);
        let q_models = compute_model_matrices(&quad_ik_skel, &quad_ik_buf.locals);
        assert!(
            (q_models[q_fl_f as usize].col(3).truncate() - q_target).length() < 1e-3,
            "preset_quadruped_wildlife 2-bone foot IK missed target!"
        );

        // Verify valid 3-joint 2-bone IK reaches exact reachable target within millimeter precision!
        let chain_skel = SkeletonAsset::new(
            "leg_3bone",
            vec!["hip".into(), "knee".into(), "ankle".into()],
            vec![-1, 0, 1],
            vec![
                JointTrs {
                    translation: Vec3::new(0.0, 1.0, 0.0),
                    ..Default::default()
                },
                JointTrs {
                    translation: Vec3::new(0.0, -0.5, 0.05),
                    ..Default::default()
                },
                JointTrs {
                    translation: Vec3::new(0.0, -0.5, -0.05),
                    ..Default::default()
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let mut leg_buf = PoseBuffer::from_skeleton(&chain_skel);
        let target = Vec3::new(0.0, 0.28, -0.32);
        solve_two_bone_ik_in_place(
            &chain_skel,
            &mut leg_buf,
            0,
            1,
            2,
            target,
            Vec3::NEG_Z,
            1.0,
        );
        let ik_models = compute_model_matrices(&chain_skel, &leg_buf.locals);
        let ankle_pos = ik_models[2].col(3).truncate();
        assert!(
            (ankle_pos - target).length() < 1e-3,
            "2-bone IK ankle {ankle_pos:?} missed target {target:?}"
        );

        // Verify Quadruped & Avian procedural wildlife synthesizers + Dual-Quat antipodality blend
        let quad_skel = SkeletonAsset::preset_quadruped_wildlife();
        let mut quad_buf = PoseBuffer::from_skeleton(&quad_skel);
        synthesize_procedural_pose(
            &quad_skel,
            ProceduralGaitKind::QuadrupedWildlife,
            0.35,
            1.1,
            -0.2,
            1.2,
            1.0 / 60.0,
            &mut quad_buf,
        );
        assert!(quad_buf.root_delta_local.z < -0.1);

        let bird_skel = SkeletonAsset::preset_avian_bird();
        let mut bird_buf = PoseBuffer::from_skeleton(&bird_skel);
        synthesize_procedural_pose(
            &bird_skel,
            ProceduralGaitKind::AvianBird,
            0.25,
            0.8,
            0.4,
            0.5,
            1.0 / 60.0,
            &mut bird_buf,
        );
        assert!(bird_buf.locals[4].rotation != Quat::IDENTITY);

        let q_pos = Quat::from_rotation_z(1.2);
        let dq_a = GpuDualQuat::from_rotation_translation(q_pos, Vec3::new(1.0, 2.0, 3.0));
        let dq_b = GpuDualQuat::from_rotation_translation(-q_pos, Vec3::new(1.0, 2.0, 3.0));
        let blended = GpuDualQuat::blend_weighted(&[(dq_a, 0.5), (dq_b, 0.5)]);
        let pt = blended.transform_point3(Vec3::X);
        let expected = dq_a.transform_point3(Vec3::X);
        assert!((pt - expected).length() < 1e-4, "antipodal DualQuat blend collapsed!");
    }
}
