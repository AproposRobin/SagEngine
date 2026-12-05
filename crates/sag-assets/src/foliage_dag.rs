//! Voxel-Nanite Botanical Crown Assemblies, Monotonic Cluster-DAG Cooker, `4x4x4` `u64`-Bitmask
//! Sparse Micro-Voxel Bricks, and Heitz et al. (SIGGRAPH 2015) 6-Byte SGGX Microflake Fitting
//! (`TDD-005` v2.1 / `TDD-007` v2.1).
//!
//! Designed for 100% standard `wgpu` DX12 / Vulkan / Metal / WARP pipelines (zero hardware Mesh
//! Shaders or RT cores required, enabling high FPS on older GPUs and laptops):
//! - **Band 0 (`0 .. near_mesh_end_m`):** Crisp opaque `meshopt` 3D triangle `LOD0 / LOD1` hero
//!   geometry (zero alpha-masked `discard` cards).
//! - **Transition Zone (`transition_start_m .. near_mesh_end_m`):** Deterministic Interleaved
//!   Gradient Noise (`IGN`) screen-door dither crossfade by distance + screen-space error (`SSE`).
//! - **Band 1 (`transition_start_m .. horizon_hlod_start_m`):** Hierarchical `4x4x4` (`u64` 64-bit
//!   occupancy bitmask) Sparse Voxel Bricks shaded once per visible pixel with SGGX symmetric
//!   microflake projected-area normals, dual-albedo, warm back-lit sun subsurface transmittance,
//!   canopy cone-AO, and pixel-clamped wind sway.
//! - **Band 2 (`> horizon_hlod_start_m`):** `256m` `WorldCell` merged horizon HLOD representation.

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::cas::AssetId;
use crate::cooker::{cook_mesh_data, CookedMesh};
use crate::error::AssetError;
use crate::mesh::{MeshData, ProxyVertex};
use crate::slots::{Aabb, AssetSource};

/// Scalability preset controlling distance bands & SSE thresholds so older GPUs can pull the
/// `u64` Voxel-Brick transition closer without sacrificing lush 3D silhouettes or self-shadowing.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoxelScalabilityPreset {
    /// Older GPUs / integrated laptop adapters (`transition 14–20m`, `SSE 1.75px`).
    Low,
    /// Mainstream 60 FPS target (`transition 22–30m`, `SSE 1.50px`).
    Medium,
    /// Default High quality (`transition 30–42m`, `SSE 1.25px`, `1,500m` horizon HLOD).
    #[default]
    High,
    /// Enthusiast Ultra vistas (`transition 45–60m`, `SSE 1.00px`, `2,400m` horizon HLOD).
    Ultra,
}

/// Explicit 4-band distance & screen-space error (`SSE`) configuration (`TDD-005` v2.1).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VoxelDistanceConfig {
    /// Start of the IGN screen-door dither crossfade from Hero Mesh to Fine `u64` Voxel Bricks (m).
    pub transition_start_m: f32,
    /// End of Band 0 Hero Mesh rendering; beyond this distance 100% of trees use Voxel Bricks (m).
    pub near_mesh_end_m: f32,
    /// Distance where Fine Crown Bricks (`Level 1`) merge into Coarse Macro-Bricks (`Level 2`) (m).
    pub coarse_brick_start_m: f32,
    /// Start of Band 2 `256m` `WorldCell` Horizon HLOD handoff (m).
    pub horizon_hlod_start_m: f32,
    /// Monotonic Cluster-DAG projected error threshold in pixels (`1.25 px` default).
    pub sse_threshold_px: f32,
    /// Screen-space pixel footprint below which high-frequency leaf flutter attenuates for TAA stability.
    pub flutter_atten_px: f32,
    pub _pad: [f32; 2],
}

impl Default for VoxelDistanceConfig {
    fn default() -> Self {
        Self::from_preset(VoxelScalabilityPreset::High)
    }
}

impl VoxelDistanceConfig {
    pub const fn from_preset(preset: VoxelScalabilityPreset) -> Self {
        match preset {
            VoxelScalabilityPreset::Low => Self {
                transition_start_m: 14.0,
                near_mesh_end_m: 20.0,
                coarse_brick_start_m: 140.0,
                horizon_hlod_start_m: 900.0,
                sse_threshold_px: 1.75,
                flutter_atten_px: 2.5,
                _pad: [0.0; 2],
            },
            VoxelScalabilityPreset::Medium => Self {
                transition_start_m: 22.0,
                near_mesh_end_m: 30.0,
                coarse_brick_start_m: 220.0,
                horizon_hlod_start_m: 1200.0,
                sse_threshold_px: 1.50,
                flutter_atten_px: 2.25,
                _pad: [0.0; 2],
            },
            VoxelScalabilityPreset::High => Self {
                transition_start_m: 30.0,
                near_mesh_end_m: 42.0,
                coarse_brick_start_m: 320.0,
                horizon_hlod_start_m: 1500.0,
                sse_threshold_px: 1.25,
                flutter_atten_px: 2.0,
                _pad: [0.0; 2],
            },
            VoxelScalabilityPreset::Ultra => Self {
                transition_start_m: 45.0,
                near_mesh_end_m: 60.0,
                coarse_brick_start_m: 480.0,
                horizon_hlod_start_m: 2400.0,
                sse_threshold_px: 1.00,
                flutter_atten_px: 1.75,
                _pad: [0.0; 2],
            },
        }
    }

    /// Sanitizes user-edited config values so `0 < transition_start_m < near_mesh_end_m < coarse < horizon`.
    pub fn sanitized(mut self) -> Self {
        if !self.transition_start_m.is_finite() || self.transition_start_m < 2.0 {
            self.transition_start_m = 2.0;
        }
        if !self.near_mesh_end_m.is_finite() || self.near_mesh_end_m <= self.transition_start_m + 1.0
        {
            self.near_mesh_end_m = self.transition_start_m + 6.0;
        }
        if !self.coarse_brick_start_m.is_finite()
            || self.coarse_brick_start_m <= self.near_mesh_end_m + 10.0
        {
            self.coarse_brick_start_m = self.near_mesh_end_m * 5.0;
        }
        if !self.horizon_hlod_start_m.is_finite()
            || self.horizon_hlod_start_m <= self.coarse_brick_start_m + 32.0
        {
            self.horizon_hlod_start_m = self.coarse_brick_start_m + 512.0;
        }
        if !self.sse_threshold_px.is_finite() {
            self.sse_threshold_px = 1.25;
        } else {
            self.sse_threshold_px = self.sse_threshold_px.clamp(0.25, 8.0);
        }
        if !self.flutter_atten_px.is_finite() {
            self.flutter_atten_px = 2.0;
        } else {
            self.flutter_atten_px = self.flutter_atten_px.clamp(0.5, 8.0);
        }
        self._pad = [0.0; 2];
        self
    }
}

/// Compact 6-Byte Heitz et al. (SIGGRAPH 2015) SGGX Symmetric Microflake Distribution (`TDD-005` / `TDD-007`).
///
/// Encodes the 3x3 symmetric positive-definite projected-area matrix `S`:
/// - `sigma_xyz_unorm8`: `sqrt(S_xx), sqrt(S_yy), sqrt(S_zz)` in `[0, 1]`
/// - `corr_xy_xz_yz_snorm8`: `r_xy, r_xz, r_yz` in `[-1, 1]`
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SggxMicroflake6B {
    pub sigma_xyz_unorm8: [u8; 3],
    pub corr_xy_xz_yz_snorm8: [i8; 3],
}

const _: () = assert!(std::mem::size_of::<SggxMicroflake6B>() == 6);

impl Default for SggxMicroflake6B {
    fn default() -> Self {
        // Slightly oblate horizontal foliage canopy default
        Self {
            sigma_xyz_unorm8: [168, 224, 168],
            corr_xy_xz_yz_snorm8: [0, 0, 0],
        }
    }
}

impl SggxMicroflake6B {
    /// Fits the 6-parameter SGGX symmetric projected-area matrix from area-weighted surface normals.
    pub fn fit_from_normals_weighted(samples: &[(Vec3, f32)]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut w_sum = 0.0f32;
        let mut s_xx = 0.0f32;
        let mut s_yy = 0.0f32;
        let mut s_zz = 0.0f32;
        let mut s_xy = 0.0f32;
        let mut s_xz = 0.0f32;
        let mut s_yz = 0.0f32;

        for &(n_raw, area) in samples {
            let w = if area.is_finite() && area > 0.0 {
                area
            } else {
                continue;
            };
            let n = n_raw.normalize_or_zero();
            if n.length_squared() < 0.25 {
                continue;
            }
            // Projected area of a double-sided microflake with normal `n` is `|omega . n|`;
            // second moment covariance with isotropic microflake roughness floor `eps = 0.06`
            // guarantees strict positive-definiteness even for planar needle fans.
            s_xx += w * (n.x * n.x + 0.06);
            s_yy += w * (n.y * n.y + 0.06);
            s_zz += w * (n.z * n.z + 0.06);
            s_xy += w * (n.x * n.y);
            s_xz += w * (n.x * n.z);
            s_yz += w * (n.y * n.z);
            w_sum += w;
        }

        if w_sum <= 1e-8 {
            return Self::default();
        }

        let inv = 1.0 / w_sum;
        s_xx *= inv;
        s_yy *= inv;
        s_zz *= inv;
        s_xy *= inv;
        s_xz *= inv;
        s_yz *= inv;

        // Normalize peak diagonal to <= 1.0 so sigma stays inside [0.15, 1.0].
        let max_diag = s_xx.max(s_yy).max(s_zz).max(1e-6);
        let norm_scale = 1.0 / max_diag;
        s_xx *= norm_scale;
        s_yy *= norm_scale;
        s_zz *= norm_scale;
        s_xy *= norm_scale;
        s_xz *= norm_scale;
        s_yz *= norm_scale;

        let sig_x = s_xx.sqrt().clamp(0.12, 1.0);
        let sig_y = s_yy.sqrt().clamp(0.12, 1.0);
        let sig_z = s_zz.sqrt().clamp(0.12, 1.0);

        let r_xy = (s_xy / (sig_x * sig_y)).clamp(-0.92, 0.92);
        let r_xz = (s_xz / (sig_x * sig_z)).clamp(-0.92, 0.92);
        let r_yz = (s_yz / (sig_y * sig_z)).clamp(-0.92, 0.92);

        Self {
            sigma_xyz_unorm8: [
                (sig_x * 255.0).round() as u8,
                (sig_y * 255.0).round() as u8,
                (sig_z * 255.0).round() as u8,
            ],
            corr_xy_xz_yz_snorm8: [
                (r_xy * 127.0).round() as i8,
                (r_xz * 127.0).round() as i8,
                (r_yz * 127.0).round() as i8,
            ],
        }
    }

    /// Evaluates exact SGGX directional projected area `sigma(omega) = sqrt(omega^T S omega)` in `(0, 1]`.
    pub fn projected_area(self, omega: Vec3) -> f32 {
        let w = omega.normalize_or_zero();
        if w.length_squared() < 1e-6 {
            return 0.5;
        }
        let sx = (self.sigma_xyz_unorm8[0] as f32 / 255.0).max(0.05);
        let sy = (self.sigma_xyz_unorm8[1] as f32 / 255.0).max(0.05);
        let sz = (self.sigma_xyz_unorm8[2] as f32 / 255.0).max(0.05);
        let r_xy = (self.corr_xy_xz_yz_snorm8[0] as f32 / 127.0).clamp(-0.95, 0.95);
        let r_xz = (self.corr_xy_xz_yz_snorm8[1] as f32 / 127.0).clamp(-0.95, 0.95);
        let r_yz = (self.corr_xy_xz_yz_snorm8[2] as f32 / 127.0).clamp(-0.95, 0.95);

        let s_xx = sx * sx;
        let s_yy = sy * sy;
        let s_zz = sz * sz;
        let s_xy = r_xy * sx * sy;
        let s_xz = r_xz * sx * sz;
        let s_yz = r_yz * sy * sz;

        let quad = w.x * w.x * s_xx
            + w.y * w.y * s_yy
            + w.z * w.z * s_zz
            + 2.0 * (w.x * w.y * s_xy + w.x * w.z * s_xz + w.y * w.z * s_yz);
        quad.max(1e-4).sqrt()
    }

    /// Packs `SggxMicroflake6B` + `cone_ao` (`0..=255`) + `subsurface_transmittance` (`0..=255`)
    /// into two `u32` GPU words (`8` bytes total).
    #[inline]
    pub fn pack_gpu_words(self, cone_ao_u8: u8, subsurface_u8: u8) -> [u32; 2] {
        let w0 = (self.sigma_xyz_unorm8[0] as u32)
            | ((self.sigma_xyz_unorm8[1] as u32) << 8)
            | ((self.sigma_xyz_unorm8[2] as u32) << 16)
            | ((cone_ao_u8 as u32) << 24);
        let w1 = ((self.corr_xy_xz_yz_snorm8[0] as u8) as u32)
            | (((self.corr_xy_xz_yz_snorm8[1] as u8) as u32) << 8)
            | (((self.corr_xy_xz_yz_snorm8[2] as u8) as u32) << 16)
            | ((subsurface_u8 as u32) << 24);
        [w0, w1]
    }
}

/// 64-byte GPU-ready `4x4x4` (`u64` 64-bit occupancy bitmask) Sparse Voxel Brick inside a
/// [`VoxelNaniteClusterDag`] (`TDD-005` v2.1).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SparseVoxelBrick4x4x4 {
    /// `[center_x, center_y, center_z, half_extent_m]` in local tree space (`[-half..+half]^3` cube).
    pub local_center_ext: [f32; 4],
    /// `64`-bit occupancy mask `[lo_u32, hi_u32]` where bit `(z * 16) + (y * 4) + x` (`x,y,z in 0..4`)
    /// marks occupied botanical sub-voxels (`!= 0`).
    pub occupancy_u64_lo_hi: [u32; 2],
    /// Packed `SggxMicroflake6B` + `cone_ao_u8` + `subsurface_u8` (`SggxMicroflake6B::pack_gpu_words`).
    pub sggx_and_optics: [u32; 2],
    /// Packed `unorm8x4` sunlit upper-crown foliage albedo (`RGBA8`).
    pub albedo_sunlit_rgba8: u32,
    /// Packed `unorm8x4` deep-canopy interior shadow albedo (`RGBA8`).
    pub albedo_shaded_rgba8: u32,
    /// Principal SGGX canopy orientation & phase metadata `[oct_frame_xy, assembly_seed_flags]`.
    pub principal_frame_meta: [u32; 2],
    /// `[self_error_m, parent_error_m, wind_stiffness, dag_level_f32]` (`self_error_m < parent_error_m`).
    pub errors_wind_level: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SparseVoxelBrick4x4x4>() == 64);

impl SparseVoxelBrick4x4x4 {
    #[inline]
    pub const fn occupancy_u64(&self) -> u64 {
        (self.occupancy_u64_lo_hi[0] as u64) | ((self.occupancy_u64_lo_hi[1] as u64) << 32)
    }

    #[inline]
    pub const fn voxel_bit(x: u32, y: u32, z: u32) -> u64 {
        1u64 << ((z & 3) * 16 + (y & 3) * 4 + (x & 3))
    }

    #[inline]
    pub fn occupied_count(&self) -> u32 {
        self.occupancy_u64().count_ones()
    }
}

/// Result of tracing a ray through a [`SparseVoxelBrick4x4x4`] via branchless `u64` Amanatides-Woo DDA.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BrickDdaHit {
    pub t_hit: f32,
    pub cell_xyz: [u32; 3],
    pub face_normal_local: Vec3,
    pub steps_taken: u32,
}

/// Reference branchless `4x4x4` `u64`-bitmask Amanatides-Woo DDA (`<= 10` integer steps, `0` 3D textures!).
///
/// Mirrors the exact algorithm executed in `sag-render`'s `VNANITE_BRICK_WGSL` shader so unit tests
/// can validate sub-voxel hit coordinates, step counts, and empty-brick / miss behavior.
pub fn trace_brick_u64_dda(
    brick: &SparseVoxelBrick4x4x4,
    ray_origin_local: Vec3,
    ray_dir_local: Vec3,
) -> Option<BrickDdaHit> {
    let mask = brick.occupancy_u64();
    if mask == 0 {
        return None;
    }
    let half = brick.local_center_ext[3].max(1e-4);
    let center = Vec3::new(
        brick.local_center_ext[0],
        brick.local_center_ext[1],
        brick.local_center_ext[2],
    );
    let bmin = center - Vec3::splat(half);
    let bmax = center + Vec3::splat(half);

    let dir = Vec3::new(
        if ray_dir_local.x.abs() < 1e-6 {
            1e-6_f32.copysign(ray_dir_local.x)
        } else {
            ray_dir_local.x
        },
        if ray_dir_local.y.abs() < 1e-6 {
            1e-6_f32.copysign(ray_dir_local.y)
        } else {
            ray_dir_local.y
        },
        if ray_dir_local.z.abs() < 1e-6 {
            1e-6_f32.copysign(ray_dir_local.z)
        } else {
            ray_dir_local.z
        },
    );
    let inv_dir = Vec3::ONE / dir;
    let t0s = (bmin - ray_origin_local) * inv_dir;
    let t1s = (bmax - ray_origin_local) * inv_dir;
    let tsmaller = t0s.min(t1s);
    let tbigger = t0s.max(t1s);
    let t_enter = tsmaller.x.max(tsmaller.y).max(tsmaller.z).max(0.0);
    let t_exit = tbigger.x.min(tbigger.y).min(tbigger.z);
    if t_enter > t_exit {
        return None;
    }

    let voxel_size = (half * 2.0) * 0.25;
    let inv_voxel = 1.0 / voxel_size;
    let p_start = (ray_origin_local + dir * (t_enter + 1e-4 * half) - bmin) * inv_voxel;

    let mut cell = [
        p_start.x.floor().clamp(0.0, 3.0) as i32,
        p_start.y.floor().clamp(0.0, 3.0) as i32,
        p_start.z.floor().clamp(0.0, 3.0) as i32,
    ];
    let step = [
        if dir.x >= 0.0 { 1i32 } else { -1i32 },
        if dir.y >= 0.0 { 1i32 } else { -1i32 },
        if dir.z >= 0.0 { 1i32 } else { -1i32 },
    ];
    let next_boundary = Vec3::new(
        bmin.x + ((cell[0] + if dir.x >= 0.0 { 1 } else { 0 }) as f32) * voxel_size,
        bmin.y + ((cell[1] + if dir.y >= 0.0 { 1 } else { 0 }) as f32) * voxel_size,
        bmin.z + ((cell[2] + if dir.z >= 0.0 { 1 } else { 0 }) as f32) * voxel_size,
    );
    let mut t_max = (next_boundary - ray_origin_local) * inv_dir;
    let t_delta = (Vec3::splat(voxel_size) * inv_dir).abs();

    // Entry face normal from box slab intersection
    let mut last_normal = if t_enter == tsmaller.x {
        Vec3::new(-dir.x.signum(), 0.0, 0.0)
    } else if t_enter == tsmaller.y {
        Vec3::new(0.0, -dir.y.signum(), 0.0)
    } else {
        Vec3::new(0.0, 0.0, -dir.z.signum())
    };
    let mut t_curr = t_enter;

    // A ray crossing a 4x4x4 grid visits at most 4 + 4 + 4 - 2 = 10 cells!
    for step_idx in 0..10u32 {
        let bit = SparseVoxelBrick4x4x4::voxel_bit(cell[0] as u32, cell[1] as u32, cell[2] as u32);
        if (mask & bit) != 0 {
            return Some(BrickDdaHit {
                t_hit: t_curr,
                cell_xyz: [cell[0] as u32, cell[1] as u32, cell[2] as u32],
                face_normal_local: last_normal,
                steps_taken: step_idx + 1,
            });
        }
        if t_max.x < t_max.y && t_max.x < t_max.z {
            t_curr = t_max.x;
            t_max.x += t_delta.x;
            cell[0] += step[0];
            last_normal = Vec3::new(-step[0] as f32, 0.0, 0.0);
        } else if t_max.y < t_max.z {
            t_curr = t_max.y;
            t_max.y += t_delta.y;
            cell[1] += step[1];
            last_normal = Vec3::new(0.0, -step[1] as f32, 0.0);
        } else {
            t_curr = t_max.z;
            t_max.z += t_delta.z;
            cell[2] += step[2];
            last_normal = Vec3::new(0.0, 0.0, -step[2] as f32);
        }
        if (cell[0] | cell[1] | cell[2]) < 0 || cell[0] > 3 || cell[1] > 3 || cell[2] > 3 {
            break;
        }
    }
    None
}

/// Botanical tree species preset for procedural Crown Sub-Assembly + Voxel-Nanite Cluster-DAG synthesis.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BotanicalTreePreset {
    /// Kovir / Witcher-4-style tall Alpine Conifer (fluted trunk, tiered bough whorls, upward needle fans).
    AlpineSpruce,
    /// Sub-alpine Scots Pine (exposed lower trunk, umbrella upper crown sub-assemblies).
    HighlandPine,
    /// Dense Broadleaf Forest Oak (forked limbs + sunlit layered leaf-cluster domes).
    BroadleafOak,
    /// Slender White-Bark Silver Birch (chalk-white trunk + airy golden-lime crown).
    SilverBirch,
}

/// Reusable botanical Crown Sub-Assembly (e.g., a branch whorl or leaf dome) instanced in tree space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrownSubAssembly {
    pub name: String,
    pub local_origin: Vec3,
    pub local_rotation: Quat,
    pub local_scale: f32,
    pub wind_stiffness: f32,
    pub fine_brick_range: [u32; 2],
}

/// Active LOD representation selected by [`VoxelNaniteClusterDag::evaluate_band_cut`] at a given distance.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SelectedFoliageBand {
    /// Band 0 (`0 .. near_mesh_end_m`): Crisp opaque `meshopt` triangle `LOD0` or `LOD1`.
    HeroOpaqueMesh { lod_index: u8 },
    /// Band 1a (`transition_start_m .. coarse_brick_start_m`): Fine Crown Sub-Assembly `4x4x4` `u64` bricks.
    FineCrownBricks,
    /// Band 1b (`coarse_brick_start_m .. horizon_hlod_start_m`): Coarse merged `4x4x4` `u64` macro-bricks.
    CoarseMacroBricks,
    /// Band 2 (`> horizon_hlod_start_m`): `256m` `WorldCell` Horizon HLOD proxy.
    HorizonCellHlod,
}

/// Complete cooked Voxel-Nanite Botanical Asset pairing Band-0 opaque `CookedMesh` (`LOD0..LOD3`)
/// with a monotonic-error `4x4x4` `u64`-bitmask Cluster-DAG (`fine_bricks` + `coarse_bricks`).
#[derive(Clone, Debug, PartialEq)]
pub struct VoxelNaniteClusterDag {
    pub asset_id: AssetId,
    pub name: String,
    pub bounds: Aabb,
    pub hero_mesh: MeshData,
    pub cooked_hero_mesh: CookedMesh,
    pub crown_assemblies: Vec<CrownSubAssembly>,
    /// Level-1 fine `4x4x4` `u64` bricks (`self_error_m < parent_error_m`).
    pub fine_bricks: Vec<SparseVoxelBrick4x4x4>,
    /// Level-2 coarse merged `4x4x4` `u64` macro-bricks (`self_error_m == fine.parent_error_m`).
    pub coarse_bricks: Vec<SparseVoxelBrick4x4x4>,
}

impl VoxelNaniteClusterDag {
    /// Evaluates the deterministic 4-Band distance + monotonic SSE DAG cut (`0` cracks, `0` pop-in).
    ///
    /// `ign_dither_01` in `[0.0, 1.0)` drives complementary screen-door crossfading across
    /// `[cfg.transition_start_m .. cfg.near_mesh_end_m]`.
    pub fn evaluate_band_cut(
        &self,
        distance_m: f32,
        viewport_height_px: f32,
        fov_y_rad: f32,
        ign_dither_01: f32,
        cfg: &VoxelDistanceConfig,
    ) -> SelectedFoliageBand {
        let c = cfg.sanitized();
        let d = distance_m.max(0.01);
        if d >= c.horizon_hlod_start_m {
            return SelectedFoliageBand::HorizonCellHlod;
        }

        // Project Level-1 fine brick geometric error (meters) into screen pixels:
        let fine_err_m = self
            .fine_bricks
            .first()
            .map(|b| b.errors_wind_level[0])
            .unwrap_or(0.06);
        let coarse_err_m = self
            .coarse_bricks
            .first()
            .map(|b| b.errors_wind_level[0])
            .unwrap_or(0.24);
        let proj_scale = (viewport_height_px.max(64.0) * 0.5) / (fov_y_rad.clamp(0.2, 2.8) * 0.5).tan();
        let fine_err_px = (fine_err_m * proj_scale) / d;
        let coarse_err_px = (coarse_err_m * proj_scale) / d;

        if d < c.transition_start_m && fine_err_px > c.sse_threshold_px * 0.5 {
            let lod_index = if d < c.transition_start_m * 0.45 { 0 } else { 1 };
            return SelectedFoliageBand::HeroOpaqueMesh { lod_index };
        }

        if d < c.near_mesh_end_m {
            let t = ((d - c.transition_start_m) / (c.near_mesh_end_m - c.transition_start_m))
                .clamp(0.0, 1.0);
            if ign_dither_01.clamp(0.0, 0.9999) >= t {
                return SelectedFoliageBand::HeroOpaqueMesh { lod_index: 1 };
            }
        }

        if d >= c.coarse_brick_start_m || coarse_err_px <= c.sse_threshold_px {
            SelectedFoliageBand::CoarseMacroBricks
        } else {
            SelectedFoliageBand::FineCrownBricks
        }
    }
}

#[inline]
fn pack_rgba8(rgba: [f32; 4]) -> u32 {
    let r = (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    let a = (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u32;
    r | (g << 8) | (b << 16) | (a << 24)
}

#[inline]
fn det_rand01(seed: u64, salt: u64) -> f32 {
    let mut x = seed.wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as u32 as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn lerp_rgba(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let s = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * s,
        a[1] + (b[1] - a[1]) * s,
        a[2] + (b[2] - a[2]) * s,
        1.0,
    ]
}

/// Appends a multi-station curved, root-flared botanical trunk or limb with smooth circumferential normals.
fn push_curved_limb_stations(
    verts: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    stations: &[(Vec3, f32, [f32; 4], f32)], // (center, radius, color, root_flute_amp)
    sides: u32,
) {
    if stations.len() < 2 || sides < 3 {
        return;
    }
    let ring_stride = sides + 1;
    let base_vtx = verts.len() as u32;
    let mut v_coord = 0.0f32;

    for (si, &(center, r, col, flute_amp)) in stations.iter().enumerate() {
        if si > 0 {
            v_coord += (center - stations[si - 1].0).length() * 0.65;
        }
        let axis = if si == 0 {
            (stations[1].0 - center).normalize_or_zero()
        } else if si + 1 == stations.len() {
            (center - stations[si - 1].0).normalize_or_zero()
        } else {
            (stations[si + 1].0 - stations[si - 1].0).normalize_or_zero()
        };
        let up_axis = if axis.length_squared() > 0.25 {
            axis
        } else {
            Vec3::Y
        };
        let ref_v = if up_axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let tangent = up_axis.cross(ref_v).normalize_or_zero();
        let bitangent = up_axis.cross(tangent).normalize_or_zero();

        for s in 0..=sides {
            let u = s as f32 / sides as f32;
            let ang = u * std::f32::consts::TAU;
            let (sin_a, cos_a) = ang.sin_cos();
            let radial = tangent * cos_a + bitangent * sin_a;
            let flute = 1.0 + flute_amp * (ang * 5.0).cos();
            let flute_deriv = -5.0 * flute_amp * (ang * 5.0).sin();
            let tang_dir = -tangent * sin_a + bitangent * cos_a;
            let n = (radial + tang_dir * (flute_deriv * 0.22) + up_axis * 0.08).normalize_or_zero();
            let crevice_ao = (1.0 - flute_amp.max(0.0) * (0.5 - 0.5 * (ang * 5.0).cos()) * 0.45)
                .clamp(0.55, 1.05);
            verts.push(ProxyVertex {
                position: (center + radial * (r * flute)).to_array(),
                normal: n.to_array(),
                uv: [u * 2.0, v_coord],
                color: [
                    (col[0] * crevice_ao).clamp(0.0, 1.0),
                    (col[1] * crevice_ao).clamp(0.0, 1.0),
                    (col[2] * crevice_ao).clamp(0.0, 1.0),
                    0.0,
                ],
            });
        }
    }

    for si in 0..(stations.len() as u32 - 1) {
        let r0 = base_vtx + si * ring_stride;
        let r1 = r0 + ring_stride;
        for s in 0..sides {
            indices.extend_from_slice(&[r0 + s, r1 + s, r0 + s + 1, r0 + s + 1, r1 + s, r1 + s + 1]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_tapered_limb(
    verts: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    p0: Vec3,
    p1: Vec3,
    r0: f32,
    r1: f32,
    sides: u32,
    color: [f32; 4],
) {
    let mid = p0.lerp(p1, 0.5) + Vec3::new(0.0, -(p1 - p0).length() * 0.045, 0.0);
    let col_base = [color[0] * 0.78, color[1] * 0.78, color[2] * 0.78, 1.0];
    push_curved_limb_stations(
        verts,
        indices,
        &[
            (p0, r0, col_base, 0.0),
            (mid, (r0 + r1) * 0.52, color, 0.0),
            (p1, r1, color, 0.0),
        ],
        sides,
    );
}

/// Appends a single 3D V-ribbed botanical needle/leaf spray blade (`6` opaque triangles:
/// `4` arched upper frond triangles + `2` dark-AO underside closure triangles, smooth crown normals).
#[allow(clippy::too_many_arguments)]
fn push_arched_botanical_frond(
    verts: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    origin: Vec3,
    fwd: Vec3,
    right: Vec3,
    up: Vec3,
    length: f32,
    half_width: f32,
    arch_droop: f32,
    crown_center: Vec3,
    inner_col: [f32; 4],
    mid_col: [f32; 4],
    tip_col: [f32; 4],
) {
    let p_base = origin;
    let p_spine = origin + fwd * (length * 0.48) + up * (length * 0.11);
    let p_ml = origin + fwd * (length * 0.42) - right * half_width + up * (length * 0.02);
    let p_mr = origin + fwd * (length * 0.42) + right * half_width + up * (length * 0.02);
    let p_tl = origin + fwd * (length * 0.80) - right * (half_width * 0.68) - up * (length * arch_droop * 0.55);
    let p_tr = origin + fwd * (length * 0.80) + right * (half_width * 0.68) - up * (length * arch_droop * 0.55);
    let p_tip = origin + fwd * length - up * (length * arch_droop);
    let p_under = origin + fwd * (length * 0.50) - up * (length * 0.065);

    let smooth_n = |pt: Vec3, local_bias: Vec3| -> [f32; 3] {
        let crown_rad = (pt - crown_center + Vec3::new(0.0, length * 0.6, 0.0)).normalize_or_zero();
        let blended = (crown_rad * 0.64 + local_bias * 0.36).normalize_or_zero();
        if blended.length_squared() > 0.25 {
            blended.to_array()
        } else {
            up.to_array()
        }
    };

    let under_col = [
        inner_col[0] * 0.68,
        inner_col[1] * 0.68,
        inner_col[2] * 0.72,
        0.34,
    ];
    let inner_ao = [inner_col[0], inner_col[1], inner_col[2], 0.42];
    let mid_ao = [mid_col[0], mid_col[1], mid_col[2], 0.72];
    let spine_c = lerp_rgba(mid_col, tip_col, 0.45);
    let spine_ao = [spine_c[0], spine_c[1], spine_c[2], 0.84];
    let tip_ao = [tip_col[0], tip_col[1], tip_col[2], 0.98];
    let b = verts.len() as u32;
    verts.extend_from_slice(&[
        ProxyVertex {
            position: p_base.to_array(),
            normal: smooth_n(p_base, (up * 0.85 - fwd * 0.15).normalize_or_zero()),
            uv: [0.5, 0.0],
            color: inner_ao,
        }, // 0
        ProxyVertex {
            position: p_ml.to_array(),
            normal: smooth_n(p_ml, (up * 0.75 - right * 0.45).normalize_or_zero()),
            uv: [0.0, 0.42],
            color: mid_ao,
        }, // 1
        ProxyVertex {
            position: p_spine.to_array(),
            normal: smooth_n(p_spine, up),
            uv: [0.5, 0.48],
            color: spine_ao,
        }, // 2
        ProxyVertex {
            position: p_mr.to_array(),
            normal: smooth_n(p_mr, (up * 0.75 + right * 0.45).normalize_or_zero()),
            uv: [1.0, 0.42],
            color: mid_ao,
        }, // 3
        ProxyVertex {
            position: p_tl.to_array(),
            normal: smooth_n(p_tl, (up * 0.65 + fwd * 0.35 - right * 0.45).normalize_or_zero()),
            uv: [0.12, 0.82],
            color: tip_ao,
        }, // 4
        ProxyVertex {
            position: p_tr.to_array(),
            normal: smooth_n(p_tr, (up * 0.65 + fwd * 0.35 + right * 0.45).normalize_or_zero()),
            uv: [0.88, 0.82],
            color: tip_ao,
        }, // 5
        ProxyVertex {
            position: p_tip.to_array(),
            normal: smooth_n(p_tip, (fwd * 0.65 + up * 0.55).normalize_or_zero()),
            uv: [0.5, 1.0],
            color: tip_ao,
        }, // 6
        ProxyVertex {
            position: p_under.to_array(),
            normal: ((-up * 0.45 + (p_under - crown_center).normalize_or_zero() * 0.55)
                .normalize_or_zero())
            .to_array(),
            uv: [0.5, 0.5],
            color: under_col,
        }, // 7
    ]);

    // Upper sunlit arched needle/leaf surface (CCW seen from +up) + underside shadow surface (CCW seen from -up)
    indices.extend_from_slice(&[
        b,     b + 2, b + 1,
        b,     b + 3, b + 2,
        b + 1, b + 2, b + 4,
        b + 2, b + 5, b + 4,
        b + 2, b + 3, b + 5,
        b + 4, b + 5, b + 6,
        b,     b + 1, b + 7,
        b,     b + 7, b + 3,
        b + 7, b + 1, b + 6,
        b + 7, b + 6, b + 3,
    ]);
}

/// Appends a cascading Kovir conifer bough fan (feathered lateral needle sprays + drooping skirt fronds).
#[allow(clippy::too_many_arguments)]
fn push_conifer_bough_spray(
    verts: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    origin: Vec3,
    bough_dir: Vec3,
    length: f32,
    width: f32,
    droop: f32,
    crown_center: Vec3,
    sunlit_col: [f32; 4],
    shaded_col: [f32; 4],
    seed: u64,
) {
    let fwd0 = bough_dir.normalize_or_zero();
    if fwd0.length_squared() < 0.25 {
        return;
    }
    let right0 = fwd0.cross(Vec3::Y).normalize_or_zero();
    let right = if right0.length_squared() > 0.25 {
        right0
    } else {
        Vec3::X
    };
    let up = right.cross(fwd0).normalize_or_zero();
    let mid_col = lerp_rgba(shaded_col, sunlit_col, 0.58);
    let inner_col = lerp_rgba(shaded_col, sunlit_col, 0.16);

    // Feathered lateral + leading + drooping skirt needle fans (`5` 3D fronds = `50` tris per bough spray)
    let fan_specs: [(f32, f32, f32, f32, f32); 5] = [
        (0.08, -0.68, 0.08, 0.72, 0.52),
        (0.08, 0.68, 0.08, 0.72, 0.52),
        (0.32, -0.36, -0.14, 0.76, 0.48),
        (0.32, 0.36, -0.14, 0.76, 0.48),
        (0.44, 0.0, 0.05, 0.82, 0.44),
    ];
    for (fi, &(along, yaw_off, pitch_off, len_s, wid_s)) in fan_specs.iter().enumerate() {
        let jit = (det_rand01(seed, fi as u64 + 11) - 0.5) * 0.14;
        let q = Quat::from_axis_angle(up, yaw_off + jit)
            * Quat::from_axis_angle(right, pitch_off);
        let f_dir = (q * fwd0).normalize_or_zero();
        let r_dir = (q * right).normalize_or_zero();
        let u_dir = r_dir.cross(f_dir).normalize_or_zero();
        let start = origin + fwd0 * (length * along) - up * (along * along * droop * length * 0.35);
        let shade_t = (0.35 + along * 0.95).clamp(0.0, 1.0);
        push_arched_botanical_frond(
            verts,
            indices,
            start,
            f_dir,
            r_dir,
            u_dir,
            length * len_s,
            width * wid_s,
            droop,
            crown_center,
            inner_col,
            lerp_rgba(shaded_col, mid_col, shade_t),
            lerp_rgba(mid_col, sunlit_col, shade_t),
        );
    }
}

/// Appends an organic ruffled phylotactic leaf-spray cluster dome (`0` flat octahedron facets!).
#[allow(clippy::too_many_arguments)]
fn push_foliage_cluster_geometry(
    verts: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    radii: Vec3,
    rot: Quat,
    sunlit_color: [f32; 4],
    shaded_color: [f32; 4],
) {
    let spray_count = 11u32;
    let golden_angle = 2.399_963_1_f32;
    for i in 0..spray_count {
        let frac = (i as f32 + 0.5) / (spray_count as f32);
        // Phylotactic spiral from drooping lower skirt (`elev = -0.28`) to sunlit crown apex (`elev = +1.22`)
        let elev = -0.28 + frac * 1.50;
        let yaw = (i as f32) * golden_angle;
        let (sy, cy) = yaw.sin_cos();
        let (se, ce) = elev.sin_cos();
        let local_dir = Vec3::new(cy * ce, se, sy * ce).normalize_or_zero();
        let world_dir = (rot * local_dir).normalize_or_zero();

        let ref_up = if world_dir.y.abs() < 0.92 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let right = world_dir.cross(ref_up).normalize_or_zero();
        let up_s = right.cross(world_dir).normalize_or_zero();

        let anchor = center
            + rot
                * Vec3::new(
                    local_dir.x * radii.x * 0.28,
                    local_dir.y * radii.y * 0.28,
                    local_dir.z * radii.z * 0.28,
                );
        let reach = (Vec3::new(
            local_dir.x * radii.x,
            local_dir.y * radii.y,
            local_dir.z * radii.z,
        ))
        .length()
        .max(0.18);
        let height_lit = ((local_dir.y + 0.45) / 1.45).clamp(0.0, 1.0);
        let inner_c = lerp_rgba(shaded_color, sunlit_color, 0.12 * height_lit);
        let mid_c = lerp_rgba(shaded_color, sunlit_color, 0.35 + 0.40 * height_lit);
        let tip_c = lerp_rgba(shaded_color, sunlit_color, 0.58 + 0.42 * height_lit);

        push_arched_botanical_frond(
            verts,
            indices,
            anchor,
            world_dir,
            right,
            up_s,
            reach * 0.88,
            reach * 0.54,
            0.26,
            center,
            inner_c,
            mid_c,
            tip_c,
        );
    }
}

/// Cooks any arbitrary 3D [`MeshData`] into a monotonic-error [`VoxelNaniteClusterDag`] by
/// partitioning its bounding volume into `4x4x4` `u64`-bitmask bricks, fitting per-brick SGGX
/// symmetric microflake matrices from triangle normals, baking radial/vertical canopy cone-AO,
/// and aggregating Level-2 coarse macro-bricks (`self_error_m == fine.parent_error_m`).
pub fn cook_mesh_to_voxel_nanite_dag(
    name: impl Into<String>,
    mesh: MeshData,
    mut crown_assemblies: Vec<CrownSubAssembly>,
    sunlit_tint: [f32; 4],
    shaded_tint: [f32; 4],
    fine_grid_div: u32,
) -> Result<VoxelNaniteClusterDag, AssetError> {
    let name_str = name.into();
    let cooked_hero_mesh = cook_mesh_data(&mesh)?;
    let bounds = mesh.bounds;
    let bmin = Vec3::from(bounds.min);
    let bmax = Vec3::from(bounds.max);
    let span = (bmax - bmin).max(Vec3::splat(0.25));
    let max_span = span.x.max(span.y).max(span.z);
    let tree_center = (bmin + bmax) * 0.5;

    // Partition local cube into `div x div x div` candidate `4x4x4` bricks
    let div = fine_grid_div.clamp(2, 8);
    let brick_size = max_span / (div as f32);
    let brick_half = brick_size * 0.5;
    let micro_voxel_size = brick_size * 0.25;
    let cube_origin = tree_center - Vec3::splat(max_span * 0.5);

    let fine_self_err = micro_voxel_size * 0.65;
    let fine_parent_err = micro_voxel_size * 2.20;
    let coarse_parent_err = max_span * 0.75;

    #[derive(Default)]
    struct BrickAccum {
        mask: u64,
        normals_areas: Vec<(Vec3, f32)>,
        fol_color_sum: [f32; 3],
        fol_color_w: f32,
        bark_color_sum: [f32; 3],
        bark_color_w: f32,
        foliage_w: f32,
        bark_w: f32,
    }

    let total_bricks = (div * div * div) as usize;
    let mut accums: Vec<BrickAccum> = (0..total_bricks).map(|_| BrickAccum::default()).collect();

    // Voxelize triangles (vertices + centroids + edge midpoints + interior barycentric samples)
    // so thin branches and dense needle fans produce crisp organic `u64` bitmasks with zero holes!
    for tri in mesh.indices.as_chunks::<3>().0 {
        let (Some(v0), Some(v1), Some(v2)) = (
            mesh.vertices.get(tri[0] as usize),
            mesh.vertices.get(tri[1] as usize),
            mesh.vertices.get(tri[2] as usize),
        ) else {
            continue;
        };
        let p0 = Vec3::from(v0.position);
        let p1 = Vec3::from(v1.position);
        let p2 = Vec3::from(v2.position);
        let cross = (p1 - p0).cross(p2 - p0);
        let area = (cross.length() * 0.5).max(1e-5);
        let face_n = cross.normalize_or_zero();
        let avg_col = [
            (v0.color[0] + v1.color[0] + v2.color[0]) / 3.0,
            (v0.color[1] + v1.color[1] + v2.color[1]) / 3.0,
            (v0.color[2] + v1.color[2] + v2.color[2]) / 3.0,
        ];
        let avg_a = (v0.color[3] + v1.color[3] + v2.color[3]) / 3.0;
        let is_foliage_tri =
            avg_a > 0.20 || (avg_col[1] > avg_col[0] * 1.12 && avg_col[1] > avg_col[2] * 1.12);

        // Adaptive barycentric sampling proportional to triangle span vs micro_voxel_size
        let edge_max = (p1 - p0)
            .length()
            .max((p2 - p1).length())
            .max((p0 - p2).length());
        let steps = ((edge_max / (micro_voxel_size * 0.60)).ceil() as u32).clamp(1, 8);
        for iu in 0..=steps {
            for iv in 0..=(steps - iu) {
                let u = iu as f32 / steps as f32;
                let v = iv as f32 / steps as f32;
                let w = (1.0 - u - v).max(0.0);
                let mut pt = p0 * w + p1 * u + p2 * v;
                if pt.y > bmin.y + span.y * 0.90
                    && (pt.x - tree_center.x).abs() < micro_voxel_size * 0.55
                    && (pt.z - tree_center.z).abs() < micro_voxel_size * 0.55
                {
                    pt.x = tree_center.x + micro_voxel_size * 0.35;
                    pt.z = tree_center.z + micro_voxel_size * 0.35;
                }
                let rel = (pt - cube_origin) / brick_size;
                let bx = rel.x.floor().clamp(0.0, (div - 1) as f32) as u32;
                let by = rel.y.floor().clamp(0.0, (div - 1) as f32) as u32;
                let bz = rel.z.floor().clamp(0.0, (div - 1) as f32) as u32;

                let sub = (rel - Vec3::new(bx as f32, by as f32, bz as f32)) * 4.0;
                let vx = sub.x.floor().clamp(0.0, 3.0) as u32;
                let vy = sub.y.floor().clamp(0.0, 3.0) as u32;
                let vz = sub.z.floor().clamp(0.0, 3.0) as u32;

                let b_idx = ((bz * div + by) * div + bx) as usize;
                let acc = &mut accums[b_idx];
                acc.mask |= SparseVoxelBrick4x4x4::voxel_bit(vx, vy, vz);
                if iu == 0 && iv == 0 && (is_foliage_tri || acc.normals_areas.is_empty()) {
                    acc.normals_areas.push((face_n, area));
                }
                if is_foliage_tri {
                    acc.fol_color_sum[0] += avg_col[0];
                    acc.fol_color_sum[1] += avg_col[1];
                    acc.fol_color_sum[2] += avg_col[2];
                    acc.fol_color_w += 1.0;
                    acc.foliage_w += area;
                } else {
                    acc.bark_color_sum[0] += avg_col[0];
                    acc.bark_color_sum[1] += avg_col[1];
                    acc.bark_color_sum[2] += avg_col[2];
                    acc.bark_color_w += 1.0;
                    acc.bark_w += area;
                }
            }
        }
    }

    let mut tagged_fine: Vec<(u32, SparseVoxelBrick4x4x4)> = Vec::new();
    for bz in 0..div {
        for by in 0..div {
            for bx in 0..div {
                let b_idx = ((bz * div + by) * div + bx) as usize;
                let acc = &accums[b_idx];
                if acc.mask == 0 {
                    continue;
                }
                let center = cube_origin
                    + Vec3::new(bx as f32 + 0.5, by as f32 + 0.5, bz as f32 + 0.5) * brick_size;
                let sggx = SggxMicroflake6B::fit_from_normals_weighted(&acc.normals_areas);

                // Dominant SGGX principal crown axis encoded in octahedral snorm16x2
                let crown_vec = center - tree_center + Vec3::new(0.0, brick_half * 0.65, 0.0);
                let mut avg_n = Vec3::ZERO;
                for &(n, area) in &acc.normals_areas {
                    let oriented = if crown_vec.dot(n) >= 0.0 { n } else { -n };
                    avg_n += oriented * area;
                }
                let dom_n = if avg_n.length_squared() > 1e-6 {
                    (avg_n.normalize() * 0.62 + crown_vec.normalize_or_zero() * 0.38)
                        .normalize_or_zero()
                } else {
                    crown_vec.normalize_or_zero()
                };
                let oct = crate::cooker::encode_oct_snorm16x2(dom_n);
                let packed_oct = ((oct[0] as u16) as u32) | (((oct[1] as u16) as u32) << 16);

                // Associate brick with its nearest CrownSubAssembly (`u32::MAX` = trunk/apical core)
                let mut best_asm = u32::MAX;
                let mut best_d2 = f32::INFINITY;
                for (ai, asm) in crown_assemblies.iter().enumerate() {
                    let d2 = (center - asm.local_origin).length_squared();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_asm = ai as u32;
                    }
                }

                // Bake rich vertical + radial canopy Cone-AO & subsurface sun transmittance:
                // Deep interior trunk/core gets dark forest occlusion; outer/upper boughs glow in sunlight!
                let height_norm = ((center.y - bmin.y) / span.y.max(0.25)).clamp(0.0, 1.0);
                let radial_xz =
                    Vec2::new(center.x - tree_center.x, center.z - tree_center.z).length()
                        / (span.x.max(span.z) * 0.5).max(0.2);
                let radial_norm = radial_xz.clamp(0.0, 1.0);
                // Only pure exposed lower-trunk bricks (`foliage_w == 0`) use dark wood-core shading!
                let is_wood_core = acc.foliage_w <= 1e-5 && acc.bark_w > 0.0;
                let shell_exposure = (0.52 * radial_norm + 0.48 * height_norm).clamp(0.0, 1.0);
                let cone_ao = if is_wood_core {
                    (0.24 + 0.42 * height_norm).clamp(0.18, 0.72)
                } else {
                    (0.16 + 0.82 * shell_exposure.powf(0.85)).clamp(0.14, 0.98)
                };
                let subsurface = if is_wood_core {
                    0.0
                } else {
                    (0.12 + 0.58 * radial_norm + 0.30 * height_norm).clamp(0.10, 0.98)
                };
                let asm_stiff = crown_assemblies
                    .get(best_asm as usize)
                    .map(|a| a.wind_stiffness);
                let base_stiff = if is_wood_core {
                    (0.05 + 0.28 * height_norm).clamp(0.03, 0.35)
                } else {
                    (0.15 + 0.55 * height_norm + 0.30 * radial_norm).clamp(0.05, 1.0)
                };
                let wind_stiffness = asm_stiff
                    .map(|s| (base_stiff * 0.65 + s * 0.35).clamp(0.05, 1.0))
                    .unwrap_or(base_stiff);

                let (lit_col, shd_col) = if is_wood_core {
                    let br = if acc.bark_color_w > 0.0 {
                        [
                            acc.bark_color_sum[0] / acc.bark_color_w,
                            acc.bark_color_sum[1] / acc.bark_color_w,
                            acc.bark_color_sum[2] / acc.bark_color_w,
                        ]
                    } else {
                        [0.20, 0.14, 0.10]
                    };
                    (
                        [
                            (br[0] * 1.05).clamp(0.0, 1.0),
                            (br[1] * 1.05).clamp(0.0, 1.0),
                            (br[2] * 1.05).clamp(0.0, 1.0),
                            1.0,
                        ],
                        [
                            (br[0] * 0.34).clamp(0.0, 1.0),
                            (br[1] * 0.34).clamp(0.0, 1.0),
                            (br[2] * 0.36).clamp(0.0, 1.0),
                            1.0,
                        ],
                    )
                } else {
                    // Use pure species crown tint with subtle foliar variation (`0` bark pollution -> `0` square brick color seams!)
                    let base_rgb = if acc.fol_color_w > 0.0 {
                        [
                            acc.fol_color_sum[0] / acc.fol_color_w,
                            acc.fol_color_sum[1] / acc.fol_color_w,
                            acc.fol_color_sum[2] / acc.fol_color_w,
                        ]
                    } else {
                        [sunlit_tint[0], sunlit_tint[1], sunlit_tint[2]]
                    };
                    (
                        [
                            (sunlit_tint[0] * 0.82 + base_rgb[0] * 0.24).clamp(0.0, 1.0),
                            (sunlit_tint[1] * 0.82 + base_rgb[1] * 0.24).clamp(0.0, 1.0),
                            (sunlit_tint[2] * 0.82 + base_rgb[2] * 0.24).clamp(0.0, 1.0),
                            1.0,
                        ],
                        [
                            (shaded_tint[0] * 0.88 + base_rgb[0] * 0.08).clamp(0.0, 1.0),
                            (shaded_tint[1] * 0.88 + base_rgb[1] * 0.08).clamp(0.0, 1.0),
                            (shaded_tint[2] * 0.88 + base_rgb[2] * 0.08).clamp(0.0, 1.0),
                            1.0,
                        ],
                    )
                };

                let asm_tag = if best_asm == u32::MAX {
                    0xFFFF
                } else {
                    best_asm & 0xFFFF
                };
                let wood_flag = if is_wood_core { 0x8000u32 } else { 0u32 };
                tagged_fine.push((
                    best_asm,
                    SparseVoxelBrick4x4x4 {
                        local_center_ext: [center.x, center.y, center.z, brick_half],
                        occupancy_u64_lo_hi: [acc.mask as u32, (acc.mask >> 32) as u32],
                        sggx_and_optics: sggx.pack_gpu_words(
                            (cone_ao * 255.0).round() as u8,
                            (subsurface * 255.0).round() as u8,
                        ),
                        albedo_sunlit_rgba8: pack_rgba8(lit_col),
                        albedo_shaded_rgba8: pack_rgba8(shd_col),
                        principal_frame_meta: [
                            packed_oct,
                            (asm_tag << 16) | wood_flag | (acc.mask.count_ones() & 0x7FFF),
                        ],
                        errors_wind_level: [fine_self_err, fine_parent_err, wind_stiffness, 1.0],
                    },
                ));
            }
        }
    }

    // Group fine bricks contiguously by CrownSubAssembly so every sub-assembly records an exact `[start, count]` slice!
    tagged_fine.sort_by_key(|(asm_id, _)| *asm_id);
    for asm in &mut crown_assemblies {
        asm.fine_brick_range = [0, 0];
    }
    let mut fine_bricks = Vec::with_capacity(tagged_fine.len());
    for (idx, (asm_id, brick)) in tagged_fine.into_iter().enumerate() {
        if let Some(asm) = crown_assemblies.get_mut(asm_id as usize) {
            if asm.fine_brick_range[1] == 0 {
                asm.fine_brick_range = [idx as u32, 1];
            } else {
                asm.fine_brick_range[1] += 1;
            }
        }
        fine_bricks.push(brick);
    }

    // Build Level-2 Coarse Macro-Bricks (`2x2x2` macro-octree -> `8x8x8` global `u64` voxels across tree)
    // with STRICTLY MONOTONIC error: `coarse.self_error_m == fine_parent_err < coarse_parent_err`!
    let coarse_div = if div >= 2 { 2u32 } else { 1u32 };
    let coarse_origin = tree_center - Vec3::splat(max_span * 0.5);
    let coarse_brick_size = max_span / (coarse_div as f32);
    let coarse_half = coarse_brick_size * 0.5;
    let coarse_vox_size = coarse_brick_size * 0.25;
    let mut coarse_bricks = Vec::new();

    for cz in 0..coarse_div {
        for cy in 0..coarse_div {
            for cx in 0..coarse_div {
                let mut macro_mask = 0u64;
                let mut merged_normals = Vec::new();
                let mut merged_col = [0.0f32; 3];
                let mut merged_cw = 0.0f32;
                let c_min = coarse_origin + Vec3::new(cx as f32, cy as f32, cz as f32) * coarse_brick_size;
                let c_max = c_min + Vec3::splat(coarse_brick_size);

                for bz in 0..div {
                    for by in 0..div {
                        for bx in 0..div {
                            let child_acc = &accums[((bz * div + by) * div + bx) as usize];
                            if child_acc.mask == 0 {
                                continue;
                            }
                            let fb_min = cube_origin + Vec3::new(bx as f32, by as f32, bz as f32) * brick_size;
                            let fb_max = fb_min + Vec3::splat(brick_size);
                            if fb_max.x <= c_min.x || fb_min.x >= c_max.x
                                || fb_max.y <= c_min.y || fb_min.y >= c_max.y
                                || fb_max.z <= c_min.z || fb_min.z >= c_max.z
                            {
                                continue;
                            }
                            merged_normals.extend_from_slice(&child_acc.normals_areas);
                            merged_col[0] += child_acc.fol_color_sum[0];
                            merged_col[1] += child_acc.fol_color_sum[1];
                            merged_col[2] += child_acc.fol_color_sum[2];
                            merged_cw += child_acc.fol_color_w;

                            for lz in 0..4u32 {
                                for ly in 0..4u32 {
                                    for lx in 0..4u32 {
                                        if (child_acc.mask & SparseVoxelBrick4x4x4::voxel_bit(lx, ly, lz)) == 0 {
                                            continue;
                                        }
                                        let v_pt = fb_min + Vec3::new(lx as f32 + 0.5, ly as f32 + 0.5, lz as f32 + 0.5) * micro_voxel_size;
                                        if v_pt.x >= c_min.x && v_pt.x <= c_max.x
                                            && v_pt.y >= c_min.y && v_pt.y <= c_max.y
                                            && v_pt.z >= c_min.z && v_pt.z <= c_max.z
                                        {
                                            let sub_c = (v_pt - c_min) / coarse_vox_size;
                                            let cvx = sub_c.x.floor().clamp(0.0, 3.0) as u32;
                                            let cvy = sub_c.y.floor().clamp(0.0, 3.0) as u32;
                                            let cvz = sub_c.z.floor().clamp(0.0, 3.0) as u32;
                                            macro_mask |= SparseVoxelBrick4x4x4::voxel_bit(cvx, cvy, cvz);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if macro_mask == 0 {
                    continue;
                }
                let center = coarse_origin
                    + Vec3::new(cx as f32 + 0.5, cy as f32 + 0.5, cz as f32 + 0.5)
                        * coarse_brick_size;
                let sggx = SggxMicroflake6B::fit_from_normals_weighted(&merged_normals);
                let height_norm = ((center.y - bmin.y) / span.y.max(0.25)).clamp(0.0, 1.0);
                let radial_xz =
                    Vec2::new(center.x - tree_center.x, center.z - tree_center.z).length()
                        / (span.x.max(span.z) * 0.5).max(0.2);
                let is_wood_c = false;
                let cone_ao = (0.24 + 0.48 * height_norm + 0.24 * radial_xz.clamp(0.0, 1.0))
                    .clamp(0.18, 0.98);
                let subsurface = if is_wood_c {
                    0.0
                } else {
                    (0.22 + 0.58 * height_norm).clamp(0.15, 0.95)
                };
                let wind_stiffness = (0.18 + 0.62 * height_norm).clamp(0.08, 0.90);

                let dom_coarse =
                    (center - tree_center + Vec3::new(0.0, coarse_half * 0.7, 0.0)).normalize_or_zero();
                let oct_c = crate::cooker::encode_oct_snorm16x2(dom_coarse);
                let packed_oct_c = ((oct_c[0] as u16) as u32) | (((oct_c[1] as u16) as u32) << 16);
                let (c_lit, c_shd) = if is_wood_c && merged_cw > 0.0 {
                    let br = [
                        merged_col[0] / merged_cw,
                        merged_col[1] / merged_cw,
                        merged_col[2] / merged_cw,
                    ];
                    (
                        [br[0], br[1], br[2], 1.0],
                        [br[0] * 0.35, br[1] * 0.35, br[2] * 0.35, 1.0],
                    )
                } else {
                    (sunlit_tint, shaded_tint)
                };
                let wood_flag_c = if is_wood_c { 0x8000u32 } else { 0u32 };

                coarse_bricks.push(SparseVoxelBrick4x4x4 {
                    local_center_ext: [center.x, center.y, center.z, coarse_half],
                    occupancy_u64_lo_hi: [macro_mask as u32, (macro_mask >> 32) as u32],
                    sggx_and_optics: sggx.pack_gpu_words(
                        (cone_ao * 255.0).round() as u8,
                        (subsurface * 255.0).round() as u8,
                    ),
                    albedo_sunlit_rgba8: pack_rgba8(c_lit),
                    albedo_shaded_rgba8: pack_rgba8(c_shd),
                    principal_frame_meta: [packed_oct_c, wood_flag_c | (macro_mask.count_ones() & 0x7FFF)],
                    errors_wind_level: [fine_parent_err, coarse_parent_err, wind_stiffness, 2.0],
                });
            }
        }
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"SAG_VNANITE_DAG_V22");
    hasher.update(&cooked_hero_mesh.asset_id.0.to_le_bytes());
    hasher.update(bytemuck::cast_slice(&fine_bricks));
    hasher.update(bytemuck::cast_slice(&coarse_bricks));
    let digest = hasher.finalize();
    let asset_id = AssetId::from_bytes(digest.as_bytes());

    Ok(VoxelNaniteClusterDag {
        asset_id,
        name: name_str,
        bounds,
        hero_mesh: mesh,
        cooked_hero_mesh,
        crown_assemblies,
        fine_bricks,
        coarse_bricks,
    })
}

/// Synthesizes a rich, zero-alpha-card botanical tree (`AlpineSpruce`, `HighlandPine`, `BroadleafOak`,
/// or `SilverBirch`) with root-flared curved trunks, branching limbs, and multi-tiered botanical bough
/// sprays (`~2,600–4,400` smooth-shaded triangles) cooked into a [`VoxelNaniteClusterDag`].
pub fn cook_botanical_tree_dag(
    preset: BotanicalTreePreset,
    height_m: f32,
    seed: u64,
) -> Result<VoxelNaniteClusterDag, AssetError> {
    let h = if height_m.is_finite() {
        height_m.clamp(2.5, 64.0)
    } else {
        18.0
    };
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let mut assemblies = Vec::new();

    let (name, sunlit_col, shaded_col) = match preset {
        BotanicalTreePreset::AlpineSpruce => (
            format!("alpine_spruce_{seed}"),
            [0.085, 0.235, 0.075, 1.0],
            [0.015, 0.048, 0.024, 1.0],
        ),
        BotanicalTreePreset::HighlandPine => (
            format!("highland_pine_{seed}"),
            [0.115, 0.260, 0.085, 1.0],
            [0.022, 0.062, 0.030, 1.0],
        ),
        BotanicalTreePreset::BroadleafOak => (
            format!("broadleaf_oak_{seed}"),
            [0.145, 0.305, 0.080, 1.0],
            [0.026, 0.072, 0.026, 1.0],
        ),
        BotanicalTreePreset::SilverBirch => (
            format!("silver_birch_{seed}"),
            [0.240, 0.385, 0.095, 1.0],
            [0.048, 0.115, 0.036, 1.0],
        ),
    };

    // Deterministic gentle organic trunk lean / S-curve
    let lean_ang = det_rand01(seed, 1) * std::f32::consts::TAU;
    let lean_mag = match preset {
        BotanicalTreePreset::AlpineSpruce => h * 0.014,
        BotanicalTreePreset::HighlandPine => h * 0.042,
        BotanicalTreePreset::BroadleafOak => h * 0.028,
        BotanicalTreePreset::SilverBirch => h * 0.036,
    };
    let trunk_at = |yf: f32| -> Vec3 {
        let s_wave = (yf * std::f32::consts::PI * 1.35).sin() * lean_mag;
        let sway2 = ((yf * 2.4).cos() - 1.0) * lean_mag * 0.32;
        Vec3::new(
            lean_ang.cos() * s_wave - lean_ang.sin() * sway2,
            h * yf,
            lean_ang.sin() * s_wave + lean_ang.cos() * sway2,
        )
    };

    let trunk_r = match preset {
        BotanicalTreePreset::AlpineSpruce => h * 0.029,
        BotanicalTreePreset::HighlandPine => h * 0.031,
        BotanicalTreePreset::BroadleafOak => h * 0.046,
        BotanicalTreePreset::SilverBirch => h * 0.021,
    };

    // Build multi-station root-flared curved trunk with species-authentic bark tones!
    match preset {
        BotanicalTreePreset::AlpineSpruce => {
            let moss_root = [0.11, 0.15, 0.08, 1.0];
            let bark_dark = [0.16, 0.11, 0.08, 1.0];
            let bark_up = [0.22, 0.15, 0.11, 1.0];
            push_curved_limb_stations(
                &mut verts,
                &mut indices,
                &[
                    (trunk_at(0.0), trunk_r * 1.62, moss_root, 0.24),
                    (trunk_at(0.06), trunk_r * 1.12, bark_dark, 0.10),
                    (trunk_at(0.22), trunk_r * 0.88, bark_dark, 0.03),
                    (trunk_at(0.48), trunk_r * 0.62, bark_up, 0.0),
                    (trunk_at(0.74), trunk_r * 0.34, bark_up, 0.0),
                    (trunk_at(0.97), trunk_r * 0.08, bark_up, 0.0),
                ],
                8,
            );
        }
        BotanicalTreePreset::HighlandPine => {
            let root_bark = [0.11, 0.08, 0.055, 0.0];
            let mid_bark = [0.16, 0.10, 0.068, 0.0];
            let scots_ochre = [0.27, 0.15, 0.09, 0.0];
            push_curved_limb_stations(
                &mut verts,
                &mut indices,
                &[
                    (trunk_at(0.0), trunk_r * 1.62, root_bark, 0.24),
                    (trunk_at(0.08), trunk_r * 1.12, root_bark, 0.10),
                    (trunk_at(0.32), trunk_r * 0.88, mid_bark, 0.04),
                    (trunk_at(0.58), trunk_r * 0.66, mid_bark, 0.0),
                    (trunk_at(0.78), trunk_r * 0.38, scots_ochre, 0.0),
                    (trunk_at(0.91), trunk_r * 0.14, scots_ochre, 0.0),
                ],
                8,
            );
        }
        BotanicalTreePreset::BroadleafOak => {
            let mossy_buttress = [0.13, 0.18, 0.10, 1.0];
            let gnarled_bark = [0.20, 0.15, 0.11, 1.0];
            push_curved_limb_stations(
                &mut verts,
                &mut indices,
                &[
                    (trunk_at(0.0), trunk_r * 1.78, mossy_buttress, 0.28),
                    (trunk_at(0.08), trunk_r * 1.24, gnarled_bark, 0.14),
                    (trunk_at(0.22), trunk_r * 0.98, gnarled_bark, 0.06),
                    (trunk_at(0.40), trunk_r * 0.84, gnarled_bark, 0.04),
                    (trunk_at(0.56), trunk_r * 0.48, gnarled_bark, 0.0),
                ],
                9,
            );
        }
        BotanicalTreePreset::SilverBirch => {
            let fissured_base = [0.09, 0.08, 0.075, 0.0];
            let chalk_white = [0.92, 0.91, 0.87, 0.0];
            let lenticel_band = [0.055, 0.050, 0.048, 0.0];
            push_curved_limb_stations(
                &mut verts,
                &mut indices,
                &[
                    (trunk_at(0.0), trunk_r * 1.54, fissured_base, 0.22),
                    (trunk_at(0.09), trunk_r * 1.06, fissured_base, 0.08),
                    (trunk_at(0.12), trunk_r * 0.98, chalk_white, 0.0),
                    (trunk_at(0.185), trunk_r * 0.91, chalk_white, 0.0),
                    (trunk_at(0.195), trunk_r * 0.90, lenticel_band, 0.0),
                    (trunk_at(0.210), trunk_r * 0.88, lenticel_band, 0.0),
                    (trunk_at(0.220), trunk_r * 0.87, chalk_white, 0.0),
                    (trunk_at(0.310), trunk_r * 0.79, chalk_white, 0.0),
                    (trunk_at(0.320), trunk_r * 0.78, lenticel_band, 0.0),
                    (trunk_at(0.334), trunk_r * 0.77, lenticel_band, 0.0),
                    (trunk_at(0.344), trunk_r * 0.76, chalk_white, 0.0),
                    (trunk_at(0.450), trunk_r * 0.67, chalk_white, 0.0),
                    (trunk_at(0.460), trunk_r * 0.66, lenticel_band, 0.0),
                    (trunk_at(0.474), trunk_r * 0.65, lenticel_band, 0.0),
                    (trunk_at(0.484), trunk_r * 0.64, chalk_white, 0.0),
                    (trunk_at(0.595), trunk_r * 0.53, chalk_white, 0.0),
                    (trunk_at(0.605), trunk_r * 0.52, lenticel_band, 0.0),
                    (trunk_at(0.618), trunk_r * 0.50, lenticel_band, 0.0),
                    (trunk_at(0.628), trunk_r * 0.49, chalk_white, 0.0),
                    (trunk_at(0.750), trunk_r * 0.35, chalk_white, 0.0),
                    (trunk_at(0.762), trunk_r * 0.34, lenticel_band, 0.0),
                    (trunk_at(0.776), trunk_r * 0.32, chalk_white, 0.0),
                    (trunk_at(0.94), trunk_r * 0.10, chalk_white, 0.0),
                ],
                8,
            );
        }
    }

    let crown_center = Vec3::new(0.0, h * 0.58, 0.0);

    match preset {
        BotanicalTreePreset::AlpineSpruce => {
            let limb_bark = [0.16, 0.11, 0.08, 0.0];
            let tiers = 13u32;
            for tier in 0..tiers {
                let tf = tier as f32 / (tiers - 1) as f32;
                let yf = 0.13 + 0.82 * tf;
                let origin_t = trunk_at(yf);
                // Classic Kovir conical spruce envelope: wide lower Hi-Z skirt tapering to a clothed alpine spire
                let bell = (1.0 - tf).powf(0.82) * (0.86 + 0.14 * (tf * 9.0).sin().abs());
                let bell_clothed = if tier >= 10 { bell.max(0.11) } else { bell };
                let tier_radius = h * (0.035 + 0.235 * bell_clothed);
                let branches = if tier < 5 {
                    6u32
                } else if tier < 10 {
                    5u32
                } else {
                    4u32
                };
                for b in 0..branches {
                    let salt = (tier * 31 + b) as u64;
                    let jit_yaw = (det_rand01(seed, salt + 100) - 0.5) * 0.42;
                    let jit_len = 0.86 + det_rand01(seed, salt + 200) * 0.28;
                    let yaw = (b as f32 / branches as f32) * std::f32::consts::TAU
                        + tier as f32 * 0.68
                        + jit_yaw;
                    let pitch_y = if tier < 10 {
                        -0.24 * (1.0 - tf) + 0.16 * tf
                    } else {
                        -0.24
                    };
                    let dir = Vec3::new(yaw.cos(), pitch_y, yaw.sin()).normalize_or_zero();
                    let reach = tier_radius * jit_len;
                    let mid_pt = origin_t + dir * (reach * 0.55) - Vec3::Y * (reach * 0.08);
                    let tip_pt = origin_t + dir * reach + Vec3::Y * (reach * 0.04);

                    if tier < 10 {
                        push_curved_limb_stations(
                            &mut verts,
                            &mut indices,
                            &[
                                (origin_t, trunk_r * 0.34 * (1.0 - tf * 0.55), limb_bark, 0.0),
                                (mid_pt, trunk_r * 0.18 * (1.0 - tf * 0.55), limb_bark, 0.0),
                                (tip_pt, trunk_r * 0.06, limb_bark, 0.0),
                            ],
                            4,
                        );
                    }

                    let tier_sun = lerp_rgba(sunlit_col, [0.14, 0.30, 0.095, 1.0], tf * 0.42);
                    push_conifer_bough_spray(
                        &mut verts,
                        &mut indices,
                        origin_t.lerp(mid_pt, 0.20),
                        dir,
                        reach * (if tier >= 10 { 0.88 } else { 0.78 }),
                        reach * (if tier >= 10 { 0.58 } else { 0.50 }),
                        if tier >= 10 { 0.40 } else { 0.32 * (1.0 - tf * 0.38) },
                        crown_center,
                        lerp_rgba(shaded_col, tier_sun, 0.74),
                        shaded_col,
                        seed ^ salt,
                    );
                    push_conifer_bough_spray(
                        &mut verts,
                        &mut indices,
                        mid_pt.lerp(tip_pt, 0.18),
                        (dir + Vec3::Y * 0.08).normalize_or_zero(),
                        reach * 0.64,
                        reach * 0.42,
                        if tier >= 10 { 0.32 } else { 0.24 * (1.0 - tf * 0.4) },
                        crown_center,
                        tier_sun,
                        shaded_col,
                        seed.wrapping_add(salt * 17),
                    );

                    if b % 2 == 0 {
                        assemblies.push(CrownSubAssembly {
                            name: format!("spruce_whorl_t{tier}_b{b}"),
                            local_origin: mid_pt,
                            local_rotation: Quat::from_rotation_y(-yaw),
                            local_scale: reach,
                            wind_stiffness: (0.22 + 0.74 * tf).clamp(0.1, 1.0),
                            fine_brick_range: [0, 0],
                        });
                    }
                }
            }
            // Clothed sub-apex & conical leader (`0.915h` + `0.975h`, only `80` tris total -> zero bare flagpole!)
            for (ay, al, aw, py) in [(0.915f32, 0.085f32, 0.042f32, -0.32f32), (0.975f32, 0.055f32, 0.024f32, -0.68f32)] {
                let apex_orig = trunk_at(ay);
                for a in 0..4u32 {
                    let yaw = (a as f32) * std::f32::consts::FRAC_PI_2 + ay * 4.0;
                    let dir = Vec3::new(yaw.cos() * 0.72, py, yaw.sin() * 0.72).normalize_or_zero();
                    push_arched_botanical_frond(
                        &mut verts,
                        &mut indices,
                        apex_orig,
                        dir,
                        dir.cross(Vec3::Y).normalize_or_zero(),
                        Vec3::new(yaw.cos() * 0.4, 0.85, yaw.sin() * 0.4).normalize_or_zero(),
                        h * al,
                        h * aw,
                        0.22,
                        crown_center,
                        shaded_col,
                        sunlit_col,
                        [0.14, 0.30, 0.095, 1.0],
                    );
                }
            }
        }
        BotanicalTreePreset::HighlandPine => {
            let scots_bark = [0.40, 0.22, 0.13, 1.0];
            let dead_bark = [0.24, 0.18, 0.14, 1.0];
            // Characteristic weathered lower pine branch stubs (`0.28h .. 0.44h`)
            for s in 0..3u32 {
                let yf = 0.28 + (s as f32) * 0.07;
                let p0 = trunk_at(yf);
                let yaw = (s as f32) * 2.2 + det_rand01(seed, s as u64 + 30) * 0.8;
                let p1 = p0 + Vec3::new(yaw.cos(), -0.18, yaw.sin()) * (h * 0.065);
                push_tapered_limb(
                    &mut verts,
                    &mut indices,
                    p0,
                    p1,
                    trunk_r * 0.24,
                    trunk_r * 0.06,
                    4,
                    dead_bark,
                );
            }
            // Craggy windswept upper Scots-pine umbrella crown (`0.46h .. 0.92h`, broad overlapping pads -> 0 flagpole lollipop!)
            let boughs = 13u32;
            for b in 0..boughs {
                let tf = b as f32 / (boughs - 1) as f32;
                let yf = 0.46 + 0.44 * tf;
                let p0 = trunk_at(yf);
                let yaw = (b as f32) * 2.39996 + det_rand01(seed, b as u64 + 60) * 0.45;
                let reach = h * (0.25 * (1.0 - tf * 0.38)) * (0.86 + 0.28 * det_rand01(seed, b as u64 + 90));
                let elbow = p0 + Vec3::new(yaw.cos() * reach * 0.52, reach * 0.10, yaw.sin() * reach * 0.52);
                let tip = p0 + Vec3::new(yaw.cos() * reach, reach * (0.16 + 0.10 * tf), yaw.sin() * reach);
                push_curved_limb_stations(
                    &mut verts,
                    &mut indices,
                    &[
                        (p0, trunk_r * 0.46 * (1.0 - tf * 0.45), scots_bark, 0.0),
                        (elbow, trunk_r * 0.26 * (1.0 - tf * 0.45), scots_bark, 0.0),
                        (tip, trunk_r * 0.09, scots_bark, 0.0),
                    ],
                    5,
                );

                // Broad overlapping flat-topped umbrella needle cushion domes along upper pine boughs & trunk collar
                let pad_r = Vec3::new(reach * 0.74, h * 0.068, reach * 0.74);
                let rot = Quat::from_rotation_y(yaw);
                push_foliage_cluster_geometry(
                    &mut verts,
                    &mut indices,
                    tip,
                    pad_r,
                    rot,
                    sunlit_col,
                    shaded_col,
                );
                if b >= 5 {
                    push_foliage_cluster_geometry(
                        &mut verts,
                        &mut indices,
                        p0.lerp(elbow, 0.65) + Vec3::Y * (h * 0.025),
                        Vec3::new(reach * 0.58, h * 0.058, reach * 0.58),
                        Quat::from_rotation_y(yaw + 0.6),
                        lerp_rgba(shaded_col, sunlit_col, 0.85),
                        shaded_col,
                    );
                }
                if b < 8 {
                    push_conifer_bough_spray(
                        &mut verts,
                        &mut indices,
                        elbow,
                        (tip - elbow).normalize_or_zero(),
                        reach * 0.68,
                        reach * 0.50,
                        0.20,
                        crown_center,
                        sunlit_col,
                        shaded_col,
                        seed ^ (b as u64 * 41),
                    );
                }
                assemblies.push(CrownSubAssembly {
                    name: format!("pine_umbrella_{b}"),
                    local_origin: tip,
                    local_rotation: rot,
                    local_scale: reach * 0.68,
                    wind_stiffness: (0.32 + 0.60 * tf).clamp(0.15, 1.0),
                    fine_brick_range: [0, 0],
                });
            }
            push_foliage_cluster_geometry(
                &mut verts,
                &mut indices,
                trunk_at(0.90) + Vec3::Y * (h * 0.02),
                Vec3::new(h * 0.22, h * 0.085, h * 0.22),
                Quat::IDENTITY,
                [0.14, 0.29, 0.095, 1.0],
                shaded_col,
            );
        }
        BotanicalTreePreset::BroadleafOak => {
            let oak_bark = [0.20, 0.15, 0.11, 1.0];
            let primary_boughs = 7u32;
            for b in 0..primary_boughs {
                let bf = b as f32 / primary_boughs as f32;
                let yaw = bf * std::f32::consts::TAU + (det_rand01(seed, b as u64 + 10) - 0.5) * 0.35;
                let fork_yf = 0.34 + 0.16 * ((b % 3) as f32 * 0.5);
                let p0 = trunk_at(fork_yf);
                let reach = h * (0.29 + 0.06 * det_rand01(seed, b as u64 + 20));
                let rise = h * (0.22 + 0.10 * ((b & 1) as f32));
                let mid = p0 + Vec3::new(yaw.cos() * reach * 0.52, rise * 0.58, yaw.sin() * reach * 0.52);
                let tip = p0 + Vec3::new(yaw.cos() * reach, rise, yaw.sin() * reach);

                push_curved_limb_stations(
                    &mut verts,
                    &mut indices,
                    &[
                        (p0, trunk_r * 0.56, oak_bark, 0.04),
                        (mid, trunk_r * 0.34, oak_bark, 0.0),
                        (tip, trunk_r * 0.14, oak_bark, 0.0),
                    ],
                    6,
                );

                let dome_r = Vec3::new(h * 0.165, h * 0.125, h * 0.165);
                let rot = Quat::from_rotation_y(yaw * 0.7);
                push_foliage_cluster_geometry(
                    &mut verts,
                    &mut indices,
                    tip,
                    dome_r,
                    rot,
                    sunlit_col,
                    shaded_col,
                );

                // Secondary forked sub-limb & billowing lateral leaf dome
                let sub_yaw = yaw + if b % 2 == 0 { 0.58 } else { -0.58 };
                let sub_tip = mid
                    + Vec3::new(
                        sub_yaw.cos() * reach * 0.52,
                        rise * 0.62,
                        sub_yaw.sin() * reach * 0.52,
                    );
                push_tapered_limb(
                    &mut verts,
                    &mut indices,
                    mid,
                    sub_tip,
                    trunk_r * 0.26,
                    trunk_r * 0.09,
                    5,
                    oak_bark,
                );
                push_foliage_cluster_geometry(
                    &mut verts,
                    &mut indices,
                    sub_tip,
                    Vec3::new(h * 0.14, h * 0.11, h * 0.14),
                    Quat::from_rotation_y(sub_yaw),
                    lerp_rgba(sunlit_col, [0.20, 0.38, 0.10, 1.0], 0.35),
                    shaded_col,
                );

                assemblies.push(CrownSubAssembly {
                    name: format!("oak_bough_dome_{b}"),
                    local_origin: tip,
                    local_rotation: rot,
                    local_scale: h * 0.17,
                    wind_stiffness: 0.68,
                    fine_brick_range: [0, 0],
                });
            }
            // Billowing multi-lobed upper oak crown canopy
            for top_i in 0..3u32 {
                let tyaw = (top_i as f32) * 2.094;
                let off = Vec3::new(tyaw.cos() * h * 0.08, h * (0.80 + 0.04 * top_i as f32), tyaw.sin() * h * 0.08);
                push_foliage_cluster_geometry(
                    &mut verts,
                    &mut indices,
                    off,
                    Vec3::new(h * 0.19, h * 0.14, h * 0.19),
                    Quat::from_rotation_y(tyaw),
                    [0.19, 0.37, 0.10, 1.0],
                    shaded_col,
                );
            }
        }
        BotanicalTreePreset::SilverBirch => {
            let white_limb = [0.84, 0.83, 0.79, 0.0];
            let bronze_twig = [0.30, 0.20, 0.14, 0.0];
            let boughs = 13u32;
            for b in 0..boughs {
                let tf = b as f32 / (boughs - 1) as f32;
                let yaw = (b as f32) * 2.39996 + det_rand01(seed, b as u64 + 77) * 0.35;
                let fork_yf = 0.26 + 0.58 * tf;
                let p0 = trunk_at(fork_yf);
                let reach = h * (0.22 * (1.0 - tf * 0.36));
                let arch_mid = p0 + Vec3::new(yaw.cos() * reach * 0.54, h * 0.105, yaw.sin() * reach * 0.54);
                // Pendulous birch branch tip arches gracefully outward then weeps slightly downward!
                let tip = p0 + Vec3::new(yaw.cos() * reach, h * 0.095, yaw.sin() * reach);
                let droop_tip = tip + Vec3::new(yaw.cos() * reach * 0.18, -h * 0.025, yaw.sin() * reach * 0.18);
                push_curved_limb_stations(
                    &mut verts,
                    &mut indices,
                    &[
                        (p0, trunk_r * 0.42 * (1.0 - tf * 0.42), white_limb, 0.0),
                        (arch_mid, trunk_r * 0.22 * (1.0 - tf * 0.42), white_limb, 0.0),
                        (tip, trunk_r * 0.10, bronze_twig, 0.0),
                        (droop_tip, trunk_r * 0.045, bronze_twig, 0.0),
                    ],
                    5,
                );

                // Forked secondary bronze sub-twig + weeping birch leaf sprays along the bough!
                let sub_yaw = yaw + if b % 2 == 0 { 0.52 } else { -0.52 };
                let sub_tip = arch_mid
                    + Vec3::new(
                        sub_yaw.cos() * reach * 0.48,
                        h * 0.035,
                        sub_yaw.sin() * reach * 0.48,
                    );
                push_tapered_limb(
                    &mut verts,
                    &mut indices,
                    arch_mid,
                    sub_tip,
                    trunk_r * 0.14,
                    trunk_r * 0.045,
                    4,
                    bronze_twig,
                );

                let plume_r = Vec3::new(h * 0.125, h * 0.105, h * 0.125);
                let rot = Quat::from_rotation_y(yaw * 0.6) * Quat::from_rotation_z(-0.22);
                push_foliage_cluster_geometry(
                    &mut verts,
                    &mut indices,
                    droop_tip,
                    plume_r,
                    rot,
                    sunlit_col,
                    shaded_col,
                );
                push_foliage_cluster_geometry(
                    &mut verts,
                    &mut indices,
                    sub_tip,
                    plume_r * 0.80,
                    Quat::from_rotation_y(sub_yaw),
                    lerp_rgba(shaded_col, sunlit_col, 0.84),
                    shaded_col,
                );
                if b % 2 == 0 {
                    push_conifer_bough_spray(
                        &mut verts,
                        &mut indices,
                        arch_mid,
                        (droop_tip - arch_mid).normalize_or_zero(),
                        reach * 0.62,
                        reach * 0.46,
                        0.42,
                        crown_center,
                        sunlit_col,
                        shaded_col,
                        seed ^ (b as u64 * 53),
                    );
                }
                assemblies.push(CrownSubAssembly {
                    name: format!("birch_plume_{b}"),
                    local_origin: tip,
                    local_rotation: rot,
                    local_scale: h * 0.12,
                    wind_stiffness: (0.45 + 0.50 * tf).clamp(0.2, 1.0),
                    fine_brick_range: [0, 0],
                });
            }
            push_foliage_cluster_geometry(
                &mut verts,
                &mut indices,
                trunk_at(0.92) + Vec3::Y * (h * 0.02),
                Vec3::new(h * 0.13, h * 0.13, h * 0.13),
                Quat::IDENTITY,
                [0.27, 0.42, 0.11, 1.0],
                shaded_col,
            );
        }
    }

    let bounds = Aabb::from_points(verts.iter().map(|v| v.position));
    let mesh = MeshData::new(
        verts,
        indices,
        bounds,
        std::collections::BTreeMap::new(),
        AssetSource::ProceduralProxy,
    );
    // Tight `3 x 4 x 3` cubic brick grid (`<= 18` occupied bricks/tree for <6ms 100k-forest speed, odd middle column on trunk/spire!)
    cook_mesh_to_voxel_nanite_dag(name, mesh, assemblies, sunlit_col, shaded_col, 4)
}

/// Synthesizes a `4 x 4` (`16`-brick) Band-2 `256m` `WorldCell` Horizon Canopy HLOD brick template
/// (`TDD-005` v2.1 Band 2 `> horizon_hlod_start_m`).
///
/// Each brick covers a `64m x 64m x 64m` cell sub-sector (`half_extent = 32.0m`) with organic serrated
/// forest-crown `u64` occupancy bitmasks (`y = 0..2` dense lower boughs, `y = 3` varied tree-spire peaks),
/// SGGX oblate canopy covariance, cone-AO, and warm sun rim transmittance so extreme `1.5 km – 8 km`
/// mountain/valley forest horizons keep rich 3D volumetric silhouettes in 1 indirect draw!
pub fn synthesize_horizon_vista_cell_bricks() -> Vec<SparseVoxelBrick4x4x4> {
    let sggx = SggxMicroflake6B {
        sigma_xyz_unorm8: [164, 232, 164],
        corr_xy_xz_yz_snorm8: [0, 0, 0],
    };
    let oct_up = crate::cooker::encode_oct_snorm16x2(Vec3::Y);
    let packed_oct = ((oct_up[0] as u16) as u32) | (((oct_up[1] as u16) as u32) << 16);
    let lit = pack_rgba8([0.11, 0.25, 0.09, 1.0]);
    let shd = pack_rgba8([0.025, 0.065, 0.035, 1.0]);

    let mut out = Vec::with_capacity(16);
    for gz in 0..4u32 {
        for gx in 0..4u32 {
            let cx = -96.0 + (gx as f32) * 64.0;
            let cz = -96.0 + (gz as f32) * 64.0;
            let mut mask = 0u64;
            for vz in 0..4u32 {
                for vx in 0..4u32 {
                    let h = ((gx * 4 + vx).wrapping_mul(73856093))
                        ^ ((gz * 4 + vz).wrapping_mul(19349663));
                    // Lower canopy tiers (vy = 0, 1) are lush and continuous; upper spires (vy = 2) undulate organically!
                    mask |= SparseVoxelBrick4x4x4::voxel_bit(vx, 0, vz);
                    if (h & 7) != 0 {
                        mask |= SparseVoxelBrick4x4x4::voxel_bit(vx, 1, vz);
                    }
                    if (h & 3) == 0 {
                        mask |= SparseVoxelBrick4x4x4::voxel_bit(vx, 2, vz);
                    }
                }
            }
            out.push(SparseVoxelBrick4x4x4 {
                local_center_ext: [cx, 24.0, cz, 32.0],
                occupancy_u64_lo_hi: [mask as u32, (mask >> 32) as u32],
                sggx_and_optics: sggx.pack_gpu_words(196, 168),
                albedo_sunlit_rgba8: lit,
                albedo_shaded_rgba8: shd,
                principal_frame_meta: [packed_oct, mask.count_ones()],
                errors_wind_level: [2.0, 16.0, 0.12, 3.0],
            });
        }
    }
    out
}
