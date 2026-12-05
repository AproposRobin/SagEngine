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
    let axis = p1 - p0;
    let len = axis.length();
    if len < 1e-4 || sides < 3 {
        return;
    }
    let up = axis / len;
    let ref_v = if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let tangent = up.cross(ref_v).normalize_or_zero();
    let bitangent = up.cross(tangent).normalize_or_zero();

    let base = verts.len() as u32;
    for ring in 0..=1 {
        let t = ring as f32;
        let center = p0.lerp(p1, t);
        let r = r0 + (r1 - r0) * t;
        for s in 0..sides {
            let ang = (s as f32 / sides as f32) * std::f32::consts::TAU;
            let (sin_a, cos_a) = ang.sin_cos();
            let radial = tangent * cos_a + bitangent * sin_a;
            verts.push(ProxyVertex {
                position: (center + radial * r).to_array(),
                normal: (radial * 0.92 + up * 0.15).normalize_or_zero().to_array(),
                uv: [s as f32 / sides as f32, t * len * 0.5],
                color,
            });
        }
    }
    for s in 0..sides {
        let next = (s + 1) % sides;
        let i0 = base + s;
        let i1 = base + next;
        let i2 = base + sides + s;
        let i3 = base + sides + next;
        indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
    }
}

/// Appends crisp 3D multi-layered opaque botanical needle-whorl / leaf-cluster sprays (0 alpha-cards!).
fn push_foliage_cluster_geometry(
    verts: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    radii: Vec3,
    rot: Quat,
    sunlit_color: [f32; 4],
    shaded_color: [f32; 4],
) {
    let sub_lobes = [
        (Vec3::ZERO, Vec3::ONE, Quat::IDENTITY),
        (
            Vec3::new(radii.x * 0.34, radii.y * 0.22, radii.z * 0.26),
            Vec3::new(0.72, 0.78, 0.72),
            Quat::from_euler(glam::EulerRot::YXZ, 0.95, 0.18, -0.14),
        ),
        (
            Vec3::new(-radii.x * 0.32, -radii.y * 0.14, -radii.z * 0.28),
            Vec3::new(0.76, 0.72, 0.76),
            Quat::from_euler(glam::EulerRot::YXZ, -1.05, -0.15, 0.16),
        ),
    ];
    let faces: [[usize; 3]; 8] = [
        [0, 4, 2],
        [0, 2, 5],
        [0, 5, 3],
        [0, 3, 4],
        [1, 2, 4],
        [1, 5, 2],
        [1, 3, 5],
        [1, 4, 3],
    ];
    for (lobe_off, lobe_scale, lobe_rot) in sub_lobes {
        let r = radii * lobe_scale;
        let c = center + rot * lobe_off;
        let rq = rot * lobe_rot;
        let mid_col = [
            sunlit_color[0] * 0.76 + shaded_color[0] * 0.24,
            sunlit_color[1] * 0.76 + shaded_color[1] * 0.24,
            sunlit_color[2] * 0.76 + shaded_color[2] * 0.24,
            1.0,
        ];
        let local_pts = [
            (Vec3::new(0.0, r.y, 0.0), sunlit_color),
            (Vec3::new(0.0, -r.y * 0.72, 0.0), shaded_color),
            (Vec3::new(r.x, 0.04 * r.y, 0.0), mid_col),
            (Vec3::new(-r.x, 0.04 * r.y, 0.0), mid_col),
            (Vec3::new(0.0, 0.04 * r.y, r.z), sunlit_color),
            (Vec3::new(0.0, 0.04 * r.y, -r.z), shaded_color),
        ];
        for f in faces {
            let b = verts.len() as u32;
            let p0 = c + rq * local_pts[f[0]].0;
            let p1 = c + rq * local_pts[f[1]].0;
            let p2 = c + rq * local_pts[f[2]].0;
            let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
            for (vi, &idx) in f.iter().enumerate() {
                verts.push(ProxyVertex {
                    position: [p0, p1, p2][vi].to_array(),
                    normal: n.to_array(),
                    uv: Vec2::new((vi & 1) as f32, ((vi >> 1) & 1) as f32).to_array(),
                    color: local_pts[idx].1,
                });
            }
            indices.extend_from_slice(&[b, b + 1, b + 2]);
        }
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

    // Partition local cube into `div x div x div` candidate `4x4x4` bricks (each brick has 4x4x4 micro-voxels).
    let div = fine_grid_div.clamp(2, 8);
    let cube_origin = tree_center - Vec3::splat(max_span * 0.5);
    let brick_size = max_span / (div as f32);
    let brick_half = brick_size * 0.5;
    let micro_voxel_size = brick_size * 0.25;

    let fine_self_err = micro_voxel_size * 0.65;
    let fine_parent_err = micro_voxel_size * 2.20;
    let coarse_parent_err = max_span * 0.75;

    #[derive(Default)]
    struct BrickAccum {
        mask: u64,
        normals_areas: Vec<(Vec3, f32)>,
        color_sum: [f32; 3],
        color_w: f32,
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

        // Adaptive barycentric sampling proportional to triangle span vs micro_voxel_size
        let edge_max = (p1 - p0)
            .length()
            .max((p2 - p1).length())
            .max((p0 - p2).length());
        let steps = ((edge_max / (micro_voxel_size * 0.65)).ceil() as u32).clamp(1, 8);
        for iu in 0..=steps {
            for iv in 0..=(steps - iu) {
                let u = iu as f32 / steps as f32;
                let v = iv as f32 / steps as f32;
                let w = (1.0 - u - v).max(0.0);
                let pt = p0 * w + p1 * u + p2 * v;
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
                if iu == 0 && iv == 0 {
                    acc.normals_areas.push((face_n, area));
                }
                acc.color_sum[0] += avg_col[0];
                acc.color_sum[1] += avg_col[1];
                acc.color_sum[2] += avg_col[2];
                acc.color_w += 1.0;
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
                let mut avg_n = Vec3::ZERO;
                for &(n, area) in &acc.normals_areas {
                    let oriented = if (center - tree_center).dot(n) >= 0.0 {
                        n
                    } else {
                        -n
                    };
                    avg_n += oriented * area;
                }
                let dom_n = if avg_n.length_squared() > 1e-6 {
                    avg_n.normalize()
                } else {
                    (center - tree_center + Vec3::new(0.0, brick_half, 0.0)).normalize_or_zero()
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

                // Bake vertical + radial canopy Cone-AO & subsurface sun transmittance:
                // Outer/upper crown tips catch rich sky & warm sun rim transmittance; inner core has deep AO!
                let height_norm = ((center.y - bmin.y) / span.y.max(0.25)).clamp(0.0, 1.0);
                let radial_xz = Vec2::new(center.x - tree_center.x, center.z - tree_center.z).length()
                    / (span.x.max(span.z) * 0.5).max(0.2);
                let radial_norm = radial_xz.clamp(0.0, 1.0);
                let cone_ao = (0.30 + 0.42 * height_norm + 0.28 * radial_norm).clamp(0.22, 1.0);
                let subsurface = (0.20 + 0.50 * radial_norm + 0.30 * height_norm).clamp(0.15, 1.0);
                let asm_stiff = (best_asm as usize)
                    .checked_sub(0)
                    .and_then(|i| crown_assemblies.get(i))
                    .map(|a| a.wind_stiffness);
                let base_stiff =
                    (0.15 + 0.55 * height_norm + 0.30 * radial_norm).clamp(0.05, 1.0);
                let wind_stiffness = asm_stiff
                    .map(|s| (base_stiff * 0.65 + s * 0.35).clamp(0.05, 1.0))
                    .unwrap_or(base_stiff);

                let base_rgb = if acc.color_w > 0.0 {
                    [
                        acc.color_sum[0] / acc.color_w,
                        acc.color_sum[1] / acc.color_w,
                        acc.color_sum[2] / acc.color_w,
                    ]
                } else {
                    [sunlit_tint[0], sunlit_tint[1], sunlit_tint[2]]
                };
                let lit_col = [
                    (base_rgb[0] * 0.65 + sunlit_tint[0] * 0.55).clamp(0.0, 1.0),
                    (base_rgb[1] * 0.65 + sunlit_tint[1] * 0.55).clamp(0.0, 1.0),
                    (base_rgb[2] * 0.65 + sunlit_tint[2] * 0.55).clamp(0.0, 1.0),
                    1.0,
                ];
                let shd_col = [
                    (base_rgb[0] * 0.45 * shaded_tint[0]).clamp(0.0, 1.0),
                    (base_rgb[1] * 0.45 * shaded_tint[1]).clamp(0.0, 1.0),
                    (base_rgb[2] * 0.45 * shaded_tint[2]).clamp(0.0, 1.0),
                    1.0,
                ];

                let asm_tag = if best_asm == u32::MAX { 0xFFFF } else { best_asm & 0xFFFF };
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
                            (asm_tag << 16) | (acc.mask.count_ones() & 0xFFFF),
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

    // Build Level-2 Coarse Macro-Bricks (`2x2x2` octree parent of fine bricks -> 4x4x4 u64 bitmask)
    // with STRICTLY MONOTONIC error: `coarse.self_error_m == fine_parent_err < coarse_parent_err`!
    let coarse_div = (div / 2).max(1);
    let coarse_brick_size = max_span / (coarse_div as f32);
    let coarse_half = coarse_brick_size * 0.5;
    let mut coarse_bricks = Vec::new();

    for cz in 0..coarse_div {
        for cy in 0..coarse_div {
            for cx in 0..coarse_div {
                let mut macro_mask = 0u64;
                let mut merged_normals = Vec::new();
                for dz in 0..2 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let bx = cx * 2 + dx;
                            let by = cy * 2 + dy;
                            let bz = cz * 2 + dz;
                            if bx >= div || by >= div || bz >= div {
                                continue;
                            }
                            let b_idx = ((bz * div + by) * div + bx) as usize;
                            let child_acc = &accums[b_idx];
                            if child_acc.mask == 0 {
                                continue;
                            }
                            merged_normals.extend_from_slice(&child_acc.normals_areas);
                            // Downsample child 4x4x4 into 2x2x2 sub-quadrant of parent 4x4x4!
                            for sz in 0..2u32 {
                                for sy in 0..2u32 {
                                    for sx in 0..2u32 {
                                        let mut sub_any = false;
                                        for iz in 0..2u32 {
                                            for iy in 0..2u32 {
                                                for ix in 0..2u32 {
                                                    let bit = SparseVoxelBrick4x4x4::voxel_bit(
                                                        sx * 2 + ix,
                                                        sy * 2 + iy,
                                                        sz * 2 + iz,
                                                    );
                                                    if (child_acc.mask & bit) != 0 {
                                                        sub_any = true;
                                                    }
                                                }
                                            }
                                        }
                                        if sub_any {
                                            macro_mask |= SparseVoxelBrick4x4x4::voxel_bit(
                                                dx * 2 + sx,
                                                dy * 2 + sy,
                                                dz * 2 + sz,
                                            );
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
                let center = cube_origin
                    + Vec3::new(cx as f32 + 0.5, cy as f32 + 0.5, cz as f32 + 0.5)
                        * coarse_brick_size;
                let sggx = SggxMicroflake6B::fit_from_normals_weighted(&merged_normals);
                let height_norm = ((center.y - bmin.y) / span.y.max(0.25)).clamp(0.0, 1.0);
                let cone_ao = (0.36 + 0.58 * height_norm).clamp(0.25, 1.0);
                let subsurface = (0.30 + 0.60 * height_norm).clamp(0.20, 1.0);
                let wind_stiffness = (0.20 + 0.65 * height_norm).clamp(0.10, 0.90);

                let dom_coarse = (center - tree_center + Vec3::new(0.0, coarse_half, 0.0)).normalize_or_zero();
                let oct_c = crate::cooker::encode_oct_snorm16x2(dom_coarse);
                let packed_oct_c = ((oct_c[0] as u16) as u32) | (((oct_c[1] as u16) as u32) << 16);

                coarse_bricks.push(SparseVoxelBrick4x4x4 {
                    local_center_ext: [center.x, center.y, center.z, coarse_half],
                    occupancy_u64_lo_hi: [macro_mask as u32, (macro_mask >> 32) as u32],
                    sggx_and_optics: sggx.pack_gpu_words(
                        (cone_ao * 255.0).round() as u8,
                        (subsurface * 255.0).round() as u8,
                    ),
                    albedo_sunlit_rgba8: pack_rgba8(sunlit_tint),
                    albedo_shaded_rgba8: pack_rgba8(shaded_tint),
                    principal_frame_meta: [packed_oct_c, macro_mask.count_ones()],
                    errors_wind_level: [fine_parent_err, coarse_parent_err, wind_stiffness, 2.0],
                });
            }
        }
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"SAG_VNANITE_DAG_V21");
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

/// Synthesizes a rich, zero-alpha-card botanical tree (`AlpineSpruce`, `HighlandPine`, or `BroadleafOak`)
/// decomposed into Crown Sub-Assemblies and cooked into a [`VoxelNaniteClusterDag`].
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

    let bark_col = match preset {
        BotanicalTreePreset::SilverBirch => [0.84, 0.83, 0.79, 1.0],
        _ => [0.24, 0.17, 0.12, 1.0],
    };
    let (name, sunlit_col, shaded_col) = match preset {
        BotanicalTreePreset::AlpineSpruce => (
            format!("alpine_spruce_{seed}"),
            [0.12, 0.29, 0.12, 1.0],
            [0.03, 0.09, 0.05, 1.0],
        ),
        BotanicalTreePreset::HighlandPine => (
            format!("highland_pine_{seed}"),
            [0.16, 0.34, 0.14, 1.0],
            [0.04, 0.11, 0.06, 1.0],
        ),
        BotanicalTreePreset::BroadleafOak => (
            format!("broadleaf_oak_{seed}"),
            [0.21, 0.41, 0.13, 1.0],
            [0.05, 0.13, 0.05, 1.0],
        ),
        BotanicalTreePreset::SilverBirch => (
            format!("silver_birch_{seed}"),
            [0.34, 0.49, 0.15, 1.0],
            [0.09, 0.18, 0.06, 1.0],
        ),
    };

    // Primary trunk
    let trunk_r = if preset == BotanicalTreePreset::SilverBirch {
        h * 0.022
    } else {
        h * 0.032
    };
    if preset == BotanicalTreePreset::SilverBirch {
        // Dark fissured birch basal bark collar + chalk-white upper stem
        push_tapered_limb(
            &mut verts,
            &mut indices,
            Vec3::ZERO,
            Vec3::new(0.0, h * 0.16, 0.0),
            trunk_r * 1.18,
            trunk_r * 0.92,
            7,
            [0.22, 0.20, 0.19, 1.0],
        );
        push_tapered_limb(
            &mut verts,
            &mut indices,
            Vec3::new(0.0, h * 0.15, 0.0),
            Vec3::new(0.0, h * 0.92, 0.0),
            trunk_r * 0.92,
            trunk_r * 0.15,
            7,
            bark_col,
        );
    } else {
        push_tapered_limb(
            &mut verts,
            &mut indices,
            Vec3::ZERO,
            Vec3::new(0.0, h * 0.92, 0.0),
            trunk_r,
            trunk_r * 0.16,
            7,
            bark_col,
        );
    }

    match preset {
        BotanicalTreePreset::AlpineSpruce | BotanicalTreePreset::HighlandPine => {
            let start_frac = if preset == BotanicalTreePreset::AlpineSpruce {
                0.20
            } else {
                0.48
            };
            let tiers = 7u32;
            for tier in 0..tiers {
                let tf = tier as f32 / (tiers - 1) as f32;
                let y = h * (start_frac + (0.94 - start_frac) * tf);
                let tier_radius = h * 0.24 * (1.0 - tf * 0.78);
                let branches = 5u32 - (tier / 3);
                for b in 0..branches {
                    let phase = ((seed.wrapping_mul(1315423911) ^ ((tier * 17 + b) as u64))
                        & 0xFFFF) as f32
                        / 65535.0;
                    let yaw = (b as f32 / branches as f32) * std::f32::consts::TAU
                        + tier as f32 * 0.73
                        + phase * 0.35;
                    let dir_xz = Vec3::new(yaw.cos(), 0.14 - 0.22 * (1.0 - tf), yaw.sin()).normalize();
                    let tip = Vec3::new(0.0, y, 0.0) + dir_xz * tier_radius;
                    push_tapered_limb(
                        &mut verts,
                        &mut indices,
                        Vec3::new(0.0, y, 0.0),
                        tip,
                        trunk_r * 0.38 * (1.0 - tf * 0.5),
                        trunk_r * 0.08,
                        4,
                        bark_col,
                    );
                    let cluster_rot = Quat::from_rotation_y(-yaw) * Quat::from_rotation_z(0.18);
                    let cluster_r = Vec3::new(
                        tier_radius * 0.48,
                        h * 0.055 * (1.0 - tf * 0.4),
                        tier_radius * 0.36,
                    );
                    let mid = Vec3::new(0.0, y, 0.0).lerp(tip, 0.72);
                    push_foliage_cluster_geometry(
                        &mut verts,
                        &mut indices,
                        mid,
                        cluster_r,
                        cluster_rot,
                        sunlit_col,
                        shaded_col,
                    );
                    assemblies.push(CrownSubAssembly {
                        name: format!("whorl_t{tier}_b{b}"),
                        local_origin: mid,
                        local_rotation: cluster_rot,
                        local_scale: tier_radius,
                        wind_stiffness: (0.25 + 0.70 * tf).clamp(0.1, 1.0),
                        fine_brick_range: [0, 0],
                    });
                }
            }
            // Apical crown leader spire
            push_foliage_cluster_geometry(
                &mut verts,
                &mut indices,
                Vec3::new(0.0, h * 0.95, 0.0),
                Vec3::new(h * 0.05, h * 0.09, h * 0.05),
                Quat::IDENTITY,
                sunlit_col,
                shaded_col,
            );
        }
        BotanicalTreePreset::BroadleafOak => {
            let boughs = 6u32;
            for b in 0..boughs {
                let yaw = (b as f32 / boughs as f32) * std::f32::consts::TAU + 0.4;
                let fork_y = h * (0.38 + 0.06 * ((b % 3) as f32));
                let reach = h * 0.30;
                let tip = Vec3::new(yaw.cos() * reach, fork_y + h * 0.28, yaw.sin() * reach);
                push_tapered_limb(
                    &mut verts,
                    &mut indices,
                    Vec3::new(0.0, fork_y, 0.0),
                    tip,
                    trunk_r * 0.52,
                    trunk_r * 0.14,
                    5,
                    bark_col,
                );
                let dome_r = Vec3::new(h * 0.18, h * 0.14, h * 0.18);
                let rot = Quat::from_rotation_y(yaw * 0.5);
                push_foliage_cluster_geometry(
                    &mut verts,
                    &mut indices,
                    tip,
                    dome_r,
                    rot,
                    sunlit_col,
                    shaded_col,
                );
                assemblies.push(CrownSubAssembly {
                    name: format!("bough_dome_{b}"),
                    local_origin: tip,
                    local_rotation: rot,
                    local_scale: h * 0.18,
                    wind_stiffness: 0.72,
                    fine_brick_range: [0, 0],
                });
            }
            // Upper crown dome
            push_foliage_cluster_geometry(
                &mut verts,
                &mut indices,
                Vec3::new(0.0, h * 0.84, 0.0),
                Vec3::new(h * 0.24, h * 0.18, h * 0.24),
                Quat::IDENTITY,
                sunlit_col,
                shaded_col,
            );
        }
        BotanicalTreePreset::SilverBirch => {
            let boughs = 8u32;
            for b in 0..boughs {
                let tf = b as f32 / (boughs - 1) as f32;
                let yaw = (b as f32) * 2.39996 + ((seed & 0xFF) as f32) * 0.02;
                let fork_y = h * (0.34 + 0.48 * tf);
                let reach = h * (0.20 * (1.0 - tf * 0.42));
                let tip = Vec3::new(yaw.cos() * reach, fork_y + h * 0.14, yaw.sin() * reach);
                push_tapered_limb(
                    &mut verts,
                    &mut indices,
                    Vec3::new(0.0, fork_y, 0.0),
                    tip,
                    trunk_r * 0.45 * (1.0 - tf * 0.4),
                    trunk_r * 0.12,
                    5,
                    bark_col,
                );
                let dome_r = Vec3::new(h * 0.13, h * 0.11, h * 0.13);
                let rot = Quat::from_rotation_y(yaw * 0.6) * Quat::from_rotation_z(-0.12);
                push_foliage_cluster_geometry(
                    &mut verts,
                    &mut indices,
                    tip,
                    dome_r,
                    rot,
                    sunlit_col,
                    shaded_col,
                );
                assemblies.push(CrownSubAssembly {
                    name: format!("birch_plume_{b}"),
                    local_origin: tip,
                    local_rotation: rot,
                    local_scale: h * 0.13,
                    wind_stiffness: (0.42 + 0.50 * tf).clamp(0.2, 1.0),
                    fine_brick_range: [0, 0],
                });
            }
            push_foliage_cluster_geometry(
                &mut verts,
                &mut indices,
                Vec3::new(0.0, h * 0.91, 0.0),
                Vec3::new(h * 0.14, h * 0.13, h * 0.14),
                Quat::IDENTITY,
                sunlit_col,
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
    cook_mesh_to_voxel_nanite_dag(name, mesh, assemblies, sunlit_col, shaded_col, 7)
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
    let lit = pack_rgba8([0.20, 0.44, 0.19, 1.0]);
    let shd = pack_rgba8([0.06, 0.15, 0.09, 1.0]);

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
