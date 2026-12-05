//! `sag-terrain` — GPU Geometry Clipmap Heightfield Terrain (`256m` cell tiles),
//! `4–8` Layer Height-Blended PBR Splatmaps, Rapier Heightfield Collision Sync,
//! Live `BusOp::SculptTerrainOrFoliage` Brushes, and Deterministic Procedural + Painted
//! Voxel-Nanite Foliage/Tree Scatter (`TDD-007` v2.1).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec2, Vec3};
use sag_assets::{BotanicalTreePreset, VoxelDistanceConfig};
use sag_kernel::math;
use sag_world::{PhysicsWorld, WORLD_CELL_HALF_M, WORLD_CELL_SIZE_M};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use thiserror::Error;

/// Exact vertex samples per axis on a `256m x 256m` `TerrainCellTile` (`1.0m` grid + 1 shared border sample).
pub const TERRAIN_TILE_RES: usize = 257;
/// Total height/splat texels per `TerrainCellTile` (`257 * 257 = 66,049`).
pub const TERRAIN_TILE_TEXELS: usize = TERRAIN_TILE_RES * TERRAIN_TILE_RES;
/// Maximum height-blended PBR terrain material layers per world (`4..=8`).
pub const MAX_SPLAT_LAYERS: usize = 8;

const SAGTER_MAGIC: &[u8; 8] = b"SAGTER02";

#[derive(Debug, Error)]
pub enum TerrainError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid .sagter binary payload: {0}")]
    InvalidBinary(String),
    #[error("invalid terrain brush payload: {0}")]
    InvalidBrushPayload(String),
    #[error("RON serialization error: {0}")]
    Ron(String),
}

/// PBR Terrain Material Layer specification (`4..=8` layers per landscape, height-modulated blending).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainSplatLayerSpec {
    pub name: String,
    /// Base linear RGB albedo when no texture override is bound.
    pub base_color_rgb: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    /// Intrinsic micro-height bias (`0.0..=1.0`, e.g. granite rock `0.85`, moss `0.45`, mud `0.20`)
    /// used in height-modulated weight blending so moss/snow fills crevices naturally.
    pub intrinsic_height_bias: f32,
    /// World UV tiling scale in meters (`1.0 / tile_size_m`).
    pub uv_scale_per_m: f32,
    /// Automatic triplanar cliff blend threshold (`cos(slope_angle)`).
    pub triplanar_cliff: bool,
    /// Optional project-relative CC0 PBR albedo texture path (e.g. `"assets/textures/rock_face_03/rock_face_03_diff_1k.jpg"`).
    #[serde(default)]
    pub albedo_tex: Option<String>,
}

impl Default for TerrainSplatLayerSpec {
    fn default() -> Self {
        Self {
            name: "alpine_grass".to_string(),
            base_color_rgb: [0.18, 0.34, 0.14],
            roughness: 0.84,
            metallic: 0.0,
            intrinsic_height_bias: 0.45,
            uv_scale_per_m: 0.25,
            triplanar_cliff: false,
            albedo_tex: None,
        }
    }
}

/// Default 8-layer Alpine / Kovir Forest PBR terrain material palette.
pub fn default_alpine_splat_palette() -> [TerrainSplatLayerSpec; MAX_SPLAT_LAYERS] {
    [
        TerrainSplatLayerSpec {
            name: "alpine_meadow_grass".into(),
            base_color_rgb: [0.19, 0.36, 0.14],
            roughness: 0.82,
            metallic: 0.0,
            intrinsic_height_bias: 0.48,
            uv_scale_per_m: 0.30,
            triplanar_cliff: false,
            albedo_tex: None,
        },
        TerrainSplatLayerSpec {
            name: "mossy_forest_humus".into(),
            base_color_rgb: [0.12, 0.24, 0.10],
            roughness: 0.88,
            metallic: 0.0,
            intrinsic_height_bias: 0.42,
            uv_scale_per_m: 0.35,
            triplanar_cliff: false,
            albedo_tex: None,
        },
        TerrainSplatLayerSpec {
            name: "damp_pine_needles_soil".into(),
            base_color_rgb: [0.22, 0.16, 0.10],
            roughness: 0.90,
            metallic: 0.0,
            intrinsic_height_bias: 0.34,
            uv_scale_per_m: 0.40,
            triplanar_cliff: false,
            albedo_tex: None,
        },
        TerrainSplatLayerSpec {
            name: "granite_cliff_rock".into(),
            base_color_rgb: [0.33, 0.32, 0.31],
            roughness: 0.72,
            metallic: 0.04,
            intrinsic_height_bias: 0.88,
            uv_scale_per_m: 0.16,
            triplanar_cliff: true,
            albedo_tex: None,
        },
        TerrainSplatLayerSpec {
            name: "scree_talus_gravel".into(),
            base_color_rgb: [0.38, 0.36, 0.33],
            roughness: 0.80,
            metallic: 0.02,
            intrinsic_height_bias: 0.66,
            uv_scale_per_m: 0.28,
            triplanar_cliff: false,
            albedo_tex: None,
        },
        TerrainSplatLayerSpec {
            name: "high_peak_snow".into(),
            base_color_rgb: [0.86, 0.90, 0.95],
            roughness: 0.54,
            metallic: 0.0,
            intrinsic_height_bias: 0.56,
            uv_scale_per_m: 0.22,
            triplanar_cliff: false,
            albedo_tex: None,
        },
        TerrainSplatLayerSpec {
            name: "packed_dirt_trail".into(),
            base_color_rgb: [0.29, 0.23, 0.16],
            roughness: 0.86,
            metallic: 0.0,
            intrinsic_height_bias: 0.30,
            uv_scale_per_m: 0.35,
            triplanar_cliff: false,
            albedo_tex: None,
        },
        TerrainSplatLayerSpec {
            name: "riverbed_wet_cobble".into(),
            base_color_rgb: [0.20, 0.21, 0.22],
            roughness: 0.38,
            metallic: 0.05,
            intrinsic_height_bias: 0.60,
            uv_scale_per_m: 0.42,
            triplanar_cliff: false,
            albedo_tex: None,
        },
    ]
}

/// 8-channel `unorm8` PBR splat weight texel (`8` bytes/texel, sums to `255`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SplatWeights8(pub [u8; MAX_SPLAT_LAYERS]);

impl Default for SplatWeights8 {
    fn default() -> Self {
        Self([255, 0, 0, 0, 0, 0, 0, 0])
    }
}

impl SplatWeights8 {
    /// Evaluates crisp **height-modulated PBR splat blending** across all 8 layers (`TDD-007` v2.1).
    ///
    /// `sharpness` in `[0.05, 0.50]` controls crevice transition crispness (`0.18` default).
    pub fn evaluate_height_blended(
        self,
        palette: &[TerrainSplatLayerSpec; MAX_SPLAT_LAYERS],
        micro_heights: [f32; MAX_SPLAT_LAYERS],
        sharpness: f32,
    ) -> ([f32; 3], f32, f32) {
        let depth = sharpness.clamp(0.02, 1.0);
        let mut raw = [0.0f32; MAX_SPLAT_LAYERS];
        let mut peak = f32::NEG_INFINITY;

        for i in 0..MAX_SPLAT_LAYERS {
            let w = self.0[i] as f32 / 255.0;
            if w <= 1e-4 {
                raw[i] = -100.0;
                continue;
            }
            let h = palette[i].intrinsic_height_bias + micro_heights[i] * 0.5;
            let score = w + h;
            raw[i] = score;
            if score > peak {
                peak = score;
            }
        }

        let floor_cut = peak - depth;
        let mut weights = [0.0f32; MAX_SPLAT_LAYERS];
        let mut sum = 0.0f32;
        for i in 0..MAX_SPLAT_LAYERS {
            let b = (raw[i] - floor_cut).max(0.0);
            weights[i] = b;
            sum += b;
        }
        if sum <= 1e-6 {
            return (
                palette[0].base_color_rgb,
                palette[0].roughness,
                palette[0].metallic,
            );
        }

        let inv = 1.0 / sum;
        let mut albedo = [0.0f32; 3];
        let mut rough = 0.0f32;
        let mut metal = 0.0f32;
        for i in 0..MAX_SPLAT_LAYERS {
            let nw = weights[i] * inv;
            albedo[0] += palette[i].base_color_rgb[0] * nw;
            albedo[1] += palette[i].base_color_rgb[1] * nw;
            albedo[2] += palette[i].base_color_rgb[2] * nw;
            rough += palette[i].roughness * nw;
            metal += palette[i].metallic * nw;
        }
        (albedo, rough, metal)
    }

    /// Blends `target_layer` (`0..8`) toward `255` by `alpha` (`0.0..=1.0`) while renormalizing sum to `255`.
    pub fn paint_layer(&mut self, target_layer: usize, alpha: f32) {
        let idx = target_layer.min(MAX_SPLAT_LAYERS - 1);
        let a = alpha.clamp(0.0, 1.0);
        let mut f = [0.0f32; MAX_SPLAT_LAYERS];
        let mut sum = 0.0f32;
        for i in 0..MAX_SPLAT_LAYERS {
            let cur = self.0[i] as f32 / 255.0;
            let next = if i == idx {
                cur + (1.0 - cur) * a
            } else {
                cur * (1.0 - a)
            };
            f[i] = next.max(0.0);
            sum += f[i];
        }
        if sum <= 1e-6 {
            self.0 = [0; MAX_SPLAT_LAYERS];
            self.0[idx] = 255;
            return;
        }
        let mut acc_u8 = 0u16;
        for i in 0..MAX_SPLAT_LAYERS {
            let q = ((f[i] / sum) * 255.0).round().clamp(0.0, 255.0) as u8;
            self.0[i] = q;
            acc_u8 += q as u16;
        }
        // Keep exact 255 sum on dominant channel
        if acc_u8 != 255 {
            let diff = 255i16 - (acc_u8 as i16);
            self.0[idx] = (self.0[idx] as i16 + diff).clamp(0, 255) as u8;
        }
    }
}

fn default_dag_height_m() -> f32 {
    20.0
}

fn default_dag_seed() -> u64 {
    2026
}

/// Procedural + painted biome scatter rule for a tree or foliage species (`TDD-007` v2.1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FoliageScatterRule {
    pub layer_id: String,
    pub archetype_id: String,
    pub tree_preset: Option<BotanicalTreePreset>,
    /// Canonical reference height (m) when cooking this species' `VoxelNaniteClusterDag`.
    #[serde(default = "default_dag_height_m")]
    pub dag_height_m: f32,
    /// Deterministic botanical seed when cooking this species' `VoxelNaniteClusterDag`.
    #[serde(default = "default_dag_seed")]
    pub dag_seed: u64,
    /// Mean grid spacing in meters (`e.g. 5.5m` for dense spruce forest, `1.2m` for shrubs/ferns).
    pub spacing_m: f32,
    pub min_scale: f32,
    pub max_scale: f32,
    pub min_slope_deg: f32,
    pub max_slope_deg: f32,
    pub min_altitude_m: f32,
    pub max_altitude_m: f32,
    pub min_moisture: f32,
    pub max_moisture: f32,
    /// Optional preferred splat layer index (`0..8`) whose weight boosts spawn probability.
    pub preferred_splat_layer: Option<u8>,
    /// Align instance up-axis partially (`0.0 = vertical trunk`, `1.0 = surface normal`).
    pub normal_align: f32,
}

impl Default for FoliageScatterRule {
    fn default() -> Self {
        Self {
            layer_id: "kovir_alpine_spruce".into(),
            archetype_id: "tree_alpine_spruce".into(),
            tree_preset: Some(BotanicalTreePreset::AlpineSpruce),
            dag_height_m: 20.0,
            dag_seed: 2026,
            spacing_m: 6.0,
            min_scale: 0.80,
            max_scale: 1.35,
            min_slope_deg: 0.0,
            max_slope_deg: 36.0,
            min_altitude_m: -50.0,
            max_altitude_m: 420.0,
            min_moisture: 0.15,
            max_moisture: 1.0,
            preferred_splat_layer: Some(1),
            normal_align: 0.08,
        }
    }
}

/// Band-2 `256m` distant horizon canopy HLOD cell descriptor (`> horizon_hlod_start_m`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HorizonVistaSpec {
    pub cell_xz: [i32; 2],
    pub base_elevation_m: f32,
    pub canopy_density: f32,
}

/// Deterministic `256m` tile synthesis recipe for git-friendly `world/terrain/landscape.ron` authoring.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TerrainTileGenerator {
    Flat {
        base_height_m: f32,
    },
    ProceduralAlpine {
        relief_scale_m: f32,
    },
    AlpinePassValley {
        pass_floor_m: f32,
        ridge_height_m: f32,
        valley_half_width_m: f32,
        snowline_m: f32,
    },
    SunlitForestGlade {
        glade_floor_m: f32,
        rim_hill_height_m: f32,
        glade_radius_m: f32,
        stream_depth_m: f32,
    },
}

/// Declarative `256m` cell entry inside [`TerrainLandscapeManifest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainTileRecipe {
    pub cell_xz: [i32; 2],
    pub generator: TerrainTileGenerator,
}

fn default_landscape_seed() -> u64 {
    0x5A61_77A4_2026_0007
}

/// Project-authored landscape manifest (`world/terrain/landscape.ron` or `configs/terrain.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainLandscapeManifest {
    #[serde(default = "default_landscape_seed")]
    pub world_seed: u64,
    #[serde(default)]
    pub splat_palette: Vec<TerrainSplatLayerSpec>,
    #[serde(default)]
    pub scatter_rules: Vec<FoliageScatterRule>,
    #[serde(default)]
    pub voxel_distance_config: VoxelDistanceConfig,
    #[serde(default)]
    pub tiles: Vec<TerrainTileRecipe>,
    #[serde(default)]
    pub sculpt_strokes: Vec<TerrainBrushStroke>,
    #[serde(default)]
    pub horizon_vista_cells: Vec<HorizonVistaSpec>,
}

/// Single `256m x 256m` `WorldCell`-aligned terrain tile (`257x257` shared-border heightgrid + 8-layer splatmap).
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainCellTile {
    pub cell_xz: [i32; 2],
    pub min_height_m: f32,
    pub max_height_m: f32,
    /// `257 x 257` row-major (`iz * 257 + ix`) elevations in meters (`[-128..+128]` local X & Z).
    pub heights_m: Vec<f32>,
    /// `257 x 257` 8-layer height-blended PBR splat weights.
    pub splats: Vec<SplatWeights8>,
    /// `257 x 257` painted foliage density (`128` = `1.0x` neutral procedural density, `0` = cleared, `255` = `2.0x` lush).
    pub foliage_density_u8: Vec<u8>,
    /// `257 x 257` road / building / clearing exclusion mask (`0` = allowed, `255` = excluded).
    pub exclusion_mask_u8: Vec<u8>,
    pub revision: u64,
}

impl TerrainCellTile {
    pub fn new_flat(cell_xz: [i32; 2], base_height_m: f32) -> Self {
        let h = if base_height_m.is_finite() {
            base_height_m
        } else {
            0.0
        };
        Self {
            cell_xz,
            min_height_m: h,
            max_height_m: h,
            heights_m: vec![h; TERRAIN_TILE_TEXELS],
            splats: vec![SplatWeights8::default(); TERRAIN_TILE_TEXELS],
            foliage_density_u8: vec![160u8; TERRAIN_TILE_TEXELS],
            exclusion_mask_u8: vec![0u8; TERRAIN_TILE_TEXELS],
            revision: 1,
        }
    }

    /// Generates a deterministic alpine / valley terrain tile with ridges, river hollow, and auto-splatting!
    pub fn new_procedural_alpine(cell_xz: [i32; 2], world_seed: u64, relief_scale_m: f32) -> Self {
        let mut tile = Self::new_flat(cell_xz, 0.0);
        let amp = if relief_scale_m.is_finite() {
            relief_scale_m.clamp(0.0, 512.0)
        } else {
            28.0
        };
        let seed_phase = ((world_seed & 0xFFFF) as f32) * 0.013;
        let ox = (cell_xz[0] as f32) * WORLD_CELL_SIZE_M;
        let oz = (cell_xz[1] as f32) * WORLD_CELL_SIZE_M;

        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;

        for iz in 0..TERRAIN_TILE_RES {
            let lz = -WORLD_CELL_HALF_M + (iz as f32);
            let wz = oz + lz;
            for ix in 0..TERRAIN_TILE_RES {
                let lx = -WORLD_CELL_HALF_M + (ix as f32);
                let wx = ox + lx;

                // Multi-octave deterministic FBM using `sag_kernel::math` (`libm`-identical across OSes!)
                let n0 = math::sin_f32(wx * 0.0085 + seed_phase)
                    * math::cos_f32(wz * 0.0079 - seed_phase * 0.7);
                let n1 = math::sin_f32(wx * 0.023 + wz * 0.019 + 1.3) * 0.45;
                let ridge = (1.0 - math::sin_f32(wx * 0.012 - wz * 0.014).abs()) * 0.55;
                let micro = math::sin_f32(wx * 0.075) * math::cos_f32(wz * 0.081) * 0.08;
                let h = (n0 * 0.55 + n1 + ridge + micro) * amp;

                let idx = iz * TERRAIN_TILE_RES + ix;
                tile.heights_m[idx] = h;
                min_h = min_h.min(h);
                max_h = max_h.max(h);
            }
        }
        tile.min_height_m = min_h;
        tile.max_height_m = max_h;
        tile.auto_assign_biome_splats(amp.max(1.0));
        tile
    }

    /// Generates a dramatic Kovir-inspired Alpine Mountain Pass valley corridor (`libm`-deterministic across OSes).
    pub fn new_alpine_pass_valley(
        cell_xz: [i32; 2],
        world_seed: u64,
        pass_floor_m: f32,
        ridge_height_m: f32,
        valley_half_width_m: f32,
        snowline_m: f32,
    ) -> Self {
        let mut tile = Self::new_flat(cell_xz, pass_floor_m);
        let seed_phase = ((world_seed & 0xFFFF) as f32) * 0.011;
        let ox = (cell_xz[0] as f32) * WORLD_CELL_SIZE_M;
        let oz = (cell_xz[1] as f32) * WORLD_CELL_SIZE_M;
        let half_w = valley_half_width_m.max(24.0);
        let ridge_amp = ridge_height_m.clamp(4.0, 512.0);

        for iz in 0..TERRAIN_TILE_RES {
            let lz = -WORLD_CELL_HALF_M + (iz as f32);
            let wz = oz + lz;
            let pass_cx = math::sin_f32(wz * 0.0055 + seed_phase) * 22.0
                + math::cos_f32(wz * 0.0115) * 7.0;
            for ix in 0..TERRAIN_TILE_RES {
                let lx = -WORLD_CELL_HALF_M + (ix as f32);
                let wx = ox + lx;
                let dx = (wx - pass_cx).abs();

                let wall_t = ((dx - half_w * 0.34) / half_w).clamp(0.0, 2.3);
                // Peaked alpine ridge crest (rises steeply above timberline into craggy snow-streaked Kovir horns!)
                let w2 = wall_t * wall_t;
                let crest_env = (w2 / (0.38 + w2 * 0.72)) * (1.26 - 0.14 * (wall_t - 1.15).max(0.0));
                let horn_a = 1.0 - math::sin_f32(wz * 0.0155 + wx * 0.0075 + seed_phase).abs();
                let horn_b = 1.0 - math::cos_f32(wx * 0.029 - wz * 0.024 + 0.85).abs();
                let arête = 1.0 - math::sin_f32(wx * 0.052 + wz * 0.041 - seed_phase * 0.7).abs();
                let arête_fine = 1.0 - math::cos_f32(wx * 0.145 + wz * 0.118 + 0.4).abs();
                let couloir_gully = math::sin_f32(wz * 0.058 + wx * 0.021 + seed_phase * 1.6);
                let crag_micro = (arête * arête * 7.8 - 2.4)
                    + (1.0 - math::cos_f32(wx * 0.115 - wz * 0.098).abs()) * 3.4
                    + (arête_fine * arête_fine * 1.8 - 0.5);
                let ridge_shape = 0.42
                    + 0.72 * horn_a * horn_a
                    + 0.42 * horn_b * horn_b
                    + 0.18 * couloir_gully;

                // Distant northern Kovir massif backdrop (`wz < -185m`) framing the horizon behind the gatehouse!
                let north_t = ((-wz - 185.0) / 135.0).clamp(0.0, 1.45);
                let north_horn = 1.0 - math::sin_f32(wx * 0.018 + 0.55).abs();
                let north_spur = 1.0 - math::cos_f32(wx * 0.037 - wz * 0.015).abs();
                let north_crag = 1.0 - math::sin_f32(wx * 0.078 + wz * 0.034 - 0.9).abs();
                let north_massif = north_t * north_t / (0.44 + north_t * north_t * 0.80)
                    * ridge_amp
                    * (0.44 + 0.66 * north_horn * north_horn + 0.30 * north_spur + 0.16 * north_crag * north_crag);

                let grade = math::sin_f32(wz * 0.0036) * 4.0 - wz * 0.010;
                let wall_elev = (crest_env * ridge_amp * ridge_shape).max(north_massif);
                let crag_mask = ((wall_elev / ridge_amp.max(8.0)) * 1.65).clamp(0.0, 1.0);
                let h = pass_floor_m + grade + wall_elev + crag_micro * crag_mask;

                let idx = iz * TERRAIN_TILE_RES + ix;
                tile.heights_m[idx] = h;
            }
        }
        tile.recompute_bounds();
        tile.auto_assign_biome_splats(snowline_m.max(24.0));

        // Carve mountain pass road & clear road corridor from tree scatter
        for iz in 0..TERRAIN_TILE_RES {
            let wz = oz - WORLD_CELL_HALF_M + (iz as f32);
            let pass_cx = math::sin_f32((wz + 26.0) * 0.0065) * 4.5;
            for ix in 0..TERRAIN_TILE_RES {
                let wx = ox - WORLD_CELL_HALF_M + (ix as f32);
                let dx = (wx - pass_cx).abs();
                let idx = iz * TERRAIN_TILE_RES + ix;
                if dx < 7.5 {
                    let road_t = (1.0 - dx / 7.5).clamp(0.0, 1.0);
                    tile.splats[idx].paint_layer(6, (road_t * 0.88).clamp(0.0, 0.85));
                    if dx < 3.6 {
                        tile.splats[idx].paint_layer(7, ((1.0 - dx / 3.6) * 0.55).clamp(0.0, 0.60));
                    }
                    tile.exclusion_mask_u8[idx] =
                        ((road_t * 255.0).round().clamp(0.0, 255.0)) as u8;
                } else {
                    // Dense sub-alpine forest on valley flanks; thins cleanly at timberline below bare granite & snow!
                    let h = tile.heights_m[idx];
                    let treeline_fade =
                        (1.0 - ((h - snowline_m * 0.62) / (snowline_m * 0.24)).clamp(0.0, 1.0))
                            .clamp(0.0, 1.0);
                    tile.foliage_density_u8[idx] = (196.0 * treeline_fade).round() as u8;
                }
            }
        }
        tile
    }

    /// Generates a lush sunlit old-growth forest valley with central glade clearing, meandering stream bed,
    /// and rolling forested hills (`libm`-deterministic across OSes).
    pub fn new_sunlit_forest_glade(
        cell_xz: [i32; 2],
        world_seed: u64,
        glade_floor_m: f32,
        rim_hill_height_m: f32,
        glade_radius_m: f32,
        stream_depth_m: f32,
    ) -> Self {
        let mut tile = Self::new_flat(cell_xz, glade_floor_m);
        let seed_phase = ((world_seed & 0xFFFF) as f32) * 0.017;
        let ox = (cell_xz[0] as f32) * WORLD_CELL_SIZE_M;
        let oz = (cell_xz[1] as f32) * WORLD_CELL_SIZE_M;
        let glade_r = glade_radius_m.max(16.0);
        let rim_amp = rim_hill_height_m.clamp(2.0, 256.0);

        for iz in 0..TERRAIN_TILE_RES {
            let wz = oz - WORLD_CELL_HALF_M + (iz as f32);
            let stream_cx = 20.0
                + math::sin_f32(wz * 0.018 + seed_phase) * 11.0
                + math::cos_f32(wz * 0.008) * 4.5;
            for ix in 0..TERRAIN_TILE_RES {
                let wx = ox - WORLD_CELL_HALF_M + (ix as f32);
                let r = math::sqrt_f32(wx * wx + wz * wz);
                let basin_t = ((r - glade_r) / 240.0).clamp(0.0, 2.4);

                let fbm0 = math::sin_f32(wx * 0.0075 + seed_phase)
                    * math::cos_f32(wz * 0.0082 - seed_phase * 0.5);
                let fbm1 = math::sin_f32(wx * 0.019 + wz * 0.017 + 1.1) * 0.45;
                let ridge = (1.0 - math::sin_f32(wx * 0.011 - wz * 0.013).abs()) * 0.42;
                let knoll_fade = ((r - glade_r * 0.45) / glade_r).clamp(0.08, 1.0);
                let stream_d = (wx - stream_cx).abs();
                let stream_cut = if stream_d < 5.5 {
                    let st = 1.0 - stream_d / 5.5;
                    st * st * stream_depth_m.max(0.0)
                } else {
                    0.0
                };

                let h = glade_floor_m
                    + basin_t * basin_t * 0.48 * rim_amp * (0.72 + 0.45 * ridge + 0.25 * fbm0)
                    + (fbm0 * 2.8 + fbm1 * 2.2) * knoll_fade
                    - stream_cut;
                let idx = iz * TERRAIN_TILE_RES + ix;
                tile.heights_m[idx] = h;
            }
        }
        tile.recompute_bounds();
        tile.auto_assign_biome_splats(rim_amp * 2.4 + 80.0);

        for iz in 0..TERRAIN_TILE_RES {
            let wz = oz - WORLD_CELL_HALF_M + (iz as f32);
            let stream_cx = 20.0
                + math::sin_f32(wz * 0.018 + seed_phase) * 11.0
                + math::cos_f32(wz * 0.008) * 4.5;
            let trail_cx = -10.0
                + math::sin_f32(wz * 0.038 + 0.8) * 7.5
                + math::cos_f32(wz * 0.095) * 2.4;
            for ix in 0..TERRAIN_TILE_RES {
                let wx = ox - WORLD_CELL_HALF_M + (ix as f32);
                let edge_warp = math::sin_f32(wx * 0.08 + wz * 0.07) * 3.8
                    + math::cos_f32(wx * 0.17 - wz * 0.15) * 1.6;
                let r = math::sqrt_f32(wx * wx + wz * wz) + edge_warp;
                let stream_d = (wx - stream_cx).abs() + edge_warp * 0.18;
                let trail_d = (wx - trail_cx).abs() + edge_warp * 0.25;
                let idx = iz * TERRAIN_TILE_RES + ix;

                // Rich forest humus & pine needles beneath canopy outside sunlit meadow glade
                if r > glade_r * 0.56 {
                    let forest_t = ((r - glade_r * 0.56) / (glade_r * 0.50)).clamp(0.0, 1.0);
                    tile.splats[idx].paint_layer(1, forest_t * 0.74);
                    let needle_patch =
                        (math::sin_f32(wx * 0.065 + wz * 0.057) * 0.5 + 0.5) * forest_t;
                    tile.splats[idx].paint_layer(2, needle_patch * 0.58);
                    tile.foliage_density_u8[idx] =
                        (155.0 + 70.0 * forest_t).round().clamp(0.0, 255.0) as u8;
                } else {
                    // Sunlit wildflower/meadow glade clearing with organic mossy patches!
                    let moss_dapple =
                        (math::sin_f32(wx * 0.11 - wz * 0.09) * 0.5 + 0.5) * 0.42;
                    tile.splats[idx].paint_layer(1, moss_dapple);
                    let clear_t = (1.0 - r / (glade_r * 0.56)).clamp(0.0, 1.0);
                    tile.exclusion_mask_u8[idx] =
                        (clear_t * 225.0).round().clamp(0.0, 255.0) as u8;
                    tile.foliage_density_u8[idx] =
                        ((1.0 - clear_t) * 90.0).round().clamp(0.0, 255.0) as u8;
                }

                if trail_d < 2.2 {
                    let tt = (1.0 - trail_d / 2.2).clamp(0.0, 1.0);
                    tile.splats[idx].paint_layer(6, tt * 0.55);
                    tile.exclusion_mask_u8[idx] =
                        tile.exclusion_mask_u8[idx].max((tt * 200.0).round() as u8);
                }

                if stream_d < 5.4 {
                    let st = (1.0 - stream_d / 5.4).clamp(0.0, 1.0);
                    tile.splats[idx].paint_layer(4, st * 0.62);
                    if stream_d < 3.2 {
                        tile.splats[idx]
                            .paint_layer(7, ((1.0 - stream_d / 3.2) * 0.94).clamp(0.0, 0.96));
                    }
                    tile.exclusion_mask_u8[idx] =
                        tile.exclusion_mask_u8[idx].max((st * 255.0).round() as u8);
                }
            }
        }
        tile
    }

    pub fn recompute_bounds(&mut self) {
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for &h in &self.heights_m {
            let sh = if h.is_finite() { h } else { 0.0 };
            min_h = min_h.min(sh);
            max_h = max_h.max(sh);
        }
        if !min_h.is_finite() {
            min_h = 0.0;
            max_h = 0.0;
        }
        self.min_height_m = min_h;
        self.max_height_m = max_h;
    }

    /// Assigns realistic 8-layer PBR splat weights from slope, altitude, and concavity moisture.
    pub fn auto_assign_biome_splats(&mut self, snowline_m: f32) {
        let snow_h = snowline_m.max(12.0);
        for iz in 0..TERRAIN_TILE_RES {
            for ix in 0..TERRAIN_TILE_RES {
                let idx = iz * TERRAIN_TILE_RES + ix;
                let h = self.heights_m[idx];
                let n = self.grid_normal(ix, iz);
                let slope_cos = n.y.clamp(0.0, 1.0);
                let moisture = self.grid_moisture(ix, iz);

                let mut w = SplatWeights8([255, 0, 0, 0, 0, 0, 0, 0]);
                // Forest humus in moist midlands
                if moisture > 0.45 {
                    w.paint_layer(1, ((moisture - 0.45) * 1.6).clamp(0.0, 0.85));
                }
                // Scree & talus aprons on moderate slopes
                if slope_cos < 0.85 {
                    w.paint_layer(4, ((0.85 - slope_cos) * 4.2).clamp(0.0, 0.72));
                }
                // Exposed Kovir granite cliff rock on steep mountain faces
                if slope_cos < 0.76 {
                    w.paint_layer(3, ((0.76 - slope_cos) * 4.8).clamp(0.0, 1.0));
                }
                // High-altitude snow on alpine ledges, ridges, and concave couloir gullies
                // (steep vertical granite faces shed snow cleanly, revealing dark craggy rock!)
                let gully_catch = ((moisture - 0.52) * 1.6).clamp(0.0, 0.26);
                let eff_slope = slope_cos + gully_catch;
                if h > snow_h * 0.60 && eff_slope > 0.65 {
                    let alt_t = ((h - snow_h * 0.60) / (snow_h * 0.32)).clamp(0.0, 0.94);
                    let ledge_t = ((eff_slope - 0.65) / 0.25).clamp(0.0, 1.0);
                    w.paint_layer(5, (alt_t * ledge_t).clamp(0.0, 0.92));
                }
                self.splats[idx] = w;
            }
        }
    }

    #[inline]
    pub fn grid_normal(&self, ix: usize, iz: usize) -> Vec3 {
        let x0 = ix.saturating_sub(1);
        let x1 = (ix + 1).min(TERRAIN_TILE_RES - 1);
        let z0 = iz.saturating_sub(1);
        let z1 = (iz + 1).min(TERRAIN_TILE_RES - 1);
        let hl = self.heights_m[iz * TERRAIN_TILE_RES + x0];
        let hr = self.heights_m[iz * TERRAIN_TILE_RES + x1];
        let hd = self.heights_m[z0 * TERRAIN_TILE_RES + ix];
        let hu = self.heights_m[z1 * TERRAIN_TILE_RES + ix];
        let dx = (x1 - x0).max(1) as f32;
        let dz = (z1 - z0).max(1) as f32;
        Vec3::new((hl - hr) / dx, 1.0, (hd - hu) / dz).normalize_or_zero()
    }

    #[inline]
    pub fn grid_moisture(&self, ix: usize, iz: usize) -> f32 {
        let h_c = self.heights_m[iz * TERRAIN_TILE_RES + ix];
        let x0 = ix.saturating_sub(2);
        let x1 = (ix + 2).min(TERRAIN_TILE_RES - 1);
        let z0 = iz.saturating_sub(2);
        let z1 = (iz + 2).min(TERRAIN_TILE_RES - 1);
        let h_avg = 0.25
            * (self.heights_m[iz * TERRAIN_TILE_RES + x0]
                + self.heights_m[iz * TERRAIN_TILE_RES + x1]
                + self.heights_m[z0 * TERRAIN_TILE_RES + ix]
                + self.heights_m[z1 * TERRAIN_TILE_RES + ix]);
        // Concave hollows (`h_avg > h_c`) retain higher soil moisture!
        let concavity = (h_avg - h_c) * 0.35;
        let river_splat = self.splats[iz * TERRAIN_TILE_RES + ix].0[7] as f32 / 255.0;
        (0.50 + concavity + river_splat * 0.45).clamp(0.0, 1.0)
    }

    /// Bilinearly samples height (`m`) and surface normal at cell-local `(lx, lz)` in `[-128.0, +128.0]`.
    pub fn sample_local_height_and_normal(&self, lx: f32, lz: f32) -> (f32, Vec3) {
        let gx = (lx + WORLD_CELL_HALF_M).clamp(0.0, (TERRAIN_TILE_RES - 1) as f32);
        let gz = (lz + WORLD_CELL_HALF_M).clamp(0.0, (TERRAIN_TILE_RES - 1) as f32);
        let ix0 = (gx.floor() as usize).min(TERRAIN_TILE_RES - 2);
        let iz0 = (gz.floor() as usize).min(TERRAIN_TILE_RES - 2);
        let fx = (gx - ix0 as f32).clamp(0.0, 1.0);
        let fz = (gz - iz0 as f32).clamp(0.0, 1.0);

        let h00 = self.heights_m[iz0 * TERRAIN_TILE_RES + ix0];
        let h10 = self.heights_m[iz0 * TERRAIN_TILE_RES + ix0 + 1];
        let h01 = self.heights_m[(iz0 + 1) * TERRAIN_TILE_RES + ix0];
        let h11 = self.heights_m[(iz0 + 1) * TERRAIN_TILE_RES + ix0 + 1];

        let hx0 = h00 + (h10 - h00) * fx;
        let hx1 = h01 + (h11 - h01) * fx;
        let h = hx0 + (hx1 - hx0) * fz;

        let dh_dx = (h10 - h00) * (1.0 - fz) + (h11 - h01) * fz;
        let dh_dz = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx;
        let normal = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero();
        (h, normal)
    }

    /// Quantizes `heights_m` into `257x257` `R16Unorm` texels (`[min_height_m..max_height_m]`) for GPU clipmap upload & `.sagter` CAS storage.
    pub fn encode_r16_unorm_heights(&self) -> Vec<u16> {
        let span = (self.max_height_m - self.min_height_m).max(1e-4);
        self.heights_m
            .iter()
            .map(|&h| {
                let t = ((h - self.min_height_m) / span).clamp(0.0, 1.0);
                (t * 65535.0).round() as u16
            })
            .collect()
    }

    /// Encodes this `TerrainCellTile` into deterministic `.sagter` binary bytes.
    pub fn to_sagter_bytes(&self) -> Vec<u8> {
        let r16 = self.encode_r16_unorm_heights();
        let mut out = Vec::with_capacity(64 + TERRAIN_TILE_TEXELS * 12);
        out.extend_from_slice(SAGTER_MAGIC);
        out.extend_from_slice(&self.cell_xz[0].to_le_bytes());
        out.extend_from_slice(&self.cell_xz[1].to_le_bytes());
        out.extend_from_slice(&self.min_height_m.to_le_bytes());
        out.extend_from_slice(&self.max_height_m.to_le_bytes());
        out.extend_from_slice(&self.revision.to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&r16));
        out.extend_from_slice(bytemuck::cast_slice(&self.splats));
        out.extend_from_slice(&self.foliage_density_u8);
        out.extend_from_slice(&self.exclusion_mask_u8);
        out
    }

    /// Decodes a `.sagter` binary payload back into a [`TerrainCellTile`].
    pub fn from_sagter_bytes(bytes: &[u8]) -> Result<Self, TerrainError> {
        let expected_len = 32 + TERRAIN_TILE_TEXELS * (2 + 8 + 1 + 1);
        if bytes.len() != expected_len || &bytes[..8] != SAGTER_MAGIC {
            return Err(TerrainError::InvalidBinary(format!(
                "expected {} bytes with SAGTER02 header, got {} bytes",
                expected_len,
                bytes.len()
            )));
        }
        let cx = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let cz = i32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let min_h = f32::from_bits(u32::from_le_bytes(bytes[16..20].try_into().unwrap()));
        let max_h = f32::from_bits(u32::from_le_bytes(bytes[20..24].try_into().unwrap()));
        let revision = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        if !min_h.is_finite() || !max_h.is_finite() || max_h < min_h {
            return Err(TerrainError::InvalidBinary("non-finite height range".into()));
        }

        let mut cursor = 32usize;
        let r16_bytes = TERRAIN_TILE_TEXELS * 2;
        let span = max_h - min_h;
        let mut heights_m = Vec::with_capacity(TERRAIN_TILE_TEXELS);
        for pair in bytes[cursor..cursor + r16_bytes].as_chunks::<2>().0 {
            let q = u16::from_le_bytes(*pair) as f32 / 65535.0;
            heights_m.push(min_h + q * span);
        }
        cursor += r16_bytes;

        let splat_bytes = TERRAIN_TILE_TEXELS * MAX_SPLAT_LAYERS;
        let mut splats = vec![SplatWeights8::default(); TERRAIN_TILE_TEXELS];
        bytemuck::cast_slice_mut(&mut splats).copy_from_slice(&bytes[cursor..cursor + splat_bytes]);
        cursor += splat_bytes;

        let foliage_density_u8 = bytes[cursor..cursor + TERRAIN_TILE_TEXELS].to_vec();
        cursor += TERRAIN_TILE_TEXELS;
        let exclusion_mask_u8 = bytes[cursor..cursor + TERRAIN_TILE_TEXELS].to_vec();

        Ok(Self {
            cell_xz: [cx, cz],
            min_height_m: min_h,
            max_height_m: max_h,
            heights_m,
            splats,
            foliage_density_u8,
            exclusion_mask_u8,
            revision,
        })
    }
}

/// Sculpt / paint brush operation kind matching `sag_bus::TerrainBusOpKind` (`TDD-002` / `TDD-007`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TerrainSculptKind {
    RaiseLower,
    Flatten,
    Smooth,
    PaintSplatLayer,
    PaintFoliageDensity,
    PaintExclusionMask,
    CraterDeform,
}

/// Decoded live terrain brush stroke or road/clearing exclusion edit.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainBrushStroke {
    pub center_xz: [f32; 2],
    pub radius_m: f32,
    pub strength: f32,
    pub target_height_m: f32,
    pub splat_layer: u8,
    pub kind: TerrainSculptKind,
}

impl TerrainBrushStroke {
    /// Encodes into the compact 17-byte binary wire payload used by `BusOp::SculptTerrainOrFoliage` (`sag-director`).
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(21);
        out.extend_from_slice(&self.center_xz[0].to_le_bytes());
        out.extend_from_slice(&self.center_xz[1].to_le_bytes());
        out.extend_from_slice(&self.radius_m.to_le_bytes());
        out.extend_from_slice(&self.strength.to_le_bytes());
        out.push(self.splat_layer);
        out.extend_from_slice(&self.target_height_m.to_le_bytes());
        out
    }

    /// Decodes a `BusOp::SculptTerrainOrFoliage` payload:
    /// - Empty `[]`: cell-wide default stroke centered on `fallback_cell` (`r = 32m`, `strength = 1.0`, `target = 0.0`)
    /// - `16..=21` bytes: binary `[cx_f32, cz_f32, radius_f32, strength_f32, splat_layer_u8?, target_h_f32?]`
    /// - UTF-8 RON text: serialized `TerrainBrushStroke`
    pub fn decode_bus_payload(
        fallback_cell: [i32; 2],
        kind: TerrainSculptKind,
        payload: &[u8],
    ) -> Result<Self, TerrainError> {
        if payload.is_empty() {
            return Ok(Self {
                center_xz: [
                    (fallback_cell[0] as f32) * WORLD_CELL_SIZE_M,
                    (fallback_cell[1] as f32) * WORLD_CELL_SIZE_M,
                ],
                radius_m: 32.0,
                strength: 1.0,
                target_height_m: 0.0,
                splat_layer: 0,
                kind,
            });
        }
        if (16..=21).contains(&payload.len()) {
            let cx = f32::from_bits(u32::from_le_bytes(payload[0..4].try_into().unwrap()));
            let cz = f32::from_bits(u32::from_le_bytes(payload[4..8].try_into().unwrap()));
            let r = f32::from_bits(u32::from_le_bytes(payload[8..12].try_into().unwrap()));
            let s = f32::from_bits(u32::from_le_bytes(payload[12..16].try_into().unwrap()));
            let layer = payload.get(16).copied().unwrap_or(0);
            let target_h = if payload.len() >= 21 {
                f32::from_bits(u32::from_le_bytes(payload[17..21].try_into().unwrap()))
            } else {
                0.0
            };
            if !cx.is_finite() || !cz.is_finite() || !r.is_finite() || !s.is_finite() || r <= 0.0 {
                return Err(TerrainError::InvalidBrushPayload(
                    "non-finite or non-positive brush parameters".into(),
                ));
            }
            return Ok(Self {
                center_xz: [cx, cz],
                radius_m: r.clamp(0.5, 512.0),
                strength: s.clamp(-64.0, 64.0),
                target_height_m: if target_h.is_finite() { target_h } else { 0.0 },
                splat_layer: layer.min((MAX_SPLAT_LAYERS - 1) as u8),
                kind,
            });
        }
        if let Ok(text) = std::str::from_utf8(payload) {
            if let Ok(mut parsed) = ron::from_str::<TerrainBrushStroke>(text) {
                parsed.radius_m = parsed.radius_m.clamp(0.5, 512.0);
                parsed.splat_layer = parsed.splat_layer.min((MAX_SPLAT_LAYERS - 1) as u8);
                return Ok(parsed);
            }
        }
        Err(TerrainError::InvalidBrushPayload(format!(
            "unrecognized payload of {} bytes",
            payload.len()
        )))
    }
}

/// GPU Geometry Clipmap Ring descriptor (`6..=8` nested rings with smooth outer morph zones, `0` T-junction cracks).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct TerrainClipmapRingGpu {
    /// `[snapped_center_x, snapped_center_z, vertex_spacing_m, half_extent_m]`
    pub center_spacing_extent: [f32; 4],
    /// `[morph_start_m, morph_end_m, ring_index_f32, grid_vertices_per_side_f32]`
    pub morph_and_grid: [f32; 4],
}

/// Builds `ring_count` (`6..=8`) nested toroidal GPU clipmap ring descriptors snapped to exact
/// `2 * spacing` grid increments around `camera_world_xz` (`0` vertex swimming, `0` cracks).
pub fn build_clipmap_rings(
    camera_world_xz: [f32; 2],
    ring_count: usize,
    base_spacing_m: f32,
    ring_grid_quads: u32,
) -> SmallVec<[TerrainClipmapRingGpu; 8]> {
    let count = ring_count.clamp(1, 8);
    let base_s = base_spacing_m.max(0.25);
    let quads = (ring_grid_quads.clamp(16, 256) & !1) as f32;
    let cx = if camera_world_xz[0].is_finite() {
        camera_world_xz[0]
    } else {
        0.0
    };
    let cz = if camera_world_xz[1].is_finite() {
        camera_world_xz[1]
    } else {
        0.0
    };

    let mut rings = SmallVec::with_capacity(count);
    for r in 0..count {
        let spacing = base_s * ((1u32 << r) as f32);
        let snap_step = spacing * 2.0;
        let snapped_x = math::floor_f32(cx / snap_step + 0.5) * snap_step;
        let snapped_z = math::floor_f32(cz / snap_step + 0.5) * snap_step;
        let half_ext = (quads * 0.5) * spacing;
        let morph_start = half_ext * 0.78;
        let morph_end = half_ext * 0.96;
        rings.push(TerrainClipmapRingGpu {
            center_spacing_extent: [snapped_x, snapped_z, spacing, half_ext],
            morph_and_grid: [morph_start, morph_end, r as f32, quads + 1.0],
        });
    }
    rings
}

/// 48-byte GPU-ready scattered foliage / Voxel-Nanite tree instance emitted deterministically by `sag-terrain`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ScatteredFoliageInstanceGpu {
    /// `[world_x, world_y, world_z, uniform_scale]`
    pub pos_scale: [f32; 4],
    /// Unit `Quat` `[x, y, z, w]`
    pub rot_quat: [f32; 4],
    /// `[rule_index, wind_phase_u16 | stiffness_u16<<16, deterministic_hash, cell_packed]`
    pub meta_u32: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<ScatteredFoliageInstanceGpu>() == 48);

/// Multi-cell `256m` landscape manager owning heightfields, 8-layer PBR splatmaps, foliage scatter rules,
/// Voxel-Nanite distance config, and dirty Rapier collider tracking.
#[derive(Clone, Debug)]
pub struct TerrainWorld {
    pub world_seed: u64,
    pub splat_palette: [TerrainSplatLayerSpec; MAX_SPLAT_LAYERS],
    pub scatter_rules: Vec<FoliageScatterRule>,
    pub voxel_distance_config: VoxelDistanceConfig,
    pub horizon_vista_cells: Vec<HorizonVistaSpec>,
    tiles: BTreeMap<[i32; 2], TerrainCellTile>,
    dirty_physics_cells: BTreeSet<[i32; 2]>,
    scatter_cache: BTreeMap<([i32; 2], u64), Vec<ScatteredFoliageInstanceGpu>>,
}

impl Default for TerrainWorld {
    fn default() -> Self {
        Self::new(0x5A61_77A4_2026_0007)
    }
}

impl TerrainWorld {
    pub fn new(world_seed: u64) -> Self {
        Self {
            world_seed,
            splat_palette: default_alpine_splat_palette(),
            scatter_rules: vec![FoliageScatterRule::default()],
            voxel_distance_config: VoxelDistanceConfig::default(),
            horizon_vista_cells: Vec::new(),
            tiles: BTreeMap::new(),
            dirty_physics_cells: BTreeSet::new(),
            scatter_cache: BTreeMap::new(),
        }
    }

    /// Loads a [`TerrainWorld`] from a project directory:
    /// 1. Reads `<project>/world/terrain/landscape.ron` (or `<project>/configs/terrain.ron` if present),
    ///    synthesizing all declared `256m` tiles, applying deterministic `sculpt_strokes`, and configuring
    ///    multi-species Voxel-Nanite scatter rules + Band-2 `horizon_vista_cells`.
    /// 2. Overlays any persisted `.sag_cache/terrain/*.sagter` sculpted tiles if present on disk.
    /// 3. Stitches all shared tile borders (`0.0m` crack tolerance) and syncs Rapier heightfield colliders!
    pub fn load_from_project_dir(root: &Path, physics: &mut PhysicsWorld) -> Self {
        let candidates = [
            root.join("world").join("terrain").join("landscape.ron"),
            root.join("configs").join("terrain.ron"),
        ];
        let mut terrain = TerrainWorld::default();
        for mpath in &candidates {
            if mpath.is_file() {
                if let Ok(raw) = std::fs::read_to_string(mpath) {
                    if let Ok(manifest) = ron::from_str::<TerrainLandscapeManifest>(&raw) {
                        terrain.apply_landscape_manifest(manifest);
                        break;
                    }
                }
            }
        }

        let tdir = root.join(".sag_cache").join("terrain");
        if let Ok(entries) = std::fs::read_dir(&tdir) {
            let mut paths: Vec<std::path::PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case("sagter"))
                })
                .collect();
            paths.sort();
            for p in paths {
                if let Ok(bytes) = std::fs::read(&p) {
                    if let Ok(tile) = TerrainCellTile::from_sagter_bytes(&bytes) {
                        terrain.insert_tile(tile);
                    }
                }
            }
        }

        let _ = terrain.sync_dirty_cells_to_physics(physics);
        terrain
    }

    /// Applies a parsed [`TerrainLandscapeManifest`] deterministically onto `self`.
    pub fn apply_landscape_manifest(&mut self, manifest: TerrainLandscapeManifest) {
        self.world_seed = manifest.world_seed;
        let mut pal = default_alpine_splat_palette();
        for (i, layer) in manifest.splat_palette.into_iter().take(MAX_SPLAT_LAYERS).enumerate() {
            pal[i] = layer;
        }
        self.splat_palette = pal;
        if !manifest.scatter_rules.is_empty() {
            self.scatter_rules = manifest.scatter_rules;
        }
        self.voxel_distance_config = manifest.voxel_distance_config.sanitized();
        self.horizon_vista_cells = manifest.horizon_vista_cells;
        self.scatter_cache.clear();

        for recipe in manifest.tiles {
            let tile = match recipe.generator {
                TerrainTileGenerator::Flat { base_height_m } => {
                    TerrainCellTile::new_flat(recipe.cell_xz, base_height_m)
                }
                TerrainTileGenerator::ProceduralAlpine { relief_scale_m } => {
                    TerrainCellTile::new_procedural_alpine(
                        recipe.cell_xz,
                        self.world_seed,
                        relief_scale_m,
                    )
                }
                TerrainTileGenerator::AlpinePassValley {
                    pass_floor_m,
                    ridge_height_m,
                    valley_half_width_m,
                    snowline_m,
                } => TerrainCellTile::new_alpine_pass_valley(
                    recipe.cell_xz,
                    self.world_seed,
                    pass_floor_m,
                    ridge_height_m,
                    valley_half_width_m,
                    snowline_m,
                ),
                TerrainTileGenerator::SunlitForestGlade {
                    glade_floor_m,
                    rim_hill_height_m,
                    glade_radius_m,
                    stream_depth_m,
                } => TerrainCellTile::new_sunlit_forest_glade(
                    recipe.cell_xz,
                    self.world_seed,
                    glade_floor_m,
                    rim_hill_height_m,
                    glade_radius_m,
                    stream_depth_m,
                ),
            };
            self.insert_tile(tile);
        }

        for stroke in manifest.sculpt_strokes {
            self.apply_brush_stroke(stroke);
        }
    }

    #[inline]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    #[inline]
    pub fn get_tile(&self, cell_xz: [i32; 2]) -> Option<&TerrainCellTile> {
        self.tiles.get(&cell_xz)
    }

    #[inline]
    pub fn get_tile_mut(&mut self, cell_xz: [i32; 2]) -> Option<&mut TerrainCellTile> {
        self.tiles.get_mut(&cell_xz)
    }

    #[inline]
    pub fn tiles(&self) -> impl Iterator<Item = (&[i32; 2], &TerrainCellTile)> {
        self.tiles.iter()
    }

    pub fn insert_tile(&mut self, mut tile: TerrainCellTile) {
        tile.recompute_bounds();
        let cell = tile.cell_xz;
        self.tiles.insert(cell, tile);
        self.stitch_borders_around(cell);
        self.dirty_physics_cells.insert(cell);
    }

    pub fn ensure_flat_tile(&mut self, cell_xz: [i32; 2], height_m: f32) -> &mut TerrainCellTile {
        if !self.tiles.contains_key(&cell_xz) {
            self.insert_tile(TerrainCellTile::new_flat(cell_xz, height_m));
        }
        self.tiles.get_mut(&cell_xz).unwrap()
    }

    pub fn remove_tile(&mut self, cell_xz: [i32; 2], physics: Option<&mut PhysicsWorld>) -> bool {
        let existed = self.tiles.remove(&cell_xz).is_some();
        self.dirty_physics_cells.remove(&cell_xz);
        self.scatter_cache.retain(|&(c, _), _| c != cell_xz);
        if let Some(phys) = physics {
            phys.remove_terrain_heightfield(cell_xz);
        }
        existed
    }

    /// Samples exact world-space terrain height (`m`) and normal across any loaded `256m` cell (`None` if unloaded).
    pub fn sample_height_and_normal(&self, world_x: f32, world_z: f32) -> Option<(f32, Vec3)> {
        if !world_x.is_finite() || !world_z.is_finite() {
            return None;
        }
        let cx = math::floor_f32((world_x + WORLD_CELL_HALF_M) / WORLD_CELL_SIZE_M) as i32;
        let cz = math::floor_f32((world_z + WORLD_CELL_HALF_M) / WORLD_CELL_SIZE_M) as i32;
        let tile = self.tiles.get(&[cx, cz])?;
        let lx = world_x - (cx as f32) * WORLD_CELL_SIZE_M;
        let lz = world_z - (cz as f32) * WORLD_CELL_SIZE_M;
        Some(tile.sample_local_height_and_normal(lx, lz))
    }

    /// Applies a live sculpt, splat-paint, foliage-density, or road-exclusion stroke across all
    /// overlapped `256m` cells, stitching shared border texels (`0` cracks!) and marking physics dirty.
    pub fn apply_brush_stroke(&mut self, stroke: TerrainBrushStroke) -> Vec<[i32; 2]> {
        let r = stroke.radius_m.clamp(0.5, 512.0);
        let min_wx = stroke.center_xz[0] - r;
        let max_wx = stroke.center_xz[0] + r;
        let min_wz = stroke.center_xz[1] - r;
        let max_wz = stroke.center_xz[1] + r;

        let min_cx = math::floor_f32((min_wx + WORLD_CELL_HALF_M) / WORLD_CELL_SIZE_M) as i32;
        let max_cx = math::floor_f32((max_wx + WORLD_CELL_HALF_M) / WORLD_CELL_SIZE_M) as i32;
        let min_cz = math::floor_f32((min_wz + WORLD_CELL_HALF_M) / WORLD_CELL_SIZE_M) as i32;
        let max_cz = math::floor_f32((max_wz + WORLD_CELL_HALF_M) / WORLD_CELL_SIZE_M) as i32;

        // Pre-sample flatten reference height if target_height_m == 0.0 and center tile exists
        let flatten_target = if stroke.kind == TerrainSculptKind::Flatten
            && stroke.target_height_m == 0.0
        {
            self.sample_height_and_normal(stroke.center_xz[0], stroke.center_xz[1])
                .map(|(h, _)| h)
                .unwrap_or(0.0)
        } else {
            stroke.target_height_m
        };

        // Pre-sample world heights for cross-tile crack-free `Smooth` before mutating tiles
        let smooth_world_snap: Option<BTreeMap<[i32; 2], Vec<f32>>> =
            if stroke.kind == TerrainSculptKind::Smooth {
                let mut map = BTreeMap::new();
                for cz in (min_cz - 1)..=(max_cz + 1) {
                    for cx in (min_cx - 1)..=(max_cx + 1) {
                        if let Some(t) = self.tiles.get(&[cx, cz]) {
                            map.insert([cx, cz], t.heights_m.clone());
                        }
                    }
                }
                Some(map)
            } else {
                None
            };

        let sample_snap = |snap_map: &BTreeMap<[i32; 2], Vec<f32>>,
                           cell: [i32; 2],
                           ix: isize,
                           iz: isize,
                           fallback: f32|
         -> f32 {
            let mut scx = cell[0];
            let mut scz = cell[1];
            let mut six = ix;
            let mut siz = iz;
            if six < 0 {
                scx -= 1;
                six += (TERRAIN_TILE_RES - 1) as isize;
            } else if six >= TERRAIN_TILE_RES as isize {
                scx += 1;
                six -= (TERRAIN_TILE_RES - 1) as isize;
            }
            if siz < 0 {
                scz -= 1;
                siz += (TERRAIN_TILE_RES - 1) as isize;
            } else if siz >= TERRAIN_TILE_RES as isize {
                scz += 1;
                siz -= (TERRAIN_TILE_RES - 1) as isize;
            }
            snap_map
                .get(&[scx, scz])
                .map(|v| {
                    let cix = (six as usize).min(TERRAIN_TILE_RES - 1);
                    let ciz = (siz as usize).min(TERRAIN_TILE_RES - 1);
                    v[ciz * TERRAIN_TILE_RES + cix]
                })
                .unwrap_or(fallback)
        };

        let mut touched = Vec::new();
        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                let cell = [cx, cz];
                let tile = self
                    .tiles
                    .entry(cell)
                    .or_insert_with(|| TerrainCellTile::new_flat(cell, 0.0));
                let ox = (cx as f32) * WORLD_CELL_SIZE_M;
                let oz = (cz as f32) * WORLD_CELL_SIZE_M;

                let mut any_hit = false;
                for iz in 0..TERRAIN_TILE_RES {
                    let wz = oz - WORLD_CELL_HALF_M + (iz as f32);
                    let dz = wz - stroke.center_xz[1];
                    if dz.abs() > r {
                        continue;
                    }
                    for ix in 0..TERRAIN_TILE_RES {
                        let wx = ox - WORLD_CELL_HALF_M + (ix as f32);
                        let dx = wx - stroke.center_xz[0];
                        let dist_sq = dx * dx + dz * dz;
                        if dist_sq > r * r {
                            continue;
                        }
                        let dist = math::sqrt_f32(dist_sq);
                        let t = (1.0 - dist / r).clamp(0.0, 1.0);
                        // Smooth cubic Hermite brush falloff (`3t^2 - 2t^3`)
                        let weight = t * t * (3.0 - 2.0 * t);
                        let idx = iz * TERRAIN_TILE_RES + ix;
                        any_hit = true;

                        match stroke.kind {
                            TerrainSculptKind::RaiseLower => {
                                tile.heights_m[idx] += stroke.strength * weight;
                            }
                            TerrainSculptKind::Flatten => {
                                let alpha = (stroke.strength.abs() * weight).clamp(0.0, 1.0);
                                tile.heights_m[idx] +=
                                    (flatten_target - tile.heights_m[idx]) * alpha;
                            }
                            TerrainSculptKind::Smooth => {
                                if let Some(ref snap_map) = smooth_world_snap {
                                    let cur_h = tile.heights_m[idx];
                                    let ixi = ix as isize;
                                    let izi = iz as isize;
                                    let avg = 0.25
                                        * (sample_snap(snap_map, cell, ixi - 1, izi, cur_h)
                                            + sample_snap(snap_map, cell, ixi + 1, izi, cur_h)
                                            + sample_snap(snap_map, cell, ixi, izi - 1, cur_h)
                                            + sample_snap(snap_map, cell, ixi, izi + 1, cur_h));
                                    let alpha = (stroke.strength.abs() * weight).clamp(0.0, 1.0);
                                    tile.heights_m[idx] = cur_h + (avg - cur_h) * alpha;
                                }
                            }
                            TerrainSculptKind::CraterDeform => {
                                let norm_d = dist / r;
                                let bowl = if norm_d < 0.78 {
                                    -(1.0 - (norm_d / 0.78).powi(2))
                                } else {
                                    0.18 * (1.0 - ((norm_d - 0.89).abs() / 0.11).clamp(0.0, 1.0))
                                };
                                tile.heights_m[idx] += stroke.strength.abs() * bowl;
                                tile.exclusion_mask_u8[idx] =
                                    tile.exclusion_mask_u8[idx].saturating_add((weight * 255.0) as u8);
                            }
                            TerrainSculptKind::PaintSplatLayer => {
                                let alpha = (stroke.strength.abs() * weight).clamp(0.0, 1.0);
                                tile.splats[idx].paint_layer(stroke.splat_layer as usize, alpha);
                            }
                            TerrainSculptKind::PaintFoliageDensity => {
                                let cur = tile.foliage_density_u8[idx] as f32;
                                let next =
                                    (cur + stroke.strength * 128.0 * weight).clamp(0.0, 255.0);
                                tile.foliage_density_u8[idx] = next.round() as u8;
                            }
                            TerrainSculptKind::PaintExclusionMask => {
                                let cur = tile.exclusion_mask_u8[idx] as f32;
                                let next =
                                    (cur + stroke.strength * 255.0 * weight).clamp(0.0, 255.0);
                                tile.exclusion_mask_u8[idx] = next.round() as u8;
                            }
                        }
                    }
                }

                if any_hit {
                    tile.recompute_bounds();
                    tile.revision = tile.revision.wrapping_add(1);
                    touched.push(cell);
                    if matches!(
                        stroke.kind,
                        TerrainSculptKind::RaiseLower
                            | TerrainSculptKind::Flatten
                            | TerrainSculptKind::Smooth
                            | TerrainSculptKind::CraterDeform
                    ) {
                        self.dirty_physics_cells.insert(cell);
                    }
                }
            }
        }

        for &c in &touched {
            self.stitch_borders_around(c);
        }
        touched
    }

    /// Synchronizes shared edge texels across all 4 cardinal neighbors (`East`, `West`, `South`, `North`)
    /// so neighbor `257x257` tiles never exhibit heightfield or clipmap T-junction seams regardless of
    /// tile insertion order or brush origin!
    fn stitch_borders_around(&mut self, cell: [i32; 2]) {
        let [cx, cz] = cell;
        // 1. East neighbor [cx + 1, cz]: copy our ix=256 column into neighbor's ix=0 column
        if self.tiles.contains_key(&[cx + 1, cz]) {
            let edge: Vec<(f32, SplatWeights8)> = {
                let t = &self.tiles[&cell];
                (0..TERRAIN_TILE_RES)
                    .map(|iz| {
                        let i = iz * TERRAIN_TILE_RES + (TERRAIN_TILE_RES - 1);
                        (t.heights_m[i], t.splats[i])
                    })
                    .collect()
            };
            if let Some(east) = self.tiles.get_mut(&[cx + 1, cz]) {
                for (iz, (h, sp)) in edge.into_iter().enumerate() {
                    east.heights_m[iz * TERRAIN_TILE_RES] = h;
                    east.splats[iz * TERRAIN_TILE_RES] = sp;
                }
                east.recompute_bounds();
                east.revision = east.revision.wrapping_add(1);
                self.dirty_physics_cells.insert([cx + 1, cz]);
            }
        }
        // 2. West neighbor [cx - 1, cz]: copy our ix=0 column into neighbor's ix=256 column
        if self.tiles.contains_key(&[cx - 1, cz]) {
            let edge: Vec<(f32, SplatWeights8)> = {
                let t = &self.tiles[&cell];
                (0..TERRAIN_TILE_RES)
                    .map(|iz| {
                        let i = iz * TERRAIN_TILE_RES;
                        (t.heights_m[i], t.splats[i])
                    })
                    .collect()
            };
            if let Some(west) = self.tiles.get_mut(&[cx - 1, cz]) {
                for (iz, (h, sp)) in edge.into_iter().enumerate() {
                    let dst = iz * TERRAIN_TILE_RES + (TERRAIN_TILE_RES - 1);
                    west.heights_m[dst] = h;
                    west.splats[dst] = sp;
                }
                west.recompute_bounds();
                west.revision = west.revision.wrapping_add(1);
                self.dirty_physics_cells.insert([cx - 1, cz]);
            }
        }
        // 3. South +Z neighbor [cx, cz + 1]: copy our iz=256 row into neighbor's iz=0 row
        if self.tiles.contains_key(&[cx, cz + 1]) {
            let edge: Vec<(f32, SplatWeights8)> = {
                let t = &self.tiles[&cell];
                let row_off = (TERRAIN_TILE_RES - 1) * TERRAIN_TILE_RES;
                (0..TERRAIN_TILE_RES)
                    .map(|ix| (t.heights_m[row_off + ix], t.splats[row_off + ix]))
                    .collect()
            };
            if let Some(south) = self.tiles.get_mut(&[cx, cz + 1]) {
                for (ix, (h, sp)) in edge.into_iter().enumerate() {
                    south.heights_m[ix] = h;
                    south.splats[ix] = sp;
                }
                south.recompute_bounds();
                south.revision = south.revision.wrapping_add(1);
                self.dirty_physics_cells.insert([cx, cz + 1]);
            }
        }
        // 4. North -Z neighbor [cx, cz - 1]: copy our iz=0 row into neighbor's iz=256 row
        if self.tiles.contains_key(&[cx, cz - 1]) {
            let edge: Vec<(f32, SplatWeights8)> = {
                let t = &self.tiles[&cell];
                (0..TERRAIN_TILE_RES)
                    .map(|ix| (t.heights_m[ix], t.splats[ix]))
                    .collect()
            };
            if let Some(north) = self.tiles.get_mut(&[cx, cz - 1]) {
                let row_off = (TERRAIN_TILE_RES - 1) * TERRAIN_TILE_RES;
                for (ix, (h, sp)) in edge.into_iter().enumerate() {
                    north.heights_m[row_off + ix] = h;
                    north.splats[row_off + ix] = sp;
                }
                north.recompute_bounds();
                north.revision = north.revision.wrapping_add(1);
                self.dirty_physics_cells.insert([cx, cz - 1]);
            }
        }
    }

    /// Synchronizes all dirty sculpted/loaded `256m` terrain tiles into Rapier 3D heightfield colliders!
    pub fn sync_dirty_cells_to_physics(&mut self, physics: &mut PhysicsWorld) -> usize {
        let dirty: Vec<[i32; 2]> = self.dirty_physics_cells.iter().copied().collect();
        self.dirty_physics_cells.clear();
        let mut count = 0usize;
        for cell in dirty {
            if let Some(tile) = self.tiles.get(&cell) {
                if physics.upsert_terrain_heightfield(
                    cell,
                    TERRAIN_TILE_RES,
                    TERRAIN_TILE_RES,
                    &tile.heights_m,
                    [WORLD_CELL_SIZE_M, WORLD_CELL_SIZE_M],
                ) {
                    count += 1;
                }
            }
        }
        count
    }

    /// Deterministically scatters foliage & Voxel-Nanite trees for `cell_xz` according to slope,
    /// altitude, concavity moisture, splat-layer affinity, painted density, and road/clearing exclusion masks!
    pub fn scatter_foliage_for_cell(&mut self, cell_xz: [i32; 2]) -> &[ScatteredFoliageInstanceGpu] {
        let Some(tile) = self.tiles.get(&cell_xz) else {
            return &[];
        };
        let rev = tile.revision;
        let cache_key = (cell_xz, rev);
        if !self.scatter_cache.contains_key(&cache_key) {
            self.scatter_cache.retain(|&(c, _), _| c != cell_xz);
            let generated =
                scatter_cell_deterministic(tile, &self.scatter_rules, self.world_seed);
            self.scatter_cache.insert(cache_key, generated);
        }
        &self.scatter_cache[&cache_key]
    }

    /// Saves all tiles as `.sagter` files inside `dir`.
    pub fn save_all_tiles(&self, dir: &Path) -> Result<usize, TerrainError> {
        std::fs::create_dir_all(dir)?;
        for (&[cx, cz], tile) in &self.tiles {
            let path = dir.join(format!("cell_{cx}_{cz}.sagter"));
            std::fs::write(path, tile.to_sagter_bytes())?;
        }
        Ok(self.tiles.len())
    }
}

/// Pure deterministic `BLAKE3(world_seed, cell_xz, rule_idx, gx, gz)` foliage/tree scatter generator.
pub fn scatter_cell_deterministic(
    tile: &TerrainCellTile,
    rules: &[FoliageScatterRule],
    world_seed: u64,
) -> Vec<ScatteredFoliageInstanceGpu> {
    let mut out = Vec::new();
    let ox = (tile.cell_xz[0] as f32) * WORLD_CELL_SIZE_M;
    let oz = (tile.cell_xz[1] as f32) * WORLD_CELL_SIZE_M;
    let packed_cell =
        ((tile.cell_xz[0] as i16 as u16 as u32) << 16) | (tile.cell_xz[1] as i16 as u16 as u32);

    for (rule_idx, rule) in rules.iter().enumerate() {
        let spacing = rule.spacing_m.max(0.75);
        let grid_n = ((WORLD_CELL_SIZE_M / spacing).floor() as u32).clamp(1, 384);
        let step_m = WORLD_CELL_SIZE_M / (grid_n as f32);

        for gz in 0..grid_n {
            for gx in 0..grid_n {
                // Fast deterministic BLAKE3 hash per candidate slot (order-independent!)
                let mut hasher = blake3::Hasher::new();
                hasher.update(&world_seed.to_le_bytes());
                hasher.update(&tile.cell_xz[0].to_le_bytes());
                hasher.update(&tile.cell_xz[1].to_le_bytes());
                hasher.update(&(rule_idx as u32).to_le_bytes());
                hasher.update(&gx.to_le_bytes());
                hasher.update(&gz.to_le_bytes());
                let digest = hasher.finalize();
                let hb = digest.as_bytes();

                let u_jit_x = u16::from_le_bytes([hb[0], hb[1]]) as f32 / 65535.0;
                let u_jit_z = u16::from_le_bytes([hb[2], hb[3]]) as f32 / 65535.0;
                let u_prob = u16::from_le_bytes([hb[4], hb[5]]) as f32 / 65535.0;
                let u_scale = u16::from_le_bytes([hb[6], hb[7]]) as f32 / 65535.0;
                let u_yaw = u16::from_le_bytes([hb[8], hb[9]]) as f32 / 65535.0;
                let wind_phase_u16 = u16::from_le_bytes([hb[10], hb[11]]);
                let det_hash = u32::from_le_bytes([hb[12], hb[13], hb[14], hb[15]]);

                let lx = -WORLD_CELL_HALF_M + ((gx as f32) + 0.12 + u_jit_x * 0.76) * step_m;
                let lz = -WORLD_CELL_HALF_M + ((gz as f32) + 0.12 + u_jit_z * 0.76) * step_m;
                let ix = ((lx + WORLD_CELL_HALF_M).round() as usize).min(TERRAIN_TILE_RES - 1);
                let iz = ((lz + WORLD_CELL_HALF_M).round() as usize).min(TERRAIN_TILE_RES - 1);
                let tex_idx = iz * TERRAIN_TILE_RES + ix;

                // 1. Road / clearing / building exclusion mask check
                let excl = tile.exclusion_mask_u8[tex_idx];
                if excl >= 128 {
                    continue;
                }

                // 2. Painted foliage density check (`0` = cleared)
                let density_mult = (tile.foliage_density_u8[tex_idx] as f32 / 128.0)
                    * (1.0 - excl as f32 / 128.0).clamp(0.0, 1.0);
                if density_mult <= 0.02 {
                    continue;
                }

                // 3. Altitude, slope, moisture, and splat affinity rules
                let (h, normal) = tile.sample_local_height_and_normal(lx, lz);
                if h < rule.min_altitude_m || h > rule.max_altitude_m {
                    continue;
                }
                let slope_deg = normal.y.clamp(-1.0, 1.0).acos().to_degrees();
                if slope_deg < rule.min_slope_deg || slope_deg > rule.max_slope_deg {
                    continue;
                }
                let moisture = tile.grid_moisture(ix, iz);
                if moisture < rule.min_moisture || moisture > rule.max_moisture {
                    continue;
                }

                let splat_boost = match rule.preferred_splat_layer {
                    Some(layer) => {
                        let w =
                            tile.splats[tex_idx].0[(layer as usize).min(MAX_SPLAT_LAYERS - 1)] as f32
                                / 255.0;
                        0.35 + 0.65 * w
                    }
                    None => 0.85,
                };

                let spawn_prob = (density_mult * splat_boost).clamp(0.0, 1.0);
                if u_prob > spawn_prob {
                    continue;
                }

                let scale = rule.min_scale + (rule.max_scale - rule.min_scale) * u_scale;
                let yaw = u_yaw * std::f32::consts::TAU;
                let yaw_q = Quat::from_rotation_y(yaw);
                let up_blended = Vec3::Y
                    .lerp(normal, rule.normal_align.clamp(0.0, 1.0))
                    .normalize_or_zero();
                let tilt_q = Quat::from_rotation_arc(Vec3::Y, up_blended);
                let rot = (tilt_q * yaw_q).normalize();

                let stiffness_u16 = ((0.55 + 0.35 * (1.0 / scale.max(0.25)).clamp(0.0, 1.0)) * 65535.0)
                    .round() as u16;
                let packed_wind = (wind_phase_u16 as u32) | ((stiffness_u16 as u32) << 16);

                out.push(ScatteredFoliageInstanceGpu {
                    pos_scale: [ox + lx, h, oz + lz, scale],
                    rot_quat: rot.to_array(),
                    meta_u32: [rule_idx as u32, packed_wind, det_hash, packed_cell],
                });
            }
        }
    }

    // Keep Vec2 referenced in clippy-clean math if needed
    let _ = Vec2::ZERO;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_sculpt_stitch_sagter_roundtrip_and_rapier_sync() {
        let mut terrain = TerrainWorld::new(12345);
        terrain.insert_tile(TerrainCellTile::new_flat([0, 0], 0.0));
        terrain.insert_tile(TerrainCellTile::new_flat([1, 0], 0.0));

        // Sculpt a hill centered right on the shared x = +128.0m border between cell [0,0] and [1,0]!
        let touched = terrain.apply_brush_stroke(TerrainBrushStroke {
            center_xz: [128.0, 0.0],
            radius_m: 24.0,
            strength: 8.0,
            target_height_m: 0.0,
            splat_layer: 0,
            kind: TerrainSculptKind::RaiseLower,
        });
        assert_eq!(touched.len(), 2);

        // Shared border texels MUST match to 0.0m crack tolerance!
        let t0 = terrain.get_tile([0, 0]).unwrap();
        let t1 = terrain.get_tile([1, 0]).unwrap();
        for iz in 0..TERRAIN_TILE_RES {
            let h_east_of_0 = t0.heights_m[iz * TERRAIN_TILE_RES + (TERRAIN_TILE_RES - 1)];
            let h_west_of_1 = t1.heights_m[iz * TERRAIN_TILE_RES];
            assert!(
                (h_east_of_0 - h_west_of_1).abs() < 1e-6,
                "border seam mismatch at iz={iz}: {h_east_of_0} vs {h_west_of_1}"
            );
        }

        // Verify .sagter binary round-trip preserves quantized elevations & 8-layer splatmaps
        let bytes = t0.to_sagter_bytes();
        let decoded = TerrainCellTile::from_sagter_bytes(&bytes).expect("decode .sagter");
        assert_eq!(decoded.cell_xz, [0, 0]);
        assert!((decoded.max_height_m - 8.0).abs() < 1e-3);

        // Sync dirty cells to Rapier PhysicsWorld & raycast at the sculpted border peak (x = 128, z = 0)
        let mut phys = PhysicsWorld::new();
        let synced = terrain.sync_dirty_cells_to_physics(&mut phys);
        assert_eq!(synced, 2);
        let hit = phys
            .raycast(Vec3::new(128.0, 30.0, 0.0), Vec3::NEG_Y, 60.0)
            .expect("raycast must hit sculpted border peak");
        assert!((hit.point.y - 8.0).abs() < 0.05, "hit y={}", hit.point.y);
    }

    #[test]
    fn height_blended_8_layer_splat_and_exclusion_masked_foliage_scatter() {
        let mut terrain = TerrainWorld::new(999);
        terrain.insert_tile(TerrainCellTile::new_procedural_alpine([0, 0], 999, 32.0));

        // Test 8-layer height-modulated splat weight evaluation
        let mut weights = SplatWeights8([128, 0, 0, 127, 0, 0, 0, 0]);
        let (albedo_rock_hi, _, _) = weights.evaluate_height_blended(
            &terrain.splat_palette,
            [0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0],
            0.15,
        );
        // Layer 3 (granite rock, intrinsic_height_bias=0.88 + micro 0.45) must dominate grass in crevices!
        assert!(albedo_rock_hi[0] > 0.30);
        weights.paint_layer(5, 1.0);
        assert_eq!(weights.0[5], 255);

        let before_count = terrain.scatter_foliage_for_cell([0, 0]).len();
        assert!(before_count > 40, "expected dense alpine spruce scatter, got {before_count}");

        // Carve a road clearing exclusion mask across the center of cell [0, 0] (`r = 45m`)
        terrain.apply_brush_stroke(TerrainBrushStroke {
            center_xz: [0.0, 0.0],
            radius_m: 45.0,
            strength: 1.0,
            target_height_m: 0.0,
            splat_layer: 6,
            kind: TerrainSculptKind::PaintExclusionMask,
        });
        let after = terrain.scatter_foliage_for_cell([0, 0]);
        assert!(after.len() < before_count);
        for inst in after {
            let d = (inst.pos_scale[0].powi(2) + inst.pos_scale[2].powi(2)).sqrt();
            assert!(
                d > 22.0,
                "excluded clearing core must contain zero scattered trees, found tree at r={d}"
            );
        }

        // Clipmap rings must snap deterministically with strictly doubling spacing
        let rings = build_clipmap_rings([13.7, -41.2], 7, 0.5, 64);
        assert_eq!(rings.len(), 7);
        assert!((rings[0].center_spacing_extent[2] - 0.5).abs() < 1e-6);
        assert!((rings[6].center_spacing_extent[2] - 32.0).abs() < 1e-6);

        // Verify 4-cardinal border stitching when inserting West/North AFTER East/South + cross-border Smooth!
        let mut grid = TerrainWorld::new(77);
        grid.insert_tile(TerrainCellTile::new_flat([0, 0], 4.0));
        grid.insert_tile(TerrainCellTile::new_flat([1, 0], 10.0));
        grid.insert_tile(TerrainCellTile::new_flat([0, 1], -2.0));
        grid.apply_brush_stroke(TerrainBrushStroke {
            center_xz: [128.0, 0.0],
            radius_m: 18.0,
            strength: 0.75,
            target_height_m: 0.0,
            splat_layer: 0,
            kind: TerrainSculptKind::Smooth,
        });
        let a = grid.get_tile([0, 0]).unwrap();
        let b = grid.get_tile([1, 0]).unwrap();
        let c = grid.get_tile([0, 1]).unwrap();
        for k in 0..TERRAIN_TILE_RES {
            assert!(
                (a.heights_m[k * TERRAIN_TILE_RES + (TERRAIN_TILE_RES - 1)]
                    - b.heights_m[k * TERRAIN_TILE_RES])
                    .abs()
                    < 1e-6,
                "East/West seam mismatch at k={k}"
            );
            assert!(
                (a.heights_m[(TERRAIN_TILE_RES - 1) * TERRAIN_TILE_RES + k] - c.heights_m[k])
                    .abs()
                    < 1e-6,
                "North/South seam mismatch at k={k}"
            );
        }
    }
}
