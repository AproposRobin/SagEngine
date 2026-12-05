//! `sag-vfx` — Deterministic GPU Compute & Instanced Particle / Ribbon VFX (`TDD-007` v2.1).
//!
//! Provides declarative `.vfx.ron` emitters, deterministic `ChaCha8`-seeded particle/ribbon
//! simulation, quota-protected ring pools (`0` runtime allocations), GPU compute dispatch
//! descriptors, and built-in presets for Wave 3's **Voxel-Nanite Forest & Wildlife** and
//! **Witcher-4-inspired Alpine Outpost FPS** demos:
//! - `ForestSporesPollen`, `Fireflies`, `MorningMist`
//! - `WeaponMuzzleFlash`, `WeaponTracerRibbon`, `WeaponImpactSparks`, `EmbersAndTorches`

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use sag_kernel::{math, DeterministicRng};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default PC particle pool capacity (`<= 250,000` per `TDD-007` §1, default `65,536` pre-sized).
pub const DEFAULT_VFX_CAPACITY: usize = 65_536;

/// GPU particle render mode flags packed into `GpuVfxParticle::age_life_flags_seed[2]`.
pub const VFX_FLAG_BILLBOARD_SOFT: u32 = 1 << 0;
pub const VFX_FLAG_VELOCITY_RIBBON: u32 = 1 << 1;
pub const VFX_FLAG_ADDITIVE_GLOW: u32 = 1 << 2;
pub const VFX_FLAG_FROXEL_LIT: u32 = 1 << 3;
pub const VFX_FLAG_GAMEPLAY_CRITICAL: u32 = 1 << 4;

#[derive(Debug, Error)]
pub enum VfxError {
    #[error("invalid .vfx.ron manifest: {0}")]
    InvalidManifest(String),
}

/// Built-in authored VFX presets for natural open worlds & combat (`TDD-007` v2.1).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VfxPreset {
    ForestSporesPollen,
    Fireflies,
    MorningMist,
    WeaponMuzzleFlash,
    WeaponTracerRibbon,
    WeaponImpactSparks,
    EmbersAndTorches,
}

/// Declarative `.vfx.ron` emitter specification (`objects/<id>/overrides/*.vfx.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VfxEmitterSpec {
    pub id: String,
    /// Continuous spawn rate (`particles / sec`, `0.0` for burst-only emitters).
    pub spawn_rate_hz: f32,
    /// One-shot burst count on trigger.
    pub burst_count: u32,
    pub lifetime_range_sec: [f32; 2],
    pub size_start_end_m: [f32; 2],
    /// Box / sphere spawn extents in meters around emitter origin.
    pub spawn_extents_m: [f32; 3],
    pub initial_vel_min: [f32; 3],
    pub initial_vel_max: [f32; 3],
    /// Constant acceleration (e.g. `[0, -9.8, 0]` ballistic sparks or `[0, +1.4, 0]` buoyant embers).
    pub gravity_accel_mps2: [f32; 3],
    pub drag_per_sec: f32,
    /// Harmonic turbulence amplitude & frequency for organic pollen / firefly drift.
    pub turbulence_amp_freq: [f32; 2],
    /// Linear HDR RGBA tint at birth (`rgb > 1.0` triggers Dual-Kawase Bloom!).
    pub color_start_hdr: [f32; 4],
    pub color_end_hdr: [f32; 4],
    /// Velocity stretch multiplier for tracers / sparks / ribbons (`0.0` = round quad).
    pub velocity_stretch: f32,
    /// Reverse-Z depth soft-collision fade distance in meters.
    pub soft_depth_fade_m: f32,
    pub flags: u32,
}

impl VfxEmitterSpec {
    pub fn from_preset(preset: VfxPreset) -> Self {
        match preset {
            VfxPreset::ForestSporesPollen => Self {
                id: "vfx/forest_spores_pollen".into(),
                spawn_rate_hz: 45.0,
                burst_count: 0,
                lifetime_range_sec: [4.5, 8.5],
                size_start_end_m: [0.025, 0.018],
                spawn_extents_m: [14.0, 6.0, 14.0],
                initial_vel_min: [-0.18, -0.08, -0.18],
                initial_vel_max: [0.22, 0.14, 0.22],
                gravity_accel_mps2: [0.04, -0.02, 0.02],
                drag_per_sec: 0.35,
                turbulence_amp_freq: [0.32, 1.1],
                color_start_hdr: [1.35, 1.45, 0.72, 0.75],
                color_end_hdr: [0.95, 1.15, 0.55, 0.0],
                velocity_stretch: 0.0,
                soft_depth_fade_m: 0.35,
                flags: VFX_FLAG_BILLBOARD_SOFT | VFX_FLAG_FROXEL_LIT,
            },
            VfxPreset::Fireflies => Self {
                id: "vfx/fireflies".into(),
                spawn_rate_hz: 18.0,
                burst_count: 0,
                lifetime_range_sec: [3.0, 6.5],
                size_start_end_m: [0.055, 0.035],
                spawn_extents_m: [16.0, 3.5, 16.0],
                initial_vel_min: [-0.35, -0.15, -0.35],
                initial_vel_max: [0.35, 0.25, 0.35],
                gravity_accel_mps2: [0.0, 0.03, 0.0],
                drag_per_sec: 0.45,
                turbulence_amp_freq: [0.75, 2.3],
                color_start_hdr: [2.6, 3.8, 0.65, 0.95],
                color_end_hdr: [1.2, 2.2, 0.25, 0.0],
                velocity_stretch: 0.15,
                soft_depth_fade_m: 0.25,
                flags: VFX_FLAG_BILLBOARD_SOFT | VFX_FLAG_ADDITIVE_GLOW,
            },
            VfxPreset::MorningMist => Self {
                id: "vfx/morning_mist".into(),
                spawn_rate_hz: 12.0,
                burst_count: 0,
                lifetime_range_sec: [6.0, 11.0],
                size_start_end_m: [3.2, 5.8],
                spawn_extents_m: [24.0, 1.8, 24.0],
                initial_vel_min: [0.12, -0.02, -0.10],
                initial_vel_max: [0.42, 0.06, 0.18],
                gravity_accel_mps2: [0.0, 0.01, 0.0],
                drag_per_sec: 0.15,
                turbulence_amp_freq: [0.15, 0.4],
                color_start_hdr: [0.72, 0.80, 0.88, 0.038],
                color_end_hdr: [0.68, 0.76, 0.86, 0.0],
                velocity_stretch: 0.0,
                soft_depth_fade_m: 2.20,
                flags: VFX_FLAG_BILLBOARD_SOFT | VFX_FLAG_FROXEL_LIT,
            },
            VfxPreset::WeaponMuzzleFlash => Self {
                id: "vfx/weapon_muzzle_flash".into(),
                spawn_rate_hz: 0.0,
                burst_count: 14,
                lifetime_range_sec: [0.035, 0.075],
                size_start_end_m: [0.22, 0.06],
                spawn_extents_m: [0.03, 0.03, 0.05],
                initial_vel_min: [-1.2, -1.2, -9.5],
                initial_vel_max: [1.2, 1.2, -3.5],
                gravity_accel_mps2: [0.0, 0.0, 0.0],
                drag_per_sec: 8.0,
                turbulence_amp_freq: [0.0, 0.0],
                color_start_hdr: [8.5, 5.2, 1.6, 1.0],
                color_end_hdr: [3.0, 0.9, 0.2, 0.0],
                velocity_stretch: 0.45,
                soft_depth_fade_m: 0.12,
                flags: VFX_FLAG_ADDITIVE_GLOW | VFX_FLAG_GAMEPLAY_CRITICAL,
            },
            VfxPreset::WeaponTracerRibbon => Self {
                id: "vfx/weapon_tracer_ribbon".into(),
                spawn_rate_hz: 0.0,
                burst_count: 1,
                lifetime_range_sec: [0.18, 0.24],
                size_start_end_m: [0.045, 0.015],
                spawn_extents_m: [0.01, 0.01, 0.01],
                initial_vel_min: [0.0, 0.0, -85.0],
                initial_vel_max: [0.0, 0.0, -85.0],
                gravity_accel_mps2: [0.0, -1.5, 0.0],
                drag_per_sec: 0.05,
                turbulence_amp_freq: [0.0, 0.0],
                color_start_hdr: [9.0, 6.4, 2.2, 1.0],
                color_end_hdr: [4.0, 1.8, 0.4, 0.0],
                velocity_stretch: 3.5,
                soft_depth_fade_m: 0.10,
                flags: VFX_FLAG_VELOCITY_RIBBON
                    | VFX_FLAG_ADDITIVE_GLOW
                    | VFX_FLAG_GAMEPLAY_CRITICAL,
            },
            VfxPreset::WeaponImpactSparks => Self {
                id: "vfx/weapon_impact_sparks".into(),
                spawn_rate_hz: 0.0,
                burst_count: 24,
                lifetime_range_sec: [0.18, 0.55],
                size_start_end_m: [0.035, 0.012],
                spawn_extents_m: [0.04, 0.04, 0.04],
                initial_vel_min: [-5.5, 1.2, -5.5],
                initial_vel_max: [5.5, 6.8, 5.5],
                gravity_accel_mps2: [0.0, -14.5, 0.0],
                drag_per_sec: 1.8,
                turbulence_amp_freq: [0.2, 4.0],
                color_start_hdr: [7.5, 4.4, 1.2, 1.0],
                color_end_hdr: [2.2, 0.45, 0.08, 0.0],
                velocity_stretch: 1.6,
                soft_depth_fade_m: 0.08,
                flags: VFX_FLAG_VELOCITY_RIBBON | VFX_FLAG_ADDITIVE_GLOW,
            },
            VfxPreset::EmbersAndTorches => Self {
                id: "vfx/embers_and_torches".into(),
                spawn_rate_hz: 36.0,
                burst_count: 0,
                lifetime_range_sec: [0.9, 2.4],
                size_start_end_m: [0.06, 0.015],
                spawn_extents_m: [0.16, 0.12, 0.16],
                initial_vel_min: [-0.45, 0.85, -0.45],
                initial_vel_max: [0.45, 2.10, 0.45],
                gravity_accel_mps2: [0.0, 0.65, 0.0],
                drag_per_sec: 0.65,
                turbulence_amp_freq: [0.85, 3.4],
                color_start_hdr: [6.2, 2.4, 0.45, 0.95],
                color_end_hdr: [1.8, 0.25, 0.04, 0.0],
                velocity_stretch: 0.55,
                soft_depth_fade_m: 0.20,
                flags: VFX_FLAG_BILLBOARD_SOFT | VFX_FLAG_ADDITIVE_GLOW,
            },
        }
    }

    pub fn from_ron_str(src: &str) -> Result<Self, VfxError> {
        let mut spec: Self =
            ron::from_str(src).map_err(|e| VfxError::InvalidManifest(e.to_string()))?;
        spec.lifetime_range_sec[0] = spec.lifetime_range_sec[0].max(0.01);
        spec.lifetime_range_sec[1] = spec.lifetime_range_sec[1].max(spec.lifetime_range_sec[0]);
        Ok(spec)
    }
}

/// 64-byte GPU-ready particle / ribbon record (`Pod + Zeroable`, 16-byte WGSL storage aligned!).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct GpuVfxParticle {
    /// `[world_x, world_y, world_z, radius_m]`
    pub pos_size: [f32; 4],
    /// `[vel_x, vel_y, vel_z, velocity_stretch]`
    pub vel_stretch: [f32; 4],
    /// Linear HDR `[r, g, b, alpha]`
    pub color_hdr: [f32; 4],
    /// `[age_sec, inv_lifetime_sec, flags_f32_bits, soft_depth_fade_m]`
    pub age_life_flags_fade: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuVfxParticle>() == 64);

#[derive(Clone, Debug)]
struct CpuParticleSlot {
    alive: bool,
    critical: bool,
    pos: Vec3,
    vel: Vec3,
    accel: Vec3,
    drag: f32,
    turb_amp: f32,
    turb_freq: f32,
    size_start: f32,
    size_end: f32,
    col_start: [f32; 4],
    col_end: [f32; 4],
    stretch: f32,
    soft_fade: f32,
    age: f32,
    lifetime: f32,
    phase: f32,
    flags: u32,
}

impl Default for CpuParticleSlot {
    fn default() -> Self {
        Self {
            alive: false,
            critical: false,
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            accel: Vec3::ZERO,
            drag: 0.0,
            turb_amp: 0.0,
            turb_freq: 0.0,
            size_start: 0.05,
            size_end: 0.05,
            col_start: [1.0; 4],
            col_end: [1.0, 1.0, 1.0, 0.0],
            stretch: 0.0,
            soft_fade: 0.2,
            age: 0.0,
            lifetime: 1.0,
            phase: 0.0,
            flags: VFX_FLAG_BILLBOARD_SOFT,
        }
    }
}

/// Active continuous emitter instance attached to a world point or bone socket.
#[derive(Clone, Debug)]
pub struct ActiveEmitter {
    pub handle_id: u64,
    pub spec: VfxEmitterSpec,
    pub world_origin: Vec3,
    pub forward_dir: Vec3,
    pub enabled: bool,
    spawn_accum: f32,
}

/// Deterministic `ChaCha8`-seeded VFX manager with fixed-capacity cosmetic age-stealing + gameplay-critical quota!
#[derive(Clone, Debug)]
pub struct VfxSystem {
    rng: DeterministicRng,
    slots: Vec<CpuParticleSlot>,
    cosmetic_cursor: usize,
    critical_cursor: usize,
    critical_reserve_start: usize,
    emitters: Vec<ActiveEmitter>,
    next_emitter_id: u64,
    active_gpu_batch: Vec<GpuVfxParticle>,
}

impl Default for VfxSystem {
    fn default() -> Self {
        Self::with_capacity(8192, 0x5646_5832_2026_0007)
    }
}

impl VfxSystem {
    pub fn with_capacity(capacity: usize, seed: u64) -> Self {
        let cap = capacity.clamp(64, 250_000);
        // Reserve top 20% of pool strictly for `VFX_FLAG_GAMEPLAY_CRITICAL` combat cues (TDD-007 §7 Risk #6)!
        let crit_start = (cap * 4) / 5;
        Self {
            rng: DeterministicRng::from_seed(seed, 0, 0x5646_5801),
            slots: vec![CpuParticleSlot::default(); cap],
            cosmetic_cursor: 0,
            critical_cursor: crit_start,
            critical_reserve_start: crit_start,
            emitters: Vec::new(),
            next_emitter_id: 1,
            active_gpu_batch: Vec::with_capacity(cap.min(4096)),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn alive_particle_count(&self) -> usize {
        self.active_gpu_batch.len()
    }

    #[inline]
    pub fn gpu_particles(&self) -> &[GpuVfxParticle] {
        &self.active_gpu_batch
    }

    /// Registers a continuous world emitter (e.g. `ForestSporesPollen`, `Fireflies`, `MorningMist`, `EmbersAndTorches`).
    pub fn add_emitter(&mut self, spec: VfxEmitterSpec, world_origin: Vec3) -> u64 {
        let id = self.next_emitter_id;
        self.next_emitter_id += 1;
        self.emitters.push(ActiveEmitter {
            handle_id: id,
            spec,
            world_origin,
            forward_dir: Vec3::NEG_Z,
            enabled: true,
            spawn_accum: 0.0,
        });
        id
    }

    pub fn update_emitter_pose(&mut self, handle_id: u64, world_origin: Vec3, forward_dir: Vec3) {
        if let Some(em) = self.emitters.iter_mut().find(|e| e.handle_id == handle_id) {
            if world_origin.is_finite() {
                em.world_origin = world_origin;
            }
            if forward_dir.is_finite() && forward_dir.length_squared() > 1e-6 {
                em.forward_dir = forward_dir.normalize();
            }
        }
    }

    pub fn remove_emitter(&mut self, handle_id: u64) -> bool {
        let before = self.emitters.len();
        self.emitters.retain(|e| e.handle_id != handle_id);
        self.emitters.len() != before
    }

    /// Fires a deterministic one-shot combat / impact burst at `(world_origin, forward_dir)`.
    pub fn spawn_burst(&mut self, spec: &VfxEmitterSpec, world_origin: Vec3, forward_dir: Vec3) {
        if !world_origin.is_finite() {
            return;
        }
        let count = spec.burst_count.max(1);
        let fwd = if forward_dir.is_finite() && forward_dir.length_squared() > 1e-6 {
            forward_dir.normalize()
        } else {
            Vec3::NEG_Z
        };
        for _ in 0..count {
            self.spawn_single_particle(spec, world_origin, fwd);
        }
    }

    fn alloc_slot(&mut self, critical: bool) -> usize {
        if critical {
            let span = (self.slots.len() - self.critical_reserve_start).max(1);
            let idx = self.critical_reserve_start
                + ((self.critical_cursor - self.critical_reserve_start) % span);
            self.critical_cursor = self.critical_reserve_start
                + ((self.critical_cursor - self.critical_reserve_start + 1) % span);
            idx
        } else {
            // Cosmetic particles wrap inside `0..critical_reserve_start`, age-stealing oldest cosmetic sparks
            // without ever evicting gameplay-critical tracers or muzzle flashes!
            let span = self.critical_reserve_start.max(1);
            let idx = self.cosmetic_cursor % span;
            self.cosmetic_cursor = (self.cosmetic_cursor + 1) % span;
            idx
        }
    }

    fn spawn_single_particle(&mut self, spec: &VfxEmitterSpec, origin: Vec3, fwd: Vec3) {
        let critical = (spec.flags & VFX_FLAG_GAMEPLAY_CRITICAL) != 0;
        let slot_idx = self.alloc_slot(critical);

        let rx = self.rng.next_f32() * 2.0 - 1.0;
        let ry = self.rng.next_f32() * 2.0 - 1.0;
        let rz = self.rng.next_f32() * 2.0 - 1.0;
        let ext = Vec3::from(spec.spawn_extents_m);
        let pos = origin + Vec3::new(rx * ext.x, ry * ext.y, rz * ext.z);

        let ux = self.rng.next_f32();
        let uy = self.rng.next_f32();
        let uz = self.rng.next_f32();
        let vmin = Vec3::from(spec.initial_vel_min);
        let vmax = Vec3::from(spec.initial_vel_max);
        let local_vel = Vec3::new(
            vmin.x + (vmax.x - vmin.x) * ux,
            vmin.y + (vmax.y - vmin.y) * uy,
            vmin.z + (vmax.z - vmin.z) * uz,
        );
        let basis_q = glam::Quat::from_rotation_arc(Vec3::NEG_Z, fwd);
        let vel = basis_q * local_vel;

        let ul = self.rng.next_f32();
        let lifetime = (spec.lifetime_range_sec[0]
            + (spec.lifetime_range_sec[1] - spec.lifetime_range_sec[0]) * ul)
            .max(0.015);
        let phase = self.rng.next_f32() * std::f32::consts::TAU;

        self.slots[slot_idx] = CpuParticleSlot {
            alive: true,
            critical,
            pos,
            vel,
            accel: Vec3::from(spec.gravity_accel_mps2),
            drag: spec.drag_per_sec.max(0.0),
            turb_amp: spec.turbulence_amp_freq[0],
            turb_freq: spec.turbulence_amp_freq[1],
            size_start: spec.size_start_end_m[0].max(0.002),
            size_end: spec.size_start_end_m[1].max(0.001),
            col_start: spec.color_start_hdr,
            col_end: spec.color_end_hdr,
            stretch: spec.velocity_stretch.max(0.0),
            soft_fade: spec.soft_depth_fade_m.max(0.01),
            age: 0.0,
            lifetime,
            phase,
            flags: spec.flags,
        };
    }

    /// Advances continuous emitters, steps particle physics/turbulence deterministically, and compacts
    /// alive [`GpuVfxParticle`]s for `sag-render` (`0` heap allocations after warmup!).
    pub fn step(&mut self, dt_sec: f32, wind_vel_world: Vec3) {
        let dt = if dt_sec.is_finite() {
            dt_sec.clamp(0.0, 0.25)
        } else {
            0.0
        };
        if dt > 0.0 {
            // 1. Spawn from continuous emitters
            let emitter_count = self.emitters.len();
            for ei in 0..emitter_count {
                if !self.emitters[ei].enabled || self.emitters[ei].spec.spawn_rate_hz <= 0.0 {
                    continue;
                }
                self.emitters[ei].spawn_accum += self.emitters[ei].spec.spawn_rate_hz * dt;
                let to_spawn = (self.emitters[ei].spawn_accum.floor() as u32).min(512);
                self.emitters[ei].spawn_accum -= to_spawn as f32;
                if to_spawn > 0 {
                    let spec = self.emitters[ei].spec.clone();
                    let orig = self.emitters[ei].world_origin;
                    let fwd = self.emitters[ei].forward_dir;
                    for _ in 0..to_spawn {
                        self.spawn_single_particle(&spec, orig, fwd);
                    }
                }
            }
        }

        // 2. Step alive particles & compact GPU buffer
        self.active_gpu_batch.clear();
        let wind = if wind_vel_world.is_finite() {
            wind_vel_world
        } else {
            Vec3::ZERO
        };

        for p in &mut self.slots {
            if !p.alive {
                continue;
            }
            p.age += dt;
            if p.age >= p.lifetime {
                p.alive = false;
                continue;
            }
            let norm_age = (p.age / p.lifetime).clamp(0.0, 1.0);
            let drag_factor = (1.0 - p.drag * dt).clamp(0.0, 1.0);
            let turb = if p.turb_amp > 0.0 {
                let ang = p.age * p.turb_freq + p.phase;
                Vec3::new(
                    math::sin_f32(ang),
                    math::cos_f32(ang * 1.37),
                    math::sin_f32(ang * 0.83 + 1.1),
                ) * p.turb_amp
            } else {
                Vec3::ZERO
            };
            p.vel = (p.vel + (p.accel + turb + wind * 0.15) * dt) * drag_factor;
            p.pos += p.vel * dt;

            let size = p.size_start + (p.size_end - p.size_start) * norm_age;
            // Smooth bell-curve fade-in (`0..0.12`) + fade-out (`0.12..1.0`) for mist/fireflies/spores!
            let env = if (p.flags & VFX_FLAG_GAMEPLAY_CRITICAL) != 0 {
                1.0 - norm_age
            } else {
                let fade_in = (norm_age / 0.12).clamp(0.0, 1.0);
                fade_in * (1.0 - norm_age)
            };
            let color_hdr = [
                p.col_start[0] + (p.col_end[0] - p.col_start[0]) * norm_age,
                p.col_start[1] + (p.col_end[1] - p.col_start[1]) * norm_age,
                p.col_start[2] + (p.col_end[2] - p.col_start[2]) * norm_age,
                (p.col_start[3] + (p.col_end[3] - p.col_start[3]) * norm_age) * env,
            ];
            let _ = p.critical;

            self.active_gpu_batch.push(GpuVfxParticle {
                pos_size: [p.pos.x, p.pos.y, p.pos.z, size],
                vel_stretch: [p.vel.x, p.vel.y, p.vel.z, p.stretch],
                color_hdr,
                age_life_flags_fade: [
                    p.age,
                    1.0 / p.lifetime,
                    f32::from_bits(p.flags),
                    p.soft_fade,
                ],
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_vfx_presets_critical_quota_and_replay_parity() {
        let mut sys_a = VfxSystem::with_capacity(100, 42);
        let mut sys_b = VfxSystem::with_capacity(100, 42);

        for sys in [&mut sys_a, &mut sys_b] {
            sys.add_emitter(
                VfxEmitterSpec::from_preset(VfxPreset::ForestSporesPollen),
                Vec3::new(0.0, 2.0, 0.0),
            );
            sys.add_emitter(
                VfxEmitterSpec::from_preset(VfxPreset::Fireflies),
                Vec3::new(4.0, 1.5, -2.0),
            );
            sys.spawn_burst(
                &VfxEmitterSpec::from_preset(VfxPreset::WeaponMuzzleFlash),
                Vec3::new(0.0, 1.6, -0.5),
                Vec3::NEG_Z,
            );
            sys.spawn_burst(
                &VfxEmitterSpec::from_preset(VfxPreset::WeaponTracerRibbon),
                Vec3::new(0.0, 1.6, -0.5),
                Vec3::NEG_Z,
            );
            for _ in 0..5 {
                sys.step(1.0 / 60.0, Vec3::new(0.8, 0.0, 0.2));
            }
        }

        // Bit-identical deterministic replay parity!
        assert_eq!(sys_a.gpu_particles(), sys_b.gpu_particles());
        assert!(!sys_a.gpu_particles().is_empty());

        // Flood 500 cosmetic impact sparks into a 100-slot pool -> gameplay-critical tracer MUST survive!
        for _ in 0..25 {
            sys_a.spawn_burst(
                &VfxEmitterSpec::from_preset(VfxPreset::WeaponImpactSparks),
                Vec3::ZERO,
                Vec3::Y,
            );
        }
        sys_a.step(0.005, Vec3::ZERO);
        let has_critical = sys_a.gpu_particles().iter().any(|p| {
            let flags = p.age_life_flags_fade[2].to_bits();
            (flags & VFX_FLAG_GAMEPLAY_CRITICAL) != 0
        });
        assert!(
            has_critical,
            "reserved gameplay-critical quota must protect tracers/muzzle flashes during cosmetic spark floods"
        );
    }
}
