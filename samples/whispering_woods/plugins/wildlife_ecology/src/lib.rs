//! Tier-2 gameplay plugin (`wildlife_ecology`) for **Whispering Woods**.
//!
//! Drives deterministic multi-species wildlife locomotion across:
//! - Grazing & bounding **Red Stags** (`Health.max == 120.0`)
//! - Curious trotting CC0 **Red Foxes** (`Health.max == 55.0`)
//! - Prowling ridge **Timber Wolves** (`Health.max == 85.0`)
//! - Banking thermal-soaring **Forest Hawks** (`Health.max == 30.0`)
//!
//! Uses pure-Rust `sag_sdk::math` (`libm`) transcendentals across `WasmSandbox` & `StaticNative`.

use sag_sdk::prelude::*;

#[sag_config(path = "configs/wildlife.ron")]
#[repr(C)]
#[derive(Copy, PartialEq, Pod, Zeroable)]
pub struct WildlifeConfig {
    #[range(0.5..8.0)]
    pub stag_graze_speed: f32,
    #[range(3.0..18.0)]
    pub stag_flee_speed: f32,
    #[range(1.0..12.0)]
    pub predator_prowl_speed: f32,
    #[range(2.0..24.0)]
    pub hawk_orbit_speed: f32,
    #[range(10.0..120.0)]
    pub hawk_orbit_radius_m: f32,
}

impl Default for WildlifeConfig {
    fn default() -> Self {
        Self {
            stag_graze_speed: 1.65,
            stag_flee_speed: 7.5,
            predator_prowl_speed: 3.1,
            hawk_orbit_speed: 8.5,
            hawk_orbit_radius_m: 36.0,
        }
    }
}

#[sag_component(version = 1, replicate = "OwnerPredicted")]
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct DashState {
    #[quantize(bits = 12, range = 0.0..10.0)]
    pub remaining_cd: f32,
    #[quantize(bits = 10, range = 0.0..2.0)]
    pub active_timer: f32,
}

#[sag_component(version = 1, replicate = "OwnerPredicted")]
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct Velocity {
    pub linear: [f32; 3],
    pub angular: [f32; 3],
}

#[sag_component(version = 1, replicate = "ServerAuthoritative")]
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct Health {
    pub current: f32,
    pub max: f32,
}

#[sag_component(version = 1, replicate = "ServerAuthoritative")]
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GlobalTransform {
    pub matrix: [f32; 16],
}

/// System 0: Woodland Explorer dash & stride boost.
#[sag_system(
    group = "FixedSimPlugins",
    reads = [PawnInputState],
    writes = [DashState, Velocity]
)]
pub fn exec_explorer_stride_v2(
    ctx: &mut SagSystemCtx<'_>,
    inputs: &[PawnInputState],
    states: &mut [DashState],
    velocities: &mut [Velocity],
) {
    let dt = if ctx.fixed_dt().is_finite() && ctx.fixed_dt() > 0.0 {
        ctx.fixed_dt()
    } else {
        0.0
    };
    for i in 0..ctx.len() {
        states[i].remaining_cd = (states[i].remaining_cd - dt).max(0.0);
        states[i].active_timer = (states[i].active_timer - dt).max(0.0);
        if inputs[i].is_pressed(ACTION_DASH) && states[i].remaining_cd <= 0.0 {
            let dir = sag_sdk::math::vec3_normalize_or_fallback(
                inputs[i].move_axis,
                [0.0, 0.0, -1.0],
            );
            velocities[i].linear = [dir[0] * 16.5, velocities[i].linear[1], dir[2] * 16.5];
            states[i].remaining_cd = 1.25;
            states[i].active_timer = 0.22;
        }
    }
}

/// System 1: Living Forest Ecology — deterministic grazing herds, curious foxes, prowling wolves & soaring hawks.
#[sag_system(
    group = "FixedSimPlugins",
    reads = [GlobalTransform, Health],
    writes = [Velocity]
)]
pub fn exec_wildlife_ecology_v2(
    ctx: &mut SagSystemCtx<'_>,
    transforms: &[GlobalTransform],
    healths: &[Health],
    velocities: &mut [Velocity],
) {
    let cfg = ctx.config::<WildlifeConfig>();
    let graze_spd = if cfg.stag_graze_speed.is_finite() && cfg.stag_graze_speed > 0.0 {
        cfg.stag_graze_speed
    } else {
        1.65
    };
    let prowl_spd = if cfg.predator_prowl_speed.is_finite() && cfg.predator_prowl_speed > 0.0 {
        cfg.predator_prowl_speed
    } else {
        3.1
    };
    let hawk_spd = if cfg.hawk_orbit_speed.is_finite() && cfg.hawk_orbit_speed > 0.0 {
        cfg.hawk_orbit_speed
    } else {
        8.5
    };
    let t = (ctx.tick() as f32) * ctx.fixed_dt().max(1.0 / 120.0);

    for i in 0..ctx.len() {
        let max_hp = healths[i].max;
        let wx = transforms[i].matrix[12];
        let wz = transforms[i].matrix[14];
        let phase_seed = wx * 0.07 + wz * 0.05;

        if (max_hp - 30.0).abs() < 1.0 {
            // Soaring Forest Hawk: smooth tangential orbit high above the sunlit canopy clearing!
            let r = sag_sdk::math::sqrt_f32(wx * wx + wz * wz).max(4.0);
            let tx = -wz / r;
            let tz = wx / r;
            let radial_corr = (36.0 - r) * 0.12;
            velocities[i].linear = [
                tx * hawk_spd + (wx / r) * radial_corr,
                sag_sdk::math::sin_f32(t * 1.1 + phase_seed) * 0.45,
                tz * hawk_spd + (wz / r) * radial_corr,
            ];
        } else if (max_hp - 120.0).abs() < 1.0 {
            // Red Stag: serene pause-and-graze rhythm in the sunlit glade (unless BlueprintVm triggers flee)
            let cur_spd2 =
                velocities[i].linear[0] * velocities[i].linear[0] + velocities[i].linear[2] * velocities[i].linear[2];
            if cur_spd2 < 9.0 {
                let graze_gate = sag_sdk::math::sin_f32(t * 0.55 + phase_seed * 3.0);
                if graze_gate > 0.15 {
                    let ang = t * 0.32 + phase_seed * 5.0;
                    velocities[i].linear[0] = sag_sdk::math::cos_f32(ang) * graze_spd;
                    velocities[i].linear[2] = sag_sdk::math::sin_f32(ang) * graze_spd;
                } else {
                    velocities[i].linear[0] *= 0.85;
                    velocities[i].linear[2] *= 0.85;
                }
            }
        } else if (max_hp - 55.0).abs() < 1.0 {
            // CC0 Red Fox: nimble figure-eight woodland trot around boulders & logs
            let ang = t * 0.95 + phase_seed * 4.0;
            velocities[i].linear[0] = sag_sdk::math::cos_f32(ang) * (graze_spd * 1.35);
            velocities[i].linear[2] = sag_sdk::math::sin_f32(ang * 2.0) * (graze_spd * 1.15);
        } else if (max_hp - 85.0).abs() < 1.0 {
            // Timber Wolf: purposeful perimeter prowl along the forest shadow line
            let cur_spd2 =
                velocities[i].linear[0] * velocities[i].linear[0] + velocities[i].linear[2] * velocities[i].linear[2];
            if cur_spd2 < 4.0 {
                let ang = t * 0.48 + phase_seed * 2.5;
                velocities[i].linear[0] = -sag_sdk::math::sin_f32(ang) * prowl_spd;
                velocities[i].linear[2] = sag_sdk::math::cos_f32(ang) * prowl_spd;
            }
        }
    }
}

#[sag_plugin(name = "wildlife_ecology", version = "0.2.0")]
#[derive(Default)]
pub struct WildlifeEcologyPlugin;

impl SagPlugin for WildlifeEcologyPlugin {
    fn manifest() -> PluginManifestDto {
        PluginManifestDto {
            abi_version: sag_sdk::SAG_ABI_VERSION,
            plugin_name: Self::PLUGIN_NAME.to_string(),
            plugin_version: Self::PLUGIN_VERSION.to_string(),
            components: vec![PluginComponentDecl::of::<DashState>()],
            configs: vec![PluginConfigDecl::of::<WildlifeConfig>()],
            systems: vec![
                PluginSystemDecl::from_dag(exec_explorer_stride_v2_dag_descriptor()),
                PluginSystemDecl::from_dag(exec_wildlife_ecology_v2_dag_descriptor()),
            ],
        }
    }

    fn exec_system(system_idx: usize, ctx: &mut SagSystemCtx<'_>, cols: &mut [RawColBorrow]) {
        match system_idx {
            0 => exec_explorer_stride_v2_exec_columns(ctx, cols),
            1 => exec_wildlife_ecology_v2_exec_columns(ctx, cols),
            _ => {}
        }
    }
}

impl SagBatchPlugin for WildlifeEcologyPlugin {
    fn name(&self) -> &'static str {
        Self::PLUGIN_NAME
    }

    fn tick_batch(&mut self, _rows: &mut [EntityBatchRow]) {}
}

export_sag_plugin!(WildlifeEcologyPlugin);
export_wasm_plugin!(WildlifeEcologyPlugin);

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn wildlife_plugin_manifest_is_valid_and_deterministic() {
        let m = WildlifeEcologyPlugin::manifest();
        assert_eq!(m.abi_version, sag_sdk::SAG_ABI_VERSION);
        assert_eq!(m.plugin_name, "wildlife_ecology");
        assert_eq!(m.systems.len(), 2);
        assert_eq!(WildlifeConfig::CONFIG_PATH, "configs/wildlife.ron");
    }
}
