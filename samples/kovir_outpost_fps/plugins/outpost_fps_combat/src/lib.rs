//! Tier-2 gameplay plugin (`outpost_fps_combat`) for **Kovir Outpost FPS**.
//!
//! Implements the stateless v2.0 [`SagPlugin`] `SagColumnView` columnar ABI (`WasmSandbox`,
//! `NativeDylib`, and `StaticNative`) using pure `sag_sdk::math` (`libm`) deterministic math.

use sag_sdk::prelude::*;

/// Hot-reloadable Kovir Ranger crossbow & evasion tuning (`configs/combat.ron`).
#[sag_config(path = "configs/combat.ron")]
#[repr(C)]
#[derive(Copy, PartialEq, Pod, Zeroable)]
pub struct CombatConfig {
    #[range(10.0..120.0)]
    pub bolt_speed: f32,
    #[range(5.0..200.0)]
    pub bolt_damage: f32,
    #[range(0.08..2.0)]
    pub fire_cooldown_sec: f32,
    #[range(8.0..40.0)]
    pub dash_impulse_speed: f32,
    #[range(0.2..5.0)]
    pub dash_cooldown_sec: f32,
    #[range(0.5..10.0)]
    pub sentinel_patrol_speed: f32,
}

impl Default for CombatConfig {
    fn default() -> Self {
        Self {
            bolt_speed: 62.0,
            bolt_damage: 50.0,
            fire_cooldown_sec: 0.28,
            dash_impulse_speed: 20.0,
            dash_cooldown_sec: 1.15,
            sentinel_patrol_speed: 2.6,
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

/// System 0: Kovir Ranger tactical evasion dash + facing-relative repeating crossbow recoil.
#[sag_system(
    group = "FixedSimPlugins",
    reads = [PawnInputState, GlobalTransform],
    writes = [DashState, Velocity]
)]
pub fn exec_ranger_combat_v2(
    ctx: &mut SagSystemCtx<'_>,
    inputs: &[PawnInputState],
    transforms: &[GlobalTransform],
    states: &mut [DashState],
    velocities: &mut [Velocity],
) {
    let cfg = ctx.config::<CombatConfig>();
    let dt = if ctx.fixed_dt().is_finite() && ctx.fixed_dt() > 0.0 {
        ctx.fixed_dt()
    } else {
        0.0
    };
    let dash_speed = if cfg.dash_impulse_speed.is_finite() && cfg.dash_impulse_speed > 0.0 {
        cfg.dash_impulse_speed
    } else {
        20.0
    };
    let dash_cd = if cfg.dash_cooldown_sec.is_finite() && cfg.dash_cooldown_sec > 0.0 {
        cfg.dash_cooldown_sec
    } else {
        1.15
    };

    for i in 0..ctx.len() {
        states[i].remaining_cd = (states[i].remaining_cd - dt).max(0.0);
        states[i].active_timer = (states[i].active_timer - dt).max(0.0);

        let fwd = sag_sdk::math::vec3_normalize_or_fallback(
            [-transforms[i].matrix[8], 0.0, -transforms[i].matrix[10]],
            [0.0, 0.0, -1.0],
        );

        if inputs[i].is_pressed(ACTION_DASH) && states[i].remaining_cd <= 0.0 {
            let dir = sag_sdk::math::vec3_normalize_or_fallback(inputs[i].move_axis, fwd);
            velocities[i].linear = [
                dir[0] * dash_speed,
                velocities[i].linear[1],
                dir[2] * dash_speed,
            ];
            states[i].remaining_cd = dash_cd;
            states[i].active_timer = 0.20;
        }

        if inputs[i].is_pressed(ACTION_FIRE) {
            // Crisp facing-relative crossbow recoil impulse opposite Ranger forward vector!
            velocities[i].linear[0] -= fwd[0] * 0.55;
            velocities[i].linear[2] -= fwd[2] * 0.55;
        }
    }
}

/// System 1: Deterministic mountain-pass guard cadence (`max_hp == 90.0`) + ballistic crossbow bolt drop & TTL (`max_hp == 5.0`).
#[sag_system(
    group = "FixedSimPlugins",
    reads = [GlobalTransform],
    writes = [Health, Velocity]
)]
pub fn exec_sentinel_patrol_v2(
    ctx: &mut SagSystemCtx<'_>,
    transforms: &[GlobalTransform],
    healths: &mut [Health],
    velocities: &mut [Velocity],
) {
    let cfg = ctx.config::<CombatConfig>();
    let patrol_speed = if cfg.sentinel_patrol_speed.is_finite() && cfg.sentinel_patrol_speed > 0.0 {
        cfg.sentinel_patrol_speed
    } else {
        2.6
    };
    let dt = if ctx.fixed_dt().is_finite() && ctx.fixed_dt() > 0.0 {
        ctx.fixed_dt()
    } else {
        1.0 / 60.0
    };
    let t = (ctx.tick() as f32) * dt.max(1.0 / 120.0);

    for i in 0..ctx.len() {
        // Ballistic crossbow bolts (`max_hp == 5.0`): advance gravitational arc & flight TTL deterministically!
        if (healths[i].max - 5.0).abs() < 0.5 {
            healths[i].current = (healths[i].current - dt).max(0.0);
            velocities[i].linear[1] -= 2.4 * dt;
            continue;
        }

        // Sentinels are tagged with max_hp == 90.0 so player pawns (max_hp == 100.0) are untouched.
        if (healths[i].max - 90.0).abs() > 1.0 || healths[i].current <= 0.0 {
            continue;
        }
        // Only apply garrison sweep when BlueprintVm hasn't already engaged pursuit speed
        let vx = velocities[i].linear[0];
        let vz = velocities[i].linear[2];
        if vx * vx + vz * vz < 0.25 {
            let wx = transforms[i].matrix[12];
            let phase = t * 0.75 + wx * 0.15;
            velocities[i].linear[0] = sag_sdk::math::cos_f32(phase) * patrol_speed * 0.65;
            velocities[i].linear[2] = sag_sdk::math::sin_f32(phase) * patrol_speed * 0.35;
        }
    }
}

#[sag_plugin(name = "outpost_fps_combat", version = "0.2.0")]
#[derive(Default)]
pub struct OutpostFpsCombatPlugin;

impl SagPlugin for OutpostFpsCombatPlugin {
    fn manifest() -> PluginManifestDto {
        PluginManifestDto {
            abi_version: sag_sdk::SAG_ABI_VERSION,
            plugin_name: Self::PLUGIN_NAME.to_string(),
            plugin_version: Self::PLUGIN_VERSION.to_string(),
            components: vec![PluginComponentDecl::of::<DashState>()],
            configs: vec![PluginConfigDecl::of::<CombatConfig>()],
            systems: vec![
                PluginSystemDecl::from_dag(exec_ranger_combat_v2_dag_descriptor()),
                PluginSystemDecl::from_dag(exec_sentinel_patrol_v2_dag_descriptor()),
            ],
        }
    }

    fn exec_system(system_idx: usize, ctx: &mut SagSystemCtx<'_>, cols: &mut [RawColBorrow]) {
        match system_idx {
            0 => exec_ranger_combat_v2_exec_columns(ctx, cols),
            1 => exec_sentinel_patrol_v2_exec_columns(ctx, cols),
            _ => {}
        }
    }
}

impl SagBatchPlugin for OutpostFpsCombatPlugin {
    fn name(&self) -> &'static str {
        Self::PLUGIN_NAME
    }

    fn tick_batch(&mut self, _rows: &mut [EntityBatchRow]) {}
}

export_sag_plugin!(OutpostFpsCombatPlugin);
export_wasm_plugin!(OutpostFpsCombatPlugin);

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn combat_plugin_manifest_is_valid_and_deterministic() {
        let m = OutpostFpsCombatPlugin::manifest();
        assert_eq!(m.abi_version, sag_sdk::SAG_ABI_VERSION);
        assert_eq!(m.plugin_name, "outpost_fps_combat");
        assert_eq!(m.systems.len(), 2);
        assert_eq!(CombatConfig::CONFIG_PATH, "configs/combat.ron");
    }
}
