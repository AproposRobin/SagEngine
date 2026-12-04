//! Sample Tier-2 gameplay plugin (`player_dash`) for the Arena Proving Ground (`TDD-004`).
//!
//! Implements the stateless v2.0 [`SagPlugin`] `64 KiB` [`SagColumnView`] columnar ABI across
//! `WasmSandbox`, `NativeDylib`, and `StaticNative` (using `sag_sdk::math` `libm` deterministic math!),
//! while retaining `SagBatchPlugin` compatibility for legacy v1 batch callers.

use sag_sdk::prelude::*;

/// Hot-reloadable dash tuning config (`configs/dash.ron`).
#[sag_config(path = "configs/dash.ron")]
#[repr(C)]
#[derive(Copy, PartialEq, Pod, Zeroable)]
pub struct DashConfig {
    /// Impulse velocity applied along the player's movement vector (m/s).
    #[range(5.0..40.0)]
    pub impulse_speed: f32,
    /// Cooldown duration between dashes (seconds).
    #[range(0.1..5.0)]
    pub cooldown_sec: f32,
    /// Active dash burst window duration (seconds).
    #[range(0.05..1.0)]
    pub active_duration_sec: f32,
}

impl Default for DashConfig {
    fn default() -> Self {
        Self {
            impulse_speed: 22.0,
            cooldown_sec: 1.25,
            active_duration_sec: 0.18,
        }
    }
}

/// Per-entity dash runtime component state (`#[repr(C)] Pod`).
#[sag_component(version = 1, replicate = "OwnerPredicted")]
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct DashState {
    /// Seconds remaining before the entity may dash again.
    #[quantize(bits = 12, range = 0.0..10.0)]
    pub remaining_cd: f32,
    /// Seconds remaining in the active dash burst window.
    #[quantize(bits = 10, range = 0.0..2.0)]
    pub active_timer: f32,
}

/// Mirror of `sag_world::Velocity` (`24 B`, `#[repr(C)] Pod`) for zero-encode `SagColumnView` access.
#[sag_component(version = 1, replicate = "OwnerPredicted")]
#[repr(C)]
#[derive(Copy, Default, PartialEq, Pod, Zeroable)]
pub struct Velocity {
    pub linear: [f32; 3],
    pub angular: [f32; 3],
}

/// Stateless v2.0 zero-encode columnar dash system (`SagColumnView` ABI, `libm` math).
#[sag_system(
    group = "FixedSimPlugins",
    reads = [PawnInputState],
    writes = [DashState, Velocity]
)]
pub fn exec_player_dash_v2(
    ctx: &mut SagSystemCtx<'_>,
    inputs: &[PawnInputState],
    states: &mut [DashState],
    velocities: &mut [Velocity],
) {
    let cfg = ctx.config::<DashConfig>();
    let dt = if ctx.fixed_dt().is_finite() && ctx.fixed_dt() > 0.0 {
        ctx.fixed_dt()
    } else {
        0.0
    };
    let impulse_speed = if cfg.impulse_speed.is_finite() && cfg.impulse_speed > 0.0 {
        cfg.impulse_speed
    } else {
        22.0
    };
    let cooldown_sec = if cfg.cooldown_sec.is_finite() && cfg.cooldown_sec > 0.0 {
        cfg.cooldown_sec
    } else {
        1.25
    };
    let active_dur = if cfg.active_duration_sec.is_finite() && cfg.active_duration_sec > 0.0 {
        cfg.active_duration_sec
    } else {
        0.18
    };

    for i in 0..ctx.len() {
        states[i].remaining_cd = (states[i].remaining_cd - dt).max(0.0);
        states[i].active_timer = (states[i].active_timer - dt).max(0.0);

        if inputs[i].is_pressed(ACTION_DASH) && states[i].remaining_cd <= 0.0 {
            let dir = sag_sdk::math::vec3_normalize_or_fallback(
                inputs[i].move_axis,
                [0.0, 0.0, 1.0],
            );
            velocities[i].linear = [
                dir[0] * impulse_speed,
                dir[1] * impulse_speed,
                dir[2] * impulse_speed,
            ];
            states[i].remaining_cd = cooldown_sec;
            states[i].active_timer = active_dur;
        }
    }
}

/// Deterministic fixed-step dash system operating on legacy batched entity rows.
#[sag_system(
    group = "FixedSimPlugins",
    reads = [DashConfig, InputState],
    writes = [DashState, Velocity]
)]
pub fn tick_player_dash(rows: &mut [EntityBatchRow]) {
    let defaults = DashConfig::default();

    for row in rows.iter_mut() {
        let dt = if row.dt.is_finite() && row.dt > 0.0 {
            row.dt
        } else {
            0.0
        };

        let prev_cd = row.dash_remaining_cd;
        let prev_active = row.dash_active_timer;

        row.dash_remaining_cd = (row.dash_remaining_cd - dt).max(0.0);
        row.dash_active_timer = (row.dash_active_timer - dt).max(0.0);

        if row.has_action(ACTION_DASH) && row.dash_remaining_cd <= 0.0 {
            let dir = sag_sdk::math::vec3_normalize_or_fallback(row.move_dir, [0.0, 0.0, 1.0]);

            let impulse_speed = if row.impulse_speed.is_finite() && row.impulse_speed > 0.0 {
                row.impulse_speed
            } else {
                defaults.impulse_speed
            };

            let cooldown_sec = if row.cooldown_sec.is_finite() && row.cooldown_sec > 0.0 {
                row.cooldown_sec
            } else {
                defaults.cooldown_sec
            };

            row.vel = [
                dir[0] * impulse_speed,
                dir[1] * impulse_speed,
                dir[2] * impulse_speed,
            ];
            row.dash_remaining_cd = cooldown_sec;
            row.dash_active_timer = defaults.active_duration_sec;
            row.mark_dirty();
        } else if (row.dash_remaining_cd - prev_cd).abs() > 0.0
            || (row.dash_active_timer - prev_active).abs() > 0.0
        {
            row.mark_dirty();
        }
    }
}

/// Arena Proving Ground player dash Tier-2 plugin entry point.
#[sag_plugin(name = "player_dash", version = "0.2.0")]
#[derive(Default)]
pub struct PlayerDashPlugin {
    ticks_executed: u64,
}

impl PlayerDashPlugin {
    pub fn ticks_executed(&self) -> u64 {
        self.ticks_executed
    }
}

impl SagPlugin for PlayerDashPlugin {
    fn manifest() -> PluginManifestDto {
        PluginManifestDto {
            abi_version: sag_sdk::SAG_ABI_VERSION,
            plugin_name: Self::PLUGIN_NAME.to_string(),
            plugin_version: Self::PLUGIN_VERSION.to_string(),
            components: vec![PluginComponentDecl::of::<DashState>()],
            configs: vec![PluginConfigDecl::of::<DashConfig>()],
            systems: vec![PluginSystemDecl::from_dag(exec_player_dash_v2_dag_descriptor())],
        }
    }

    fn exec_system(system_idx: usize, ctx: &mut SagSystemCtx<'_>, cols: &mut [RawColBorrow]) {
        if system_idx == 0 {
            exec_player_dash_v2_exec_columns(ctx, cols);
        }
    }
}

impl SagBatchPlugin for PlayerDashPlugin {
    fn name(&self) -> &'static str {
        Self::PLUGIN_NAME
    }

    fn tick_batch(&mut self, rows: &mut [EntityBatchRow]) {
        self.ticks_executed = self.ticks_executed.wrapping_add(1);
        tick_player_dash(rows);
    }
}

export_sag_plugin!(PlayerDashPlugin);
export_wasm_plugin!(PlayerDashPlugin);

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn metadata_and_descriptors_match_tdd() {
        assert_eq!(PlayerDashPlugin::PLUGIN_NAME, "player_dash");
        assert_eq!(PlayerDashPlugin::PLUGIN_VERSION, "0.2.0");
        assert_eq!(DashConfig::CONFIG_PATH, "configs/dash.ron");
        assert_eq!(DashState::COMPONENT_NAME, "DashState");
        assert_eq!(DashState::SCHEMA_VERSION, 1);
        assert_eq!(DashState::REPLICATE_POLICY, "OwnerPredicted");

        let sys = tick_player_dash_descriptor();
        assert_eq!(sys.name, "tick_player_dash");
        assert_eq!(sys.group, "FixedSimPlugins");
        assert_eq!(sys.reads, &["DashConfig", "InputState"]);
        assert_eq!(sys.writes, &["DashState", "Velocity"]);

        let manifest = PlayerDashPlugin::manifest();
        assert_eq!(manifest.abi_version, sag_sdk::SAG_ABI_VERSION);
        assert_eq!(manifest.systems.len(), 1);
    }

    #[test]
    fn dash_triggers_impulse_and_respects_cooldown() {
        let mut plugin = create_plugin();
        assert_eq!(plugin.name(), "player_dash");

        let mut rows = [EntityBatchRow {
            entity_id: 1,
            move_dir: [3.0, 0.0, 4.0],
            action_bits: ACTION_DASH,
            impulse_speed: 25.0,
            cooldown_sec: 1.0,
            dt: 1.0 / 60.0,
            ..Default::default()
        }];

        plugin.tick_batch(&mut rows);
        assert!(rows[0].is_dirty());
        assert!((rows[0].vel[0] - 15.0).abs() < 1e-4);
        assert!((rows[0].vel[1]).abs() < 1e-4);
        assert!((rows[0].vel[2] - 20.0).abs() < 1e-4);
        assert!((rows[0].dash_remaining_cd - 1.0).abs() < 1e-6);
        assert!((rows[0].dash_active_timer - 0.18).abs() < 1e-6);

        rows[0].dirty = 0;
        rows[0].vel = [0.0, 0.0, 0.0];
        rows[0].dt = 0.25;
        plugin.tick_batch(&mut rows);
        assert!(rows[0].is_dirty());
        assert_eq!(rows[0].vel, [0.0, 0.0, 0.0]);
        assert!((rows[0].dash_remaining_cd - 0.75).abs() < 1e-6);
        assert_eq!(rows[0].dash_active_timer, 0.0);
    }

    #[test]
    fn dash_uses_fallback_forward_vector_and_config_defaults_when_unset() {
        let mut plugin = PlayerDashPlugin::default();
        let mut rows = [EntityBatchRow {
            entity_id: 7,
            move_dir: [0.0, 0.0, 0.0],
            action_bits: ACTION_DASH,
            impulse_speed: 0.0,
            cooldown_sec: 0.0,
            dt: 1.0 / 60.0,
            ..Default::default()
        }];

        plugin.tick_batch(&mut rows);
        assert_eq!(plugin.ticks_executed(), 1);
        assert!(rows[0].is_dirty());
        assert_eq!(rows[0].vel, [0.0, 0.0, 22.0]);
        assert!((rows[0].dash_remaining_cd - 1.25).abs() < 1e-6);
    }
}
