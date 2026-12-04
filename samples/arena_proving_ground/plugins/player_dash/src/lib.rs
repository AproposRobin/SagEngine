//! Sample Tier-2 gameplay plugin (`player_dash`) for the Arena Proving Ground.
//!
//! Compiles cleanly both as a sandboxed `wasm32-unknown-unknown` hot-reloadable module
//! during PC development and as a statically linked native Rust crate for shipping builds.

use sag_sdk::prelude::*;

/// Hot-reloadable dash tuning config (`configs/dash.ron`).
#[sag_config(path = "configs/dash.ron")]
#[derive(PartialEq)]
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

/// Per-entity dash runtime component state.
#[sag_component(version = 1, replicate = "OwnerPredicted")]
#[derive(Default, PartialEq)]
pub struct DashState {
    /// Seconds remaining before the entity may dash again.
    pub remaining_cd: f32,
    /// Seconds remaining in the active dash burst window.
    pub active_timer: f32,
}

/// Deterministic fixed-step dash system operating on batched entity rows.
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
            let raw_dir = Vec3::from_array(row.move_dir);
            let dir = if raw_dir.is_finite() && raw_dir.length_squared() > 1e-6 {
                raw_dir.normalize()
            } else {
                Vec3::Z
            };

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

            row.vel = (dir * impulse_speed).to_array();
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
#[sag_plugin(name = "player_dash", version = "0.1.0")]
#[derive(Default)]
pub struct PlayerDashPlugin {
    ticks_executed: u64,
}

impl PlayerDashPlugin {
    /// Returns the number of fixed-step batch ticks executed by this plugin instance.
    pub fn ticks_executed(&self) -> u64 {
        self.ticks_executed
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

export_wasm_plugin!(PlayerDashPlugin);

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn metadata_and_descriptors_match_tdd() {
        assert_eq!(PlayerDashPlugin::PLUGIN_NAME, "player_dash");
        assert_eq!(PlayerDashPlugin::PLUGIN_VERSION, "0.1.0");
        assert_eq!(DashConfig::CONFIG_PATH, "configs/dash.ron");
        assert_eq!(DashState::COMPONENT_NAME, "DashState");
        assert_eq!(DashState::SCHEMA_VERSION, 1);
        assert_eq!(DashState::REPLICATE_POLICY, "OwnerPredicted");

        let sys = tick_player_dash_descriptor();
        assert_eq!(sys.name, "tick_player_dash");
        assert_eq!(sys.group, "FixedSimPlugins");
        assert_eq!(sys.reads, &["DashConfig", "InputState"]);
        assert_eq!(sys.writes, &["DashState", "Velocity"]);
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

        // Next tick while still on cooldown should NOT re-trigger dash, only decay timers.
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
