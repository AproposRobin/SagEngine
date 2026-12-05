//! `WorldManager`, `WorldInstance`, and `PieWorldMut<'a>` Copy-on-Write PIE Isolation (`TDD-004` §2,
//! `XDRIFT-04`, `XDRIFT-09`).

use std::collections::BTreeMap;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::WorldResult;
use crate::gameplay::{
    spawn_and_possess_pie_players, GameModeRules, PieLaunchConfig, PieNetMode, PieSpawnSummary,
};
use crate::world::World;

/// Canonical runtime world instance identifier (`TDD-002` §1 `--instance` & `TDD-004` §2).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum WorldInstanceId {
    #[default]
    EditorAuthored,
    PieStandalone,
    PieServer,
    PieClient(u8),
    MeshNode(u8),
}

impl WorldInstanceId {
    #[inline]
    pub const fn is_editor(self) -> bool {
        matches!(self, Self::EditorAuthored)
    }

    #[inline]
    pub const fn is_pie_or_mesh(self) -> bool {
        !self.is_editor()
    }

    pub fn as_cli_slug(self) -> String {
        match self {
            Self::EditorAuthored => "editor".to_string(),
            Self::PieStandalone => "pie-standalone".to_string(),
            Self::PieServer => "pie-server".to_string(),
            Self::PieClient(i) => format!("pie-client-{i}"),
            Self::MeshNode(i) => format!("mesh-node-{i}"),
        }
    }

    pub fn parse_cli_slug(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        match trimmed {
            "" | "editor" | "EditorAuthored" => Some(Self::EditorAuthored),
            "pie" | "pie-standalone" | "PieStandalone" => Some(Self::PieStandalone),
            "pie-server" | "server" | "PieServer" => Some(Self::PieServer),
            _ => {
                if let Some(rest) = trimmed.strip_prefix("pie-client-") {
                    rest.parse::<u8>().ok().map(Self::PieClient)
                } else if let Some(rest) = trimmed.strip_prefix("mesh-node-") {
                    rest.parse::<u8>().ok().map(Self::MeshNode)
                } else {
                    None
                }
            }
        }
    }
}

impl fmt::Display for WorldInstanceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_cli_slug())
    }
}

/// Type-level guard guaranteeing simulation systems mutate ONLY forked `Pie*` / `MeshNode`
/// instances and can never accidentally mutate `EditorAuthored` (`XDRIFT-09`, `TDD-004` §2).
pub struct PieWorldMut<'a> {
    id: WorldInstanceId,
    world: &'a mut World,
}

impl<'a> PieWorldMut<'a> {
    #[inline]
    pub const fn instance_id(&self) -> WorldInstanceId {
        self.id
    }

    #[inline]
    pub fn world_mut(&mut self) -> &mut World {
        self.world
    }
}

impl<'a> Deref for PieWorldMut<'a> {
    type Target = World;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.world
    }
}

impl<'a> DerefMut for PieWorldMut<'a> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.world
    }
}

/// Named ECS world instance managed by [`WorldManager`].
#[derive(Debug)]
pub struct WorldInstance {
    pub id: WorldInstanceId,
    pub world: World,
}

/// Telemetry returned by [`WorldManager::start_pie`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PieStartReport {
    pub instances_spawned: Vec<WorldInstanceId>,
    pub fork_elapsed_us: u64,
    pub total_elapsed_us: u64,
    pub spawn_summary: PieSpawnSummary,
}

/// Multi-world Copy-on-Write orchestrator (`EditorAuthored` + isolated `Pie*` / `MeshNode` forks).
///
/// Upholds all `TDD-004` §2 & `XDRIFT-09` invariants:
/// 1. `EditorAuthored` keeps simulation Stages 2..5 paused at all times.
/// 2. `start_pie` forks `Arc<RawSoaChunk>`, `Arc<EntityMetaPage>`, and `Arc<SharedStaticPhysics>`
///    in `< 5 ms` even at `500,000` entities (`450k` static + `50k` dynamic).
/// 3. Background CLI `world.tx` and Object Editor commits can mutate `EditorAuthored` via
///    `editor_mut()` *while PIE is running* (`Arc::make_mut` isolates dirty pages automatically).
/// 4. `stop_pie` drops all PIE forks in `< 3 ms` with zero mutation to `EditorAuthored`.
#[derive(Debug)]
pub struct WorldManager {
    editor: WorldInstance,
    pie_worlds: BTreeMap<WorldInstanceId, WorldInstance>,
    game_mode: GameModeRules,
    active_pie_config: Option<PieLaunchConfig>,
    background_authored_dirty_during_pie: bool,
}

impl Default for WorldManager {
    fn default() -> Self {
        Self::new(World::new())
    }
}

impl WorldManager {
    pub fn new(editor_world: World) -> Self {
        Self {
            editor: WorldInstance {
                id: WorldInstanceId::EditorAuthored,
                world: editor_world,
            },
            pie_worlds: BTreeMap::new(),
            game_mode: GameModeRules::default(),
            active_pie_config: None,
            background_authored_dirty_during_pie: false,
        }
    }

    #[inline]
    pub fn game_mode(&self) -> &GameModeRules {
        &self.game_mode
    }

    #[inline]
    pub fn set_game_mode(&mut self, rules: GameModeRules) {
        self.game_mode = rules;
    }

    #[inline]
    pub fn is_pie_active(&self) -> bool {
        !self.pie_worlds.is_empty()
    }

    #[inline]
    pub fn active_pie_config(&self) -> Option<&PieLaunchConfig> {
        self.active_pie_config.as_ref()
    }

    #[inline]
    pub fn authored_modified_during_pie(&self) -> bool {
        self.background_authored_dirty_during_pie
    }

    #[inline]
    pub fn editor(&self) -> &World {
        &self.editor.world
    }

    /// Mutable access to `EditorAuthored` for human gizmo edits, Object Editor propagation, and
    /// `sag-bus` `world.tx` commits (allowed even during active PIE via CoW page isolation!).
    #[inline]
    pub fn editor_mut(&mut self) -> &mut World {
        if self.is_pie_active() {
            self.background_authored_dirty_during_pie = true;
        }
        &mut self.editor.world
    }

    /// Looks up any live world (`EditorAuthored`, `PieStandalone`, `PieServer`, `PieClient(i)`, `MeshNode(i)`).
    pub fn instance(&self, id: WorldInstanceId) -> Option<&World> {
        if id == WorldInstanceId::EditorAuthored {
            Some(&self.editor.world)
        } else {
            self.pie_worlds.get(&id).map(|w| &w.world)
        }
    }

    /// Obtains a [`PieWorldMut`] guard for a non-editor PIE/Mesh world (`None` if `id == EditorAuthored`).
    pub fn pie_mut(&mut self, id: WorldInstanceId) -> Option<PieWorldMut<'_>> {
        if id.is_editor() {
            return None;
        }
        let inst = self.pie_worlds.get_mut(&id)?;
        Some(PieWorldMut {
            id,
            world: &mut inst.world,
        })
    }

    /// Iterates over all active PIE / Mesh instances mutably with [`PieWorldMut`] type protection.
    pub fn for_each_pie_mut(&mut self, mut f: impl FnMut(PieWorldMut<'_>)) {
        for (&id, inst) in &mut self.pie_worlds {
            f(PieWorldMut {
                id,
                world: &mut inst.world,
            });
        }
    }

    /// Lists all currently active `WorldInstanceId`s (always starting with `EditorAuthored`).
    pub fn active_instance_ids(&self) -> Vec<WorldInstanceId> {
        let mut out = Vec::with_capacity(1 + self.pie_worlds.len());
        out.push(WorldInstanceId::EditorAuthored);
        out.extend(self.pie_worlds.keys().copied());
        out
    }

    /// Pure Tier-1 CoW fork (`<= 0.5 ms` @ `10k`, `< 5 ms` @ `500k`) without running `GameMode` spawns yet.
    pub fn fork_pie_worlds_only(&mut self, config: &PieLaunchConfig) -> (Vec<WorldInstanceId>, Duration) {
        self.pie_worlds.clear();
        self.background_authored_dirty_during_pie = false;
        self.editor.world.ensure_shared_static_physics();

        let t0 = Instant::now();
        let target_ids = Self::compute_topology_instances(config);
        for &id in &target_ids {
            let forked = self.editor.world.fork_for_pie();
            self.pie_worlds.insert(id, WorldInstance { id, world: forked });
        }
        let elapsed = t0.elapsed();
        self.active_pie_config = Some(config.clone());
        (target_ids, elapsed)
    }

    /// Launches isolated CoW PIE world(s), executes `GameModeRules` `PlayerStart`/`CameraHere`
    /// clearance sweeps, spawns `PlayerController`s + `Pawn`s, and binds `Possess`!
    pub fn start_pie(&mut self, config: PieLaunchConfig) -> WorldResult<PieStartReport> {
        let total_t0 = Instant::now();
        let (instances_spawned, fork_dur) = self.fork_pie_worlds_only(&config);

        let authority_id = match config.net_mode {
            PieNetMode::Standalone => WorldInstanceId::PieStandalone,
            PieNetMode::ListenServer | PieNetMode::DedicatedServer => WorldInstanceId::PieServer,
            PieNetMode::LocalMesh { .. } => WorldInstanceId::MeshNode(0),
        };

        let mut spawn_summary = PieSpawnSummary::default();
        if let Some(auth_inst) = self.pie_worlds.get_mut(&authority_id) {
            spawn_summary =
                spawn_and_possess_pie_players(&mut auth_inst.world, &self.game_mode, &config)?;
        }

        // Propagate initial spawned player snapshot to any local client worlds so frame 0 renders immediately!
        if config.net_mode != PieNetMode::Standalone {
            if let Some(auth_world) = self.pie_worlds.get(&authority_id).map(|i| i.world.fork_for_pie()) {
                for (&id, inst) in &mut self.pie_worlds {
                    if matches!(id, WorldInstanceId::PieClient(_)) {
                        inst.world = auth_world.fork_for_pie();
                    }
                }
            }
        }

        Ok(PieStartReport {
            instances_spawned,
            fork_elapsed_us: fork_dur.as_micros() as u64,
            total_elapsed_us: total_t0.elapsed().as_micros() as u64,
            spawn_summary,
        })
    }

    /// Tears down all active PIE / Mesh worlds cleanly (`< 3 ms`), leaving `EditorAuthored` untouched!
    pub fn stop_pie(&mut self) -> Duration {
        let t0 = Instant::now();
        self.pie_worlds.clear();
        self.active_pie_config = None;
        self.background_authored_dirty_during_pie = false;
        t0.elapsed()
    }

    fn compute_topology_instances(config: &PieLaunchConfig) -> Vec<WorldInstanceId> {
        let players = config.player_count.clamp(1, 4);
        match config.net_mode {
            PieNetMode::Standalone => vec![WorldInstanceId::PieStandalone],
            PieNetMode::ListenServer => {
                let mut ids = vec![WorldInstanceId::PieServer];
                for c in 1..players {
                    ids.push(WorldInstanceId::PieClient(c));
                }
                ids
            }
            PieNetMode::DedicatedServer => {
                let mut ids = vec![WorldInstanceId::PieServer];
                for c in 0..players {
                    ids.push(WorldInstanceId::PieClient(c));
                }
                ids
            }
            PieNetMode::LocalMesh { nodes } => {
                let n = nodes.clamp(1, 8);
                let mut ids = Vec::with_capacity((n + players) as usize);
                for m in 0..n {
                    ids.push(WorldInstanceId::MeshNode(m));
                }
                for c in 0..players {
                    ids.push(WorldInstanceId::PieClient(c));
                }
                ids
            }
        }
    }
}
