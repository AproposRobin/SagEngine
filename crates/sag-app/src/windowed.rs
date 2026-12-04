//! Windowed `winit 0.30` + `wgpu 23` application loop for `sag-app` / `Sagittarius`.
//!
//! - **Startup Project Launcher** (`feature = "director"` + `feature = "bus"`): rendered via
//!   `wgpu` + `egui` whenever launched without `--project` (e.g. double-clicking `Sagittarius.exe`)
//!   or when clicking `"Projects"` (`DirectorAction::ReturnToLauncher`) in Bridge Designer mode.
//! - **Playtest Mode** (both dev and `shipping-static`): runs deterministic 60 Hz simulation
//!   with third-person follow camera, WASD / Space (Jump) / Shift (Dash), right-drag orbit,
//!   and smooth Mouse Wheel zoom (`3.0m..=22.0m`).
//! - **Dev Bridge Designer Mode** (`feature = "director"` + `feature = "bus"`): toggles via
//!   `Tab`/`F1` into a free-fly camera (Mouse Wheel adjusts fly speed `4.0..=45.0 m/s`) with
//!   GPU click picking, Informative Volume overlays, Object Notes / Revisers, multi-provider
//!   BYO-AI Connector & Engine-Context AI Chat (`/`), Semantic Change-Ledger (`C`), Live Config
//!   Tuning (`F2`), and CoW Timeline Scrubbing.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use sag_kernel::FixedClock;
use sag_render::{CameraMode, CameraUniformData, RenderBackend, WgpuRenderer, HIGHLIGHT_NONE};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

#[cfg(all(feature = "director", feature = "bus"))]
use std::collections::BTreeMap;
#[cfg(all(feature = "director", feature = "bus"))]
use std::sync::mpsc;

#[cfg(all(feature = "director", feature = "bus"))]
use glam::Vec4;
#[cfg(all(feature = "director", feature = "bus"))]
use sag_assets::AssetRegistry;
#[cfg(all(feature = "director", feature = "bus"))]
use sag_bus::{
    discover_provider_models, dispatch_reviser_with_connector, format_context_tag,
    load_connector_config, run_engine_chat_turn, save_connector_config, save_volume_to_project,
    test_connector, ActorKind, AiConnectorConfig, AiProviderKind, BatchExecutionReport, BusOp,
    CameraPose, ChatRole, CommandBatch, EngineChatContext, EngineChatMessage, EngineChatTurnResult,
    InformativeVolume, VolumeConstraints, VolumeShape,
};
#[cfg(all(feature = "director", feature = "bus"))]
use sag_director::{
    build_volume_overlays, compute_entity_highlight, draw_director_ui, draw_launcher_ui,
    volume_id_from_name, DirectorAction, DirectorState, DirectorViewSnapshot, EguiOverlayRenderer,
    LauncherAction, LauncherState, SelectMode,
};
#[cfg(all(feature = "director", feature = "bus"))]
use sag_render::{RenderFrameInput, VisionCaptureRequest, VisionPassKind};
#[cfg(all(feature = "director", feature = "bus"))]
use sag_world::EntityId;

use crate::engine::{AppError, EngineRunner, InputFrame};
use crate::project_scaffold;

/// Launch parameters for windowed execution.
#[derive(Clone, Debug)]
pub struct WindowedConfig {
    /// Optional path to a Sagittarius project root. When `None` in dev mode, opens the
    /// Startup Project Launcher; in stripped shipping mode, locates the bundled sample.
    pub project_root: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub dev_mode: bool,
}

/// Deterministic set of currently held physical keys (zero `HashSet` overhead).
#[derive(Clone, Debug, Default)]
struct PressedKeys(Vec<KeyCode>);

impl PressedKeys {
    fn insert(&mut self, code: KeyCode) -> bool {
        if self.0.contains(&code) {
            false
        } else {
            self.0.push(code);
            true
        }
    }

    fn remove(&mut self, code: &KeyCode) {
        self.0.retain(|k| k != code);
    }

    #[allow(dead_code)]
    fn clear(&mut self) {
        self.0.clear();
    }

    fn contains(&self, code: &KeyCode) -> bool {
        self.0.contains(code)
    }
}

/// Dual-mode camera controller supporting third-person Playtest follow and free-fly Designer views.
#[derive(Clone, Debug)]
struct CameraController {
    /// Horizontal orbit yaw (radians) around the player in Playtest mode.
    play_yaw: f32,
    /// Vertical orbit pitch (radians, negative looks slightly downward) in Playtest mode.
    play_pitch: f32,
    /// Orbit distance behind the player in Playtest mode (meters, clamped `3.0..=22.0`).
    play_distance: f32,

    /// Free-fly camera world position in Bridge Designer mode.
    fly_pos: Vec3,
    /// Free-fly yaw (radians) in Bridge Designer mode.
    fly_yaw: f32,
    /// Free-fly pitch (radians) in Bridge Designer mode.
    fly_pitch: f32,
    /// Free-fly base speed in Bridge Designer mode (m/s, clamped `4.0..=45.0`).
    #[allow(dead_code)]
    fly_speed: f32,
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            play_yaw: 0.0,
            play_pitch: -0.36,
            play_distance: 8.5,
            fly_pos: Vec3::new(0.0, 14.0, 22.0),
            fly_yaw: 0.0,
            fly_pitch: -0.45,
            fly_speed: 14.0,
        }
    }
}

impl CameraController {
    fn apply_mouse_delta(&mut self, dx: f32, dy: f32, designer_mode: bool) {
        const SENSITIVITY: f32 = 0.0045;
        if designer_mode {
            self.fly_yaw -= dx * SENSITIVITY;
            self.fly_pitch = (self.fly_pitch - dy * SENSITIVITY).clamp(-1.48, 1.48);
        } else {
            self.play_yaw -= dx * SENSITIVITY;
            self.play_pitch = (self.play_pitch - dy * SENSITIVITY).clamp(-1.2, 0.35);
        }
    }

    /// Zooms the third-person playtest orbit camera smoothly between `3.0` and `22.0` meters.
    fn zoom_play_distance(&mut self, scroll_lines: f32) {
        self.play_distance = (self.play_distance - scroll_lines * 0.9).clamp(3.0, 22.0);
    }

    /// Adjusts the Bridge Designer free-fly camera speed smoothly between `4.0` and `45.0` m/s.
    #[allow(dead_code)]
    fn adjust_fly_speed(&mut self, scroll_lines: f32) -> f32 {
        self.fly_speed = (self.fly_speed * 1.12_f32.powf(scroll_lines)).clamp(4.0, 45.0);
        self.fly_speed
    }

    #[allow(dead_code)]
    fn fly_forward(&self) -> Vec3 {
        let cp = self.fly_pitch.cos();
        Vec3::new(
            -self.fly_yaw.sin() * cp,
            self.fly_pitch.sin(),
            -self.fly_yaw.cos() * cp,
        )
        .normalize_or_zero()
    }

    #[allow(dead_code)]
    fn update_free_fly(&mut self, keys: &PressedKeys, dt: f32) {
        let forward = self.fly_forward();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let mut dir = Vec3::ZERO;

        if keys.contains(&KeyCode::KeyW) {
            dir += forward;
        }
        if keys.contains(&KeyCode::KeyS) {
            dir -= forward;
        }
        if keys.contains(&KeyCode::KeyD) {
            dir += right;
        }
        if keys.contains(&KeyCode::KeyA) {
            dir -= right;
        }
        if keys.contains(&KeyCode::KeyE) || keys.contains(&KeyCode::Space) {
            dir += Vec3::Y;
        }
        if keys.contains(&KeyCode::KeyQ) || keys.contains(&KeyCode::ControlLeft) {
            dir -= Vec3::Y;
        }

        if dir.length_squared() > 1e-6 {
            let boost = if keys.contains(&KeyCode::ShiftLeft) || keys.contains(&KeyCode::ShiftRight)
            {
                2.5
            } else {
                1.0
            };
            self.fly_pos += dir.normalize() * (self.fly_speed * boost * dt);
        }
    }

    fn playtest_move_dir(&self, keys: &PressedKeys) -> Vec3 {
        let forward = Vec3::new(-self.play_yaw.sin(), 0.0, -self.play_yaw.cos()).normalize_or_zero();
        let right = Vec3::new(self.play_yaw.cos(), 0.0, -self.play_yaw.sin()).normalize_or_zero();
        let mut dir = Vec3::ZERO;
        if keys.contains(&KeyCode::KeyW) || keys.contains(&KeyCode::ArrowUp) {
            dir += forward;
        }
        if keys.contains(&KeyCode::KeyS) || keys.contains(&KeyCode::ArrowDown) {
            dir -= forward;
        }
        if keys.contains(&KeyCode::KeyD) || keys.contains(&KeyCode::ArrowRight) {
            dir += right;
        }
        if keys.contains(&KeyCode::KeyA) || keys.contains(&KeyCode::ArrowLeft) {
            dir -= right;
        }
        if dir.length_squared() > 1e-6 {
            dir.normalize()
        } else {
            Vec3::ZERO
        }
    }

    fn playtest_camera(&self, player_pos: Vec3) -> CameraUniformData {
        let target = player_pos + Vec3::new(0.0, 1.4, 0.0);
        let cp = self.play_pitch.cos();
        let offset = Vec3::new(
            self.play_yaw.sin() * cp,
            -self.play_pitch.sin(),
            self.play_yaw.cos() * cp,
        ) * self.play_distance;
        let position = target + offset;
        CameraUniformData {
            position: Vec3::new(position.x, position.y.max(0.6), position.z),
            target,
            up: Vec3::Y,
            mode: CameraMode::default(),
        }
    }

    #[allow(dead_code)]
    fn designer_camera(&self) -> CameraUniformData {
        let forward = self.fly_forward();
        CameraUniformData {
            position: self.fly_pos,
            target: self.fly_pos + forward * 10.0,
            up: Vec3::Y,
            mode: CameraMode::default(),
        }
    }
}

/// Asynchronous messages posted back to the render loop from background AI connector/agent worker threads.
#[cfg(all(feature = "director", feature = "bus"))]
enum BgAgentEvent {
    ModelsDiscovered {
        provider: AiProviderKind,
        endpoint: String,
        manual_refresh: bool,
        result: Result<Vec<String>, String>,
    },
    ConnectorTested {
        result: Result<String, String>,
    },
    ChatCompleted {
        result: Result<EngineChatTurnResult, String>,
    },
    ReviserDispatched {
        reviser_id: String,
        result: Result<BatchExecutionReport, String>,
    },
}

/// Active loaded project session state (simulation + camera + dev director).
struct ActiveSession {
    engine: EngineRunner,
    clock: FixedClock,
    camera: CameraController,
    #[cfg(all(feature = "director", feature = "bus"))]
    director_state: DirectorState,
}

impl ActiveSession {
    fn open(project_root: &std::path::Path, dev_mode: bool) -> Result<Self, AppError> {
        let start_watchers = dev_mode && cfg!(feature = "bus");
        #[cfg_attr(not(feature = "bus"), allow(unused_mut))]
        let mut engine = EngineRunner::load(project_root, start_watchers)?;

        #[cfg(feature = "bus")]
        #[cfg_attr(not(feature = "director"), allow(unused_variables))]
        let daemon_addr_display: Option<String> = if dev_mode {
            match engine.start_bus_daemon() {
                Ok(addr) => {
                    tracing::info!(addr = %addr, "Started background sag-bus IPC daemon");
                    Some(addr.to_string())
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to start background BusDaemon");
                    None
                }
            }
        } else {
            None
        };

        let mut camera = CameraController::default();
        if let Some((pos, _yaw)) = engine.player_pose() {
            camera.fly_pos = pos + Vec3::new(0.0, 12.0, 16.0);
        }

        #[cfg(feature = "director")]
        if dev_mode {
            project_scaffold::record_recent_project(&engine.project_name(), project_root);
        }

        #[cfg(all(feature = "director", feature = "bus"))]
        let director_state = {
            let mut state = DirectorState::new();
            state.daemon_addr_display = daemon_addr_display;
            state
        };

        Ok(Self {
            engine,
            clock: FixedClock::new(),
            camera,
            #[cfg(all(feature = "director", feature = "bus"))]
            director_state,
        })
    }
}

#[cfg(all(feature = "director", feature = "bus"))]
fn current_utc_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(all(feature = "director", feature = "bus"))]
fn compute_camera_look_target(cam_data: &CameraUniformData, designer_mode: bool) -> [f32; 3] {
    if !designer_mode {
        return cam_data.target.to_array();
    }
    let forward = (cam_data.target - cam_data.position).normalize_or_zero();
    if forward.y < -1e-3 && cam_data.position.y > 0.0 {
        let t = (-cam_data.position.y / forward.y).clamp(2.0, 60.0);
        let hit = cam_data.position + forward * t;
        [hit.x, 0.0, hit.z]
    } else {
        cam_data.target.to_array()
    }
}

#[cfg(all(feature = "director", feature = "bus"))]
fn spawn_model_discovery(
    tx: mpsc::Sender<BgAgentEvent>,
    cfg: AiConnectorConfig,
    manual_refresh: bool,
) {
    let provider = cfg.provider;
    let endpoint = cfg.endpoint.clone();
    std::thread::spawn(move || {
        let result = discover_provider_models(&cfg);
        let _ = tx.send(BgAgentEvent::ModelsDiscovered {
            provider,
            endpoint,
            manual_refresh,
            result,
        });
    });
}

#[cfg(all(feature = "director", feature = "bus"))]
fn spawn_connector_test(tx: mpsc::Sender<BgAgentEvent>, cfg: AiConnectorConfig) {
    std::thread::spawn(move || {
        let result = test_connector(&cfg);
        let _ = tx.send(BgAgentEvent::ConnectorTested { result });
    });
}

#[cfg(all(feature = "director", feature = "bus"))]
fn spawn_reviser_dispatch(
    tx: &mpsc::Sender<BgAgentEvent>,
    director_state: &mut DirectorState,
    shared_rt: &Arc<parking_lot::RwLock<sag_bus::ProjectRuntime>>,
    reviser_id: String,
    mut cfg: AiConnectorConfig,
) {
    if director_state.agent_busy {
        director_state.push_toast("AI agent is already working.", 3.0);
        return;
    }
    if cfg.provider == AiProviderKind::ExternalAgent {
        director_state.push_toast(
            "External Agent mode uses the sag CLI / bus daemon rather than in-app dispatch.",
            4.5,
        );
        return;
    }
    cfg.endpoint = cfg.endpoint.trim().to_string();
    cfg.model = cfg.model.trim().to_string();
    if cfg.endpoint.is_empty() || cfg.model.is_empty() {
        director_state.push_toast(
            "Configure a valid AI endpoint and model before dispatching.",
            4.0,
        );
        return;
    }
    if cfg.provider.requires_api_key() && cfg.api_key.trim().is_empty() {
        director_state.push_toast(
            format!(
                "{} requires an API key in AI Connector.",
                cfg.provider.label()
            ),
            4.5,
        );
        return;
    }

    director_state.connector = cfg.clone();
    director_state.agent_busy = true;
    director_state.agent_status_text = Some(format!(
        "Running {} ({}) on {reviser_id}...",
        cfg.provider.label(),
        cfg.model
    ));

    let shared_rt = Arc::clone(shared_rt);
    let tx = tx.clone();
    std::thread::spawn(move || {
        let result = dispatch_reviser_with_connector(&cfg, &shared_rt, &reviser_id);
        let _ = tx.send(BgAgentEvent::ReviserDispatched { reviser_id, result });
    });
}

#[cfg(all(feature = "director", feature = "bus"))]
fn build_launcher_state(
    connector: AiConnectorConfig,
    available_models: Vec<String>,
    connector_status: Option<(bool, String)>,
) -> LauncherState {
    let recent = project_scaffold::load_recent_projects();
    let sample_available = project_scaffold::locate_bundled_sample().is_some();
    let default_parent = project_scaffold::default_projects_parent_dir()
        .to_string_lossy()
        .into_owned();
    let mut launcher = LauncherState::new(recent, sample_available, default_parent);
    launcher.connector = connector;
    launcher.available_models = available_models;
    launcher.connector_status = connector_status;
    launcher
}

/// Top-level windowed application screen.
enum AppScreen {
    #[cfg(all(feature = "director", feature = "bus"))]
    Launcher(Box<LauncherState>),
    Active(Box<ActiveSession>),
}

impl AppScreen {
    fn active_mut(&mut self) -> Option<&mut ActiveSession> {
        match self {
            #[cfg(all(feature = "director", feature = "bus"))]
            Self::Launcher(_) => None,
            Self::Active(session) => Some(session),
        }
    }
}

struct WindowedApp {
    config: WindowedConfig,
    screen: AppScreen,
    keys: PressedKeys,
    jump_pending: bool,
    dash_pending: bool,
    right_mouse_down: bool,
    cursor_pos: Option<(f64, f64)>,
    last_frame: Instant,
    #[allow(dead_code)]
    smoothed_fps: f32,
    window: Option<Arc<Window>>,
    renderer: Option<WgpuRenderer>,
    #[cfg(all(feature = "director", feature = "bus"))]
    overlay: Option<EguiOverlayRenderer>,
    #[cfg(all(feature = "director", feature = "bus"))]
    empty_assets: AssetRegistry,
    #[cfg(all(feature = "director", feature = "bus"))]
    connector: AiConnectorConfig,
    #[cfg(all(feature = "director", feature = "bus"))]
    available_models: Vec<String>,
    #[cfg(all(feature = "director", feature = "bus"))]
    connector_status: Option<(bool, String)>,
    #[cfg(all(feature = "director", feature = "bus"))]
    bg_tx: mpsc::Sender<BgAgentEvent>,
    #[cfg(all(feature = "director", feature = "bus"))]
    bg_rx: mpsc::Receiver<BgAgentEvent>,
    fatal_error: Option<AppError>,
}

impl WindowedApp {
    fn new(config: WindowedConfig) -> Result<Self, AppError> {
        #[cfg(all(feature = "director", feature = "bus"))]
        let (connector, bg_tx, bg_rx) = {
            let cfg = load_connector_config();
            let (tx, rx) = mpsc::channel();
            if config.dev_mode
                && matches!(
                    cfg.provider,
                    AiProviderKind::Ollama | AiProviderKind::LmStudio
                )
            {
                spawn_model_discovery(tx.clone(), cfg.clone(), false);
            }
            (cfg, tx, rx)
        };

        let screen = match &config.project_root {
            Some(path) => {
                #[cfg_attr(not(all(feature = "director", feature = "bus")), allow(unused_mut))]
                let mut session = ActiveSession::open(path, config.dev_mode)?;
                #[cfg(all(feature = "director", feature = "bus"))]
                {
                    session.director_state.connector = connector.clone();
                }
                AppScreen::Active(Box::new(session))
            }
            None => {
                #[cfg(all(feature = "director", feature = "bus"))]
                {
                    if config.dev_mode {
                        AppScreen::Launcher(Box::new(build_launcher_state(
                            connector.clone(),
                            Vec::new(),
                            None,
                        )))
                    } else {
                        let fallback = project_scaffold::locate_bundled_sample()
                            .unwrap_or_else(|| PathBuf::from("samples/arena_proving_ground"));
                        let mut session = ActiveSession::open(&fallback, false)?;
                        session.director_state.connector = connector.clone();
                        AppScreen::Active(Box::new(session))
                    }
                }
                #[cfg(not(all(feature = "director", feature = "bus")))]
                {
                    let fallback = project_scaffold::locate_bundled_sample()
                        .unwrap_or_else(|| PathBuf::from("samples/arena_proving_ground"));
                    AppScreen::Active(Box::new(ActiveSession::open(&fallback, false)?))
                }
            }
        };

        Ok(Self {
            config,
            screen,
            keys: PressedKeys::default(),
            jump_pending: false,
            dash_pending: false,
            right_mouse_down: false,
            cursor_pos: None,
            last_frame: Instant::now(),
            smoothed_fps: 60.0,
            window: None,
            renderer: None,
            #[cfg(all(feature = "director", feature = "bus"))]
            overlay: None,
            #[cfg(all(feature = "director", feature = "bus"))]
            empty_assets: AssetRegistry::new(PathBuf::new()),
            #[cfg(all(feature = "director", feature = "bus"))]
            connector,
            #[cfg(all(feature = "director", feature = "bus"))]
            available_models: Vec::new(),
            #[cfg(all(feature = "director", feature = "bus"))]
            connector_status: None,
            #[cfg(all(feature = "director", feature = "bus"))]
            bg_tx,
            #[cfg(all(feature = "director", feature = "bus"))]
            bg_rx,
            fatal_error: None,
        })
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn poll_bg_agent_events(&mut self) {
        while let Ok(ev) = self.bg_rx.try_recv() {
            match ev {
                BgAgentEvent::ModelsDiscovered {
                    provider,
                    endpoint,
                    manual_refresh,
                    result,
                } => match result {
                    Ok(models) => {
                        let count = models.len();
                        self.available_models = models.clone();
                        if !models.is_empty()
                            && self.connector.provider == provider
                            && (self.connector.model.trim().is_empty()
                                || !models.contains(&self.connector.model))
                        {
                            self.connector.model = models[0].clone();
                        }

                        match &mut self.screen {
                            AppScreen::Launcher(launcher) => {
                                launcher.available_models = models.clone();
                                if !models.is_empty()
                                    && launcher.connector.provider == provider
                                    && (launcher.connector.model.trim().is_empty()
                                        || !models.contains(&launcher.connector.model))
                                {
                                    launcher.connector.model = models[0].clone();
                                }
                                if manual_refresh {
                                    let msg = if count == 0 {
                                        format!(
                                            "Connected to {endpoint}, but no models were returned."
                                        )
                                    } else {
                                        format!(
                                            "Loaded {count} {} model(s) (active: {})",
                                            provider.label(),
                                            launcher.connector.model
                                        )
                                    };
                                    let status = (count > 0, msg);
                                    self.connector_status = Some(status.clone());
                                    launcher.connector_status = Some(status);
                                }
                            }
                            AppScreen::Active(session) => {
                                session.director_state.available_models = models.clone();
                                if !models.is_empty()
                                    && session.director_state.connector.provider == provider
                                    && (session.director_state.connector.model.trim().is_empty()
                                        || !models.contains(&session.director_state.connector.model))
                                {
                                    session.director_state.connector.model = models[0].clone();
                                }
                                if manual_refresh {
                                    let msg = if count == 0 {
                                        format!(
                                            "Connected to {endpoint}, but no models were returned."
                                        )
                                    } else {
                                        format!(
                                            "Loaded {count} {} model(s) (active: {})",
                                            provider.label(),
                                            session.director_state.connector.model
                                        )
                                    };
                                    let status = (count > 0, msg.clone());
                                    self.connector_status = Some(status.clone());
                                    session.director_state.connector_status = Some(status);
                                    session.director_state.push_toast(msg, 3.5);
                                } else if count > 0 {
                                    tracing::info!(
                                        provider = %provider.label(),
                                        count,
                                        active_model = %session.director_state.connector.model,
                                        "Discovered local AI models"
                                    );
                                }
                            }
                        }
                    }
                    Err(err) => {
                        if manual_refresh {
                            let status = (false, err.clone());
                            self.connector_status = Some(status.clone());
                            match &mut self.screen {
                                AppScreen::Launcher(launcher) => {
                                    launcher.connector_status = Some(status);
                                }
                                AppScreen::Active(session) => {
                                    session.director_state.connector_status = Some(status);
                                    session
                                        .director_state
                                        .push_toast(format!("Model refresh failed: {err}"), 4.5);
                                }
                            }
                        } else {
                            tracing::debug!(
                                provider = %provider.label(),
                                endpoint = %endpoint,
                                error = %err,
                                "Startup local model probe skipped"
                            );
                        }
                    }
                },

                BgAgentEvent::ConnectorTested { result } => {
                    let status = match result {
                        Ok(msg) => (true, msg),
                        Err(err) => (false, err),
                    };
                    self.connector_status = Some(status.clone());
                    match &mut self.screen {
                        AppScreen::Launcher(launcher) => {
                            launcher.connector_testing = false;
                            launcher.connector_status = Some(status);
                        }
                        AppScreen::Active(session) => {
                            session.director_state.connector_testing = false;
                            session.director_state.connector_status = Some(status);
                        }
                    }
                }

                BgAgentEvent::ChatCompleted { result } => {
                    if let AppScreen::Active(ref mut session) = self.screen {
                        session.director_state.agent_busy = false;
                        session.director_state.agent_status_text = None;
                        let msg_id = session.director_state.next_chat_id;
                        session.director_state.next_chat_id =
                            session.director_state.next_chat_id.saturating_add(1);
                        match result {
                            Ok(turn) => {
                                let (batch_id, affected_count, verified_ticks) =
                                    if let Some(ref report) = turn.report {
                                        // `execute_batch` already rebuilds `rt.physics`; sync as safety guard.
                                        {
                                            let shared_rt = session.engine.shared_runtime();
                                            let mut rt_guard = shared_rt.write();
                                            let rt = &mut *rt_guard;
                                            rt.physics.rebuild_from_world(&rt.world);
                                        }
                                        let count = report.affected_entities.len();
                                        session.director_state.push_toast(
                                            format!(
                                                "AI Chat committed Batch #{} ({count} object change(s))",
                                                report.batch_id
                                            ),
                                            5.0,
                                        );
                                        (Some(report.batch_id), count, report.verified_ticks)
                                    } else {
                                        (None, 0, 0)
                                    };
                                session.director_state.chat_messages.push(EngineChatMessage {
                                    id: msg_id,
                                    role: ChatRole::Agent,
                                    text: turn.reply_text,
                                    context_tag: Some(turn.context_tag),
                                    batch_id,
                                    affected_count,
                                    verified_ticks,
                                    timestamp_utc: current_utc_secs(),
                                });
                            }
                            Err(err) => {
                                session.director_state.chat_messages.push(EngineChatMessage {
                                    id: msg_id,
                                    role: ChatRole::System,
                                    text: format!("AI Chat error: {err}"),
                                    context_tag: None,
                                    batch_id: None,
                                    affected_count: 0,
                                    verified_ticks: 0,
                                    timestamp_utc: current_utc_secs(),
                                });
                                session
                                    .director_state
                                    .push_toast(format!("AI Chat failed: {err}"), 5.5);
                            }
                        }
                    }
                }

                BgAgentEvent::ReviserDispatched { reviser_id, result } => {
                    if let AppScreen::Active(ref mut session) = self.screen {
                        session.director_state.agent_busy = false;
                        session.director_state.agent_status_text = None;
                        match result {
                            Ok(report) => {
                                // `execute_batch` already rebuilds `rt.physics` atomically; sync here as a safety guard.
                                {
                                    let shared_rt = session.engine.shared_runtime();
                                    let mut rt_guard = shared_rt.write();
                                    let rt = &mut *rt_guard;
                                    rt.physics.rebuild_from_world(&rt.world);
                                }
                                session.director_state.push_toast(
                                    format!(
                                        "Agent applied {reviser_id} -> Batch #{} ({} entity change(s))",
                                        report.batch_id,
                                        report.affected_entities.len()
                                    ),
                                    5.0,
                                );
                            }
                            Err(err) => {
                                session.director_state.push_toast(
                                    format!("Agent failed on {reviser_id}: {err}"),
                                    6.0,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn apply_save_connector_config(&mut self, cfg: AiConnectorConfig) {
        match save_connector_config(&cfg) {
            Ok(_) => {
                self.connector = cfg.clone();
                let status = (true, format!("Saved AI Connector ({})", cfg.provider.label()));
                self.connector_status = Some(status.clone());
                match &mut self.screen {
                    AppScreen::Launcher(launcher) => {
                        launcher.connector = cfg;
                        launcher.connector_status = Some(status);
                    }
                    AppScreen::Active(session) => {
                        session.director_state.connector = cfg;
                        session.director_state.connector_status = Some(status);
                        session
                            .director_state
                            .push_toast("Saved AI Connector", 3.5);
                    }
                }
            }
            Err(err) => {
                let status = (false, err.clone());
                self.connector_status = Some(status.clone());
                match &mut self.screen {
                    AppScreen::Launcher(launcher) => {
                        launcher.connector_status = Some(status);
                        launcher.error_banner =
                            Some(format!("Failed to save AI Connector: {err}"));
                    }
                    AppScreen::Active(session) => {
                        session.director_state.connector_status = Some(status);
                        session
                            .director_state
                            .push_toast(format!("Save AI Connector failed: {err}"), 4.5);
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn start_test_connector(&mut self, cfg: AiConnectorConfig) {
        self.connector = cfg.clone();
        self.connector_status = None;
        match &mut self.screen {
            AppScreen::Launcher(launcher) => {
                launcher.connector = cfg.clone();
                launcher.connector_testing = true;
                launcher.connector_status = None;
            }
            AppScreen::Active(session) => {
                session.director_state.connector = cfg.clone();
                session.director_state.connector_testing = true;
                session.director_state.connector_status = None;
            }
        }
        spawn_connector_test(self.bg_tx.clone(), cfg);
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn start_discover_models(&mut self, cfg: AiConnectorConfig, manual_refresh: bool) {
        self.connector = cfg.clone();
        match &mut self.screen {
            AppScreen::Launcher(launcher) => {
                launcher.connector = cfg.clone();
            }
            AppScreen::Active(session) => {
                session.director_state.connector = cfg.clone();
                if manual_refresh {
                    session.director_state.push_toast(
                        format!("Discovering {} models...", cfg.provider.label()),
                        2.0,
                    );
                }
            }
        }
        spawn_model_discovery(self.bg_tx.clone(), cfg, manual_refresh);
    }

    fn desired_window_title(&self) -> String {
        match &self.screen {
            #[cfg(all(feature = "director", feature = "bus"))]
            AppScreen::Launcher(_) => "Sagittarius Engine — Project Launcher".to_string(),
            AppScreen::Active(session) => format!(
                "Sagittarius Engine — {}{}",
                session.engine.project_name(),
                if self.config.dev_mode {
                    " [Dev Viewport Bridge]"
                } else {
                    " [Shipping]"
                }
            ),
        }
    }

    #[allow(dead_code)]
    fn sync_window_title(&self) {
        if let Some(ref win) = self.window {
            win.set_title(&self.desired_window_title());
        }
    }

    #[allow(dead_code)]
    fn reset_input_state(&mut self) {
        self.keys.clear();
        self.jump_pending = false;
        self.dash_pending = false;
        self.right_mouse_down = false;
    }

    fn is_designer_mode(&self) -> bool {
        #[cfg(all(feature = "director", feature = "bus"))]
        {
            match &self.screen {
                AppScreen::Active(session) => {
                    self.config.dev_mode && session.director_state.mode.is_designer()
                }
                AppScreen::Launcher(_) => false,
            }
        }
        #[cfg(not(all(feature = "director", feature = "bus")))]
        {
            false
        }
    }

    fn egui_wants_keyboard(&self) -> bool {
        #[cfg(all(feature = "director", feature = "bus"))]
        {
            self.overlay
                .as_ref()
                .is_some_and(EguiOverlayRenderer::wants_keyboard_input)
        }
        #[cfg(not(all(feature = "director", feature = "bus")))]
        {
            false
        }
    }

    fn egui_wants_pointer(&self) -> bool {
        #[cfg(all(feature = "director", feature = "bus"))]
        {
            self.overlay
                .as_ref()
                .is_some_and(|ov| ov.wants_pointer_input() || ov.is_pointer_over_area())
        }
        #[cfg(not(all(feature = "director", feature = "bus")))]
        {
            false
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn open_project_from_launcher(&mut self, path: &std::path::Path) {
        if let AppScreen::Launcher(ref launcher) = self.screen {
            self.connector = launcher.connector.clone();
            self.available_models = launcher.available_models.clone();
            self.connector_status = launcher.connector_status.clone();
        }
        match ActiveSession::open(path, self.config.dev_mode) {
            Ok(mut session) => {
                session.director_state.connector = self.connector.clone();
                session.director_state.available_models = self.available_models.clone();
                session.director_state.connector_status = self.connector_status.clone();
                self.reset_input_state();
                self.screen = AppScreen::Active(Box::new(session));
                self.sync_window_title();
            }
            Err(err) => {
                if let AppScreen::Launcher(ref mut launcher) = self.screen {
                    launcher.error_banner =
                        Some(format!("Failed to open '{}': {err}", path.display()));
                }
            }
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn return_to_launcher(&mut self) {
        if let AppScreen::Active(ref mut session) = self.screen {
            self.connector = session.director_state.connector.clone();
            self.available_models = session.director_state.available_models.clone();
            self.connector_status = session.director_state.connector_status.clone();
            session.engine.stop_bus_daemon();
        }
        self.reset_input_state();
        self.screen = AppScreen::Launcher(Box::new(build_launcher_state(
            self.connector.clone(),
            self.available_models.clone(),
            self.connector_status.clone(),
        )));
        self.sync_window_title();
    }

    fn render_and_step(&mut self) {
        let now = Instant::now();
        let real_dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.1);
        self.last_frame = now;
        let inst_fps = 1.0 / real_dt;
        self.smoothed_fps = self.smoothed_fps * 0.9 + inst_fps * 0.1;

        #[cfg(all(feature = "director", feature = "bus"))]
        if matches!(self.screen, AppScreen::Launcher(_)) {
            self.render_launcher_frame();
            return;
        }

        #[cfg(all(feature = "director", feature = "bus"))]
        if self.config.dev_mode {
            self.poll_bg_agent_events();
        }

        let ui_captures_keys = self.egui_wants_keyboard();
        let designer_mode = self.is_designer_mode();

        let (cam_data, scrub_tick) = {
            let Some(session) = self.screen.active_mut() else {
                return;
            };

            #[cfg(all(feature = "director", feature = "bus"))]
            let scrub_tick = if self.config.dev_mode {
                session.director_state.tick_toast(real_dt);
                session.director_state.timeline_tick
            } else {
                None
            };
            #[cfg(not(all(feature = "director", feature = "bus")))]
            let scrub_tick: Option<u64> = None;

            // Update free-fly camera in Bridge Designer mode.
            if designer_mode && !ui_captures_keys {
                session.camera.update_free_fly(&self.keys, real_dt);
            }

            // Advance deterministic 60 Hz simulation when not paused on a scrubbed timeline tick.
            if scrub_tick.is_none() {
                let steps = session.clock.advance_clamped(real_dt, 4);
                let commit_snapshots = self.config.dev_mode;
                for _ in 0..steps {
                    let input = if !designer_mode && !ui_captures_keys {
                        InputFrame {
                            move_dir: session.camera.playtest_move_dir(&self.keys),
                            jump_pressed: self.jump_pending,
                            dash_pressed: self.dash_pending,
                            fire_pressed: false,
                        }
                    } else {
                        InputFrame::default()
                    };
                    self.jump_pending = false;
                    self.dash_pending = false;
                    let _ =
                        session
                            .engine
                            .step_fixed(&input, session.clock.fixed_dt, commit_snapshots);
                }
            } else {
                self.jump_pending = false;
                self.dash_pending = false;
            }

            let player_pos = session
                .engine
                .player_pose()
                .map(|(p, _)| p)
                .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
            let cam_data = if designer_mode {
                session.camera.designer_camera()
            } else {
                session.camera.playtest_camera(player_pos)
            };

            (cam_data, scrub_tick)
        };

        #[cfg(all(feature = "director", feature = "bus"))]
        if self.config.dev_mode {
            self.render_dev_frame(cam_data, scrub_tick);
            return;
        }

        let Some(session) = self.screen.active_mut() else {
            return;
        };
        let frame = session.engine.extract_render_frame(
            cam_data,
            false,
            Vec::new(),
            scrub_tick,
            |_| HIGHLIGHT_NONE,
        );

        if let Some(ref mut renderer) = self.renderer {
            let render_res = session
                .engine
                .with_assets(|assets| renderer.render_frame(&frame, assets));
            if let Err(err) = render_res {
                tracing::warn!(error = %err, "Frame render error");
            }
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn render_launcher_frame(&mut self) {
        self.poll_bg_agent_events();

        let mut action: Option<LauncherAction> = None;
        if let (Some(ref window), Some(ref mut overlay), AppScreen::Launcher(ref mut launcher)) =
            (&self.window, &mut self.overlay, &mut self.screen)
        {
            action = overlay.prepare_frame(window, |ctx| draw_launcher_ui(ctx, launcher));
        }

        if let Some(ref mut renderer) = self.renderer {
            let width = renderer.width();
            let height = renderer.height();
            let overlay_opt = &mut self.overlay;
            let bg_frame = RenderFrameInput {
                fog_color: [0.047, 0.059, 0.086],
                ..RenderFrameInput::default()
            };
            let render_res = renderer.render_frame_with_overlay(
                &bg_frame,
                &self.empty_assets,
                |device, queue, encoder, view| {
                    if let Some(ref mut ov) = overlay_opt {
                        ov.render_prepared(device, queue, encoder, view, width, height);
                    }
                },
            );
            if let Err(err) = render_res {
                tracing::warn!(error = %err, "Launcher frame render error");
            }
        }

        if let Some(launcher_action) = action {
            self.execute_launcher_action(launcher_action);
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn execute_launcher_action(&mut self, action: LauncherAction) {
        match action {
            LauncherAction::OpenProject(path) => {
                self.open_project_from_launcher(&path);
            }
            LauncherAction::BrowseFolder => {
                if let Some(folder) = rfd::FileDialog::new()
                    .set_title("Open Sagittarius Project Folder")
                    .pick_folder()
                {
                    self.open_project_from_launcher(&folder);
                }
            }
            LauncherAction::CreateProject {
                name,
                parent_dir,
                template,
            } => match project_scaffold::scaffold_new_project(&parent_dir, &name, template) {
                Ok(project_dir) => {
                    self.open_project_from_launcher(&project_dir);
                }
                Err(err) => {
                    if let AppScreen::Launcher(ref mut launcher) = self.screen {
                        launcher.error_banner = Some(format!("Create project failed: {err}"));
                    }
                }
            },
            LauncherAction::OpenBuiltInSample => {
                if let Some(sample_dir) = project_scaffold::locate_bundled_sample() {
                    self.open_project_from_launcher(&sample_dir);
                } else if let AppScreen::Launcher(ref mut launcher) = self.screen {
                    launcher.sample_available = false;
                    launcher.error_banner = Some(
                        "Built-in sample 'samples/arena_proving_ground' was not found."
                            .to_string(),
                    );
                }
            }
            LauncherAction::SaveConnectorConfig(cfg) => {
                self.apply_save_connector_config(cfg);
            }
            LauncherAction::TestConnector(cfg) => {
                self.start_test_connector(cfg);
            }
            LauncherAction::DiscoverConnectorModels(cfg) => {
                self.start_discover_models(cfg, true);
            }
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn render_dev_frame(&mut self, cam_data: CameraUniformData, scrub_tick: Option<u64>) {
        let render_stats = self
            .renderer
            .as_ref()
            .map(RenderBackend::stats)
            .unwrap_or_default();

        let (frame, actions) = {
            let AppScreen::Active(ref mut session) = self.screen else {
                return;
            };
            let shared_rt = session.engine.shared_runtime();

            // Observe newly arrived Change-Ledger batches & build Volume overlays + highlights.
            let (volume_overlays, ledger_snapshot, entity_flags) = {
                let rt = shared_rt.read();
                session.director_state.observe_ledger_updates(&rt.ledger);
                let overlays = build_volume_overlays(
                    &rt.volumes,
                    session.director_state.selected_volume.as_deref(),
                    session.director_state.mode.is_designer()
                        && session.director_state.layers.volumes,
                );
                let mut flags_map = std::collections::BTreeMap::new();
                for eid in rt.world.entities() {
                    flags_map.insert(eid.canonical().raw(), eid.flags());
                }
                (overlays, rt.ledger.clone(), flags_map)
            };

            let selected_entity = session.director_state.selected_entity;
            let layers = session.director_state.layers;
            let frame = session.engine.extract_render_frame(
                cam_data,
                false,
                volume_overlays,
                scrub_tick,
                |eid| {
                    let flags = entity_flags
                        .get(&eid.canonical().raw())
                        .copied()
                        .unwrap_or(eid.flags());
                    compute_entity_highlight(
                        eid.raw(),
                        flags,
                        selected_entity,
                        &ledger_snapshot,
                        &layers,
                    )
                },
            );

            // Prepare egui HUD frame & collect DirectorActions.
            let mut actions = Vec::new();
            if let (Some(ref window), Some(ref mut overlay)) = (&self.window, &mut self.overlay) {
                let look_target = compute_camera_look_target(
                    &cam_data,
                    session.director_state.mode.is_designer(),
                );
                session.director_state.camera_look_target = Some(look_target);
                let dispatcher_enabled =
                    session.director_state.connector.provider != AiProviderKind::ExternalAgent;
                let dash_cd = session.engine.player_dash_cooldown_status();
                let rt = shared_rt.read();
                let mut snap = DirectorViewSnapshot::from_runtime(
                    &rt,
                    session.director_state.selected_entity,
                    self.smoothed_fps,
                    render_stats,
                    dispatcher_enabled,
                )
                .with_player_dash_cd(dash_cd);
                if snap.player_config_refs.is_empty() {
                    if let Some(player_refs) = rt
                        .world
                        .entities()
                        .into_iter()
                        .find(|&eid| rt.world.get_player_controlled(eid).is_some())
                        .and_then(|eid| rt.world.get_semantic_meta(eid))
                        .map(|m| m.config_refs.clone())
                    {
                        snap.player_config_refs = player_refs;
                    }
                }
                if let Some(ref sel_vol) = session.director_state.selected_volume {
                    snap = snap.load_volume_brief_from_disk(&rt.project_root, sel_vol);
                }
                let director_state = &mut session.director_state;
                actions = overlay.prepare_frame(window, |ctx| {
                    draw_director_ui(ctx, director_state, &snap)
                });
            }

            // Render 3D scene + composite egui overlay in one GPU submission.
            if let Some(ref mut renderer) = self.renderer {
                let width = renderer.width();
                let height = renderer.height();
                let overlay_opt = &mut self.overlay;
                let render_res = session.engine.with_assets(|assets| {
                    renderer.render_frame_with_overlay(
                        &frame,
                        assets,
                        |device, queue, encoder, view| {
                            if let Some(ref mut ov) = overlay_opt {
                                ov.render_prepared(device, queue, encoder, view, width, height);
                            }
                        },
                    )
                });
                if let Err(err) = render_res {
                    tracing::warn!(error = %err, "Dev frame render error");
                }
            }

            (frame, actions)
        };

        if !actions.is_empty() {
            self.execute_director_actions(actions, cam_data, &frame);
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn execute_director_actions(
        &mut self,
        actions: Vec<DirectorAction>,
        cam_data: CameraUniformData,
        frame: &RenderFrameInput,
    ) {
        let cam_pose = CameraPose {
            position: cam_data.position.to_array(),
            target: cam_data.target.to_array(),
            fov_deg: 60.0,
        };

        let mut return_to_launcher = false;
        let mut deferred_save_connector: Option<AiConnectorConfig> = None;
        let mut deferred_test_connector: Option<AiConnectorConfig> = None;
        let mut deferred_discover_models: Option<AiConnectorConfig> = None;
        let bg_tx = self.bg_tx.clone();

        if let AppScreen::Active(ref mut session) = self.screen {
            let shared_rt = session.engine.shared_runtime();

            for action in actions {
                match action {
                    DirectorAction::CreateVolume(volume, brief_md) => {
                        let vol_id = volume.id.clone();
                        let batch = CommandBatch {
                            actor: ActorKind::Human,
                            reason: format!("Author InformativeVolume '{vol_id}'"),
                            ops: vec![BusOp::UpsertVolume {
                                volume,
                                brief_markdown: Some(brief_md),
                            }],
                            ..CommandBatch::default()
                        };
                        let res = shared_rt.write().execute_batch(batch);
                        match res {
                            Ok(_) => {
                                session.director_state.selected_volume = Some(vol_id.clone());
                                session
                                    .director_state
                                    .push_toast(format!("Saved volume {vol_id}"), 3.5);
                            }
                            Err(diags) => {
                                let msg = diags
                                    .first()
                                    .map(|d| d.message.clone())
                                    .unwrap_or_else(|| "Volume save failed".to_string());
                                session.director_state.push_toast(msg, 4.5);
                            }
                        }
                    }

                    DirectorAction::CreateReviser {
                        target,
                        message,
                        allow_lock_override,
                        dispatch_now,
                    } => {
                        let batch = CommandBatch {
                            actor: ActorKind::Human,
                            reason: "Create viewport Reviser note".to_string(),
                            ops: vec![BusOp::CreateReviser {
                                target,
                                message,
                                author: Some("human".to_string()),
                                allow_lock_override,
                                camera_pose: Some(cam_pose),
                            }],
                            ..CommandBatch::default()
                        };
                        let res = shared_rt.write().execute_batch(batch);
                        match res {
                            Ok(report) => {
                                let rev_id = report
                                    .created_revisers
                                    .first()
                                    .cloned()
                                    .unwrap_or_else(|| "reviser".to_string());
                                if dispatch_now {
                                    let cfg = session.director_state.connector.clone();
                                    session.director_state.push_toast(
                                        format!("Created {rev_id} — running {}...", cfg.model),
                                        3.5,
                                    );
                                    spawn_reviser_dispatch(
                                        &bg_tx,
                                        &mut session.director_state,
                                        &shared_rt,
                                        rev_id,
                                        cfg,
                                    );
                                } else {
                                    session.director_state.push_toast(
                                        format!("Created {rev_id} (saved to world/revisers/)"),
                                        4.0,
                                    );
                                }
                            }
                            Err(diags) => {
                                let msg = diags
                                    .first()
                                    .map(|d| d.message.clone())
                                    .unwrap_or_else(|| "Failed to create Reviser".to_string());
                                session.director_state.push_toast(msg, 4.5);
                            }
                        }
                    }

                    DirectorAction::DispatchReviser {
                        reviser_id,
                        endpoint,
                        model,
                    } => {
                        let mut cfg = session.director_state.connector.clone();
                        if !endpoint.trim().is_empty() {
                            cfg.endpoint = endpoint.trim().to_string();
                        }
                        if !model.trim().is_empty() {
                            cfg.model = model.trim().to_string();
                        }
                        spawn_reviser_dispatch(
                            &bg_tx,
                            &mut session.director_state,
                            &shared_rt,
                            reviser_id,
                            cfg,
                        );
                    }

                    DirectorAction::RefreshOllamaModels(endpoint) => {
                        let mut cfg = session.director_state.connector.clone();
                        cfg.endpoint = endpoint.trim().to_string();
                        deferred_discover_models = Some(cfg);
                    }

                    DirectorAction::SaveConnectorConfig(cfg) => {
                        deferred_save_connector = Some(cfg);
                    }

                    DirectorAction::TestConnector(cfg) => {
                        deferred_test_connector = Some(cfg);
                    }

                    DirectorAction::DiscoverConnectorModels(cfg) => {
                        deferred_discover_models = Some(cfg);
                    }

                    DirectorAction::SendEngineChat { text } => {
                        let trimmed = text.trim().to_string();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if session.director_state.agent_busy {
                            session
                                .director_state
                                .push_toast("AI agent is already working.", 3.0);
                            continue;
                        }
                        let cfg = session.director_state.connector.clone();
                        let look_target = compute_camera_look_target(
                            &cam_data,
                            session.director_state.mode.is_designer(),
                        );
                        let chat_ctx = EngineChatContext {
                            selected_entity: session.director_state.selected_entity,
                            selected_volume: session.director_state.selected_volume.clone(),
                            camera_pos: cam_data.position.to_array(),
                            camera_target: look_target,
                            active_mode: session.director_state.mode.label().to_string(),
                        };
                        let context_tag = {
                            let rt = shared_rt.read();
                            format_context_tag(&rt, &chat_ctx)
                        };
                        // Snapshot prior history BEFORE appending the new user turn because
                        // `run_engine_chat_turn` appends the current `user_text` itself.
                        let history = session.director_state.chat_messages.clone();
                        let msg_id = session.director_state.next_chat_id;
                        session.director_state.next_chat_id =
                            session.director_state.next_chat_id.saturating_add(1);
                        session.director_state.chat_messages.push(EngineChatMessage {
                            id: msg_id,
                            role: ChatRole::User,
                            text: trimmed.clone(),
                            context_tag: Some(context_tag),
                            batch_id: None,
                            affected_count: 0,
                            verified_ticks: 0,
                            timestamp_utc: current_utc_secs(),
                        });
                        let label = if cfg.model.trim().is_empty() {
                            cfg.provider.label().to_string()
                        } else {
                            cfg.model.clone()
                        };
                        session.director_state.agent_busy = true;
                        session.director_state.agent_status_text =
                            Some(format!("{label} thinking..."));

                        let rt_for_thread = Arc::clone(&shared_rt);
                        let tx = bg_tx.clone();
                        std::thread::spawn(move || {
                            let result = run_engine_chat_turn(
                                &cfg,
                                &rt_for_thread,
                                &chat_ctx,
                                &history,
                                &trimmed,
                            );
                            let _ = tx.send(BgAgentEvent::ChatCompleted { result });
                        });
                    }

                    DirectorAction::ClearEngineChat => {
                        session.director_state.chat_messages.clear();
                    }

                    DirectorAction::ReturnToLauncher => {
                        return_to_launcher = true;
                        break;
                    }

                    DirectorAction::AcknowledgeBatch(batch_id) => {
                        let res = shared_rt.write().acknowledge_batch(batch_id);
                        match res {
                            Ok(()) => session
                                .director_state
                                .push_toast(format!("Acknowledged Batch #{batch_id}"), 3.0),
                            Err(diag) => session.director_state.push_toast(diag.message, 4.0),
                        }
                    }

                    DirectorAction::RevertBatch(batch_id) => {
                        let res = shared_rt.write().revert_batch(batch_id);
                        match res {
                            Ok(()) => session
                                .director_state
                                .push_toast(format!("Reverted Batch #{batch_id}"), 3.5),
                            Err(diag) => session.director_state.push_toast(diag.message, 4.0),
                        }
                    }

                    DirectorAction::ToggleHumanLock { entity_id, locked } => {
                        let res = shared_rt
                            .write()
                            .set_entity_lock(EntityId(entity_id), locked);
                        match res {
                            Ok(_) => {
                                let state_str = if locked {
                                    "Pinned (HumanLocked)"
                                } else {
                                    "Unlocked"
                                };
                                session
                                    .director_state
                                    .push_toast(format!("Entity {entity_id}: {state_str}"), 3.0);
                            }
                            Err(diag) => session.director_state.push_toast(diag.message, 4.0),
                        }
                    }

                    DirectorAction::SetHumanConfig {
                        config,
                        field,
                        value,
                    } => {
                        let mut rt = shared_rt.write();
                        match rt.configs.set_human(&config, &field, value) {
                            Ok(()) => {
                                if let Err(err) = rt.configs.save_config(&config) {
                                    tracing::warn!(
                                        config = %config,
                                        error = %err,
                                        "Failed to persist human-tuned config to disk"
                                    );
                                }
                            }
                            Err(err) => {
                                session
                                    .director_state
                                    .push_toast(format!("Config error: {err}"), 4.0);
                            }
                        }
                    }

                    DirectorAction::SeekTimelineTick(tick_opt) => {
                        session.director_state.timeline_tick = tick_opt;
                    }

                    DirectorAction::RevertToTick(tick) => {
                        let res = {
                            let mut rt_guard = shared_rt.write();
                            let rt = &mut *rt_guard;
                            let r = rt.world.restore_snapshot(tick);
                            if r.is_ok() {
                                rt.physics.rebuild_from_world(&rt.world);
                                rt.world.sync_hierarchy();
                                rt.world_rev = rt.world_rev.saturating_add(1);
                            }
                            r
                        };
                        match res {
                            Ok(()) => {
                                session.director_state.timeline_tick = None;
                                session
                                    .director_state
                                    .push_toast(format!("Reverted world to tick {tick}"), 3.5);
                            }
                            Err(err) => {
                                session
                                    .director_state
                                    .push_toast(format!("Snapshot revert failed: {err}"), 4.0);
                            }
                        }
                    }

                    DirectorAction::RequestVisionCapture => {
                        let out_dir = {
                            let rt = shared_rt.read();
                            rt.project_root
                                .join(".sag_cache")
                                .join("captures")
                                .join(format!("tick_{}", rt.world.tick()))
                        };
                        let req = VisionCaptureRequest {
                            width: 640,
                            height: 360,
                            passes: vec![
                                VisionPassKind::Rgb,
                                VisionPassKind::Depth,
                                VisionPassKind::SemanticId,
                                VisionPassKind::NavmeshWireframe,
                            ],
                        };
                        if let Some(ref mut renderer) = self.renderer {
                            let res = session.engine.with_assets(|assets| {
                                renderer.capture_vision_passes(&req, frame, assets, &out_dir)
                            });
                            match res {
                                Ok(_) => session.director_state.push_toast(
                                    format!("Captured vision passes -> {}", out_dir.display()),
                                    4.0,
                                ),
                                Err(err) => session
                                    .director_state
                                    .push_toast(format!("Vision capture failed: {err}"), 4.5),
                            }
                        }
                    }

                    DirectorAction::AutoFitSlotOverride(slot_id) => {
                        let res = shared_rt.write().assets.auto_fit_slot(&slot_id);
                        match res {
                            Ok(_) => session
                                .director_state
                                .push_toast(format!("Auto-fit override for {slot_id}"), 3.5),
                            Err(err) => session
                                .director_state
                                .push_toast(format!("Auto-fit failed: {err}"), 4.5),
                        }
                    }

                    DirectorAction::SetEntityTransform {
                        entity_id,
                        position,
                        rotation_deg,
                        scale,
                        auto_lock,
                    } => {
                        // `sag-director` emits `rotation_deg` in `[yaw, pitch, roll]` (YXZ) order,
                        // whereas `ProjectRuntime::set_entity_transform_human` expects `[pitch, yaw, roll]`.
                        let bus_rot_deg = [rotation_deg[1], rotation_deg[0], rotation_deg[2]];
                        let res = shared_rt.write().set_entity_transform_human(
                            EntityId(entity_id),
                            Vec3::from_array(position),
                            bus_rot_deg,
                            Vec3::from_array(scale),
                            auto_lock,
                        );
                        if let Err(diag) = res {
                            session.director_state.push_toast(diag.message, 4.0);
                        }
                    }

                    DirectorAction::PlaceVolumeHere { name, brief } => {
                        let forward = (cam_data.target - cam_data.position).normalize_or_zero();
                        let center_xz = if forward.y < -1e-3 {
                            let t = (-cam_data.position.y / forward.y).clamp(6.0, 25.0);
                            let hit = cam_data.position + forward * t;
                            (hit.x, hit.z)
                        } else {
                            let horiz = Vec3::new(forward.x, 0.0, forward.z).normalize_or_zero();
                            let dir = if horiz.length_squared() > 1e-4 {
                                horiz
                            } else {
                                Vec3::NEG_Z
                            };
                            let hit = cam_data.position + dir * 12.0;
                            (hit.x, hit.z)
                        };
                        let cx = (center_xz.0 * 10.0).round() * 0.1;
                        let cz = (center_xz.1 * 10.0).round() * 0.1;

                        let display_name = if name.trim().is_empty() {
                            "New Volume".to_string()
                        } else {
                            name.trim().to_string()
                        };
                        let base_id = volume_id_from_name(&display_name);
                        let vol_id = {
                            let rt = shared_rt.read();
                            if !rt.volumes.contains_key(&base_id) {
                                base_id
                            } else {
                                let mut idx = 2u32;
                                loop {
                                    let candidate = format!("{base_id}_{idx}");
                                    if !rt.volumes.contains_key(&candidate) {
                                        break candidate;
                                    }
                                    idx += 1;
                                }
                            }
                        };

                        let volume = InformativeVolume {
                            id: vol_id.clone(),
                            name: display_name,
                            shape: VolumeShape::OrientedBox {
                                center: [cx, 3.0, cz],
                                half_extents: [5.0, 3.0, 5.0],
                                yaw_deg: 0.0,
                            },
                            brief_path: "brief.md".to_string(),
                            ref_images: Vec::new(),
                            constraints: VolumeConstraints::default(),
                            locked: false,
                        };
                        let batch = CommandBatch {
                            actor: ActorKind::Human,
                            reason: format!("Place InformativeVolume '{vol_id}'"),
                            ops: vec![BusOp::UpsertVolume {
                                volume,
                                brief_markdown: Some(brief),
                            }],
                            ..CommandBatch::default()
                        };
                        let res = shared_rt.write().execute_batch(batch);
                        match res {
                            Ok(_) => {
                                session.director_state.select_volume(Some(vol_id.clone()));
                                session
                                    .director_state
                                    .push_toast(format!("Placed volume {vol_id}"), 3.5);
                            }
                            Err(diags) => {
                                let msg = diags
                                    .first()
                                    .map(|d| d.message.clone())
                                    .unwrap_or_else(|| "Volume placement failed".to_string());
                                session.director_state.push_toast(msg, 4.5);
                            }
                        }
                    }

                    DirectorAction::UpdateVolume(volume, brief_md) => {
                        let vol_id = volume.id.clone();
                        let mut rt = shared_rt.write();
                        if rt.project_root.is_dir() {
                            if let Err(err) =
                                save_volume_to_project(&rt.project_root, &volume, Some(&brief_md))
                            {
                                tracing::warn!(
                                    volume = %vol_id,
                                    error = %err,
                                    "Failed to persist live volume update"
                                );
                            }
                        }
                        rt.volumes.insert(vol_id, volume);
                        rt.world_rev = rt.world_rev.saturating_add(1);
                    }

                    DirectorAction::DeleteVolume(vol_id) => {
                        let res = shared_rt.write().delete_volume(&vol_id);
                        match res {
                            Ok(()) => {
                                if session.director_state.selected_volume.as_deref()
                                    == Some(vol_id.as_str())
                                {
                                    session.director_state.selected_volume = None;
                                    session.director_state.edit_volume_loaded_id = None;
                                }
                                session
                                    .director_state
                                    .push_toast(format!("Deleted volume {vol_id}"), 3.5);
                            }
                            Err(diag) => session.director_state.push_toast(diag.message, 4.5),
                        }
                    }

                    DirectorAction::ResolveReviser(reviser_id) => {
                        let res = shared_rt.write().resolve_reviser(&reviser_id);
                        match res {
                            Ok(()) => session
                                .director_state
                                .push_toast(format!("Resolved {reviser_id}"), 3.0),
                            Err(diag) => session.director_state.push_toast(diag.message, 4.0),
                        }
                    }

                    DirectorAction::DeleteReviser(reviser_id) => {
                        let res = shared_rt.write().delete_reviser(&reviser_id);
                        match res {
                            Ok(()) => session
                                .director_state
                                .push_toast(format!("Deleted {reviser_id}"), 3.0),
                            Err(diag) => session.director_state.push_toast(diag.message, 4.0),
                        }
                    }

                    DirectorAction::ClearResolvedRevisers => {
                        let removed = shared_rt.write().clear_resolved_revisers();
                        session.director_state.push_toast(
                            format!("Cleared {removed} resolved Reviser(s)"),
                            3.0,
                        );
                    }
                }
            }
        }

        if let Some(cfg) = deferred_save_connector {
            self.apply_save_connector_config(cfg);
        }
        if let Some(cfg) = deferred_test_connector {
            self.start_test_connector(cfg);
        }
        if let Some(cfg) = deferred_discover_models {
            self.start_discover_models(cfg, true);
        }

        if return_to_launcher {
            self.return_to_launcher();
        }
    }
}

impl ApplicationHandler for WindowedApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title(self.desired_window_title())
            .with_inner_size(LogicalSize::new(self.config.width, self.config.height));

        match event_loop.create_window(attrs) {
            Ok(win) => {
                let win = Arc::new(win);
                let size = win.inner_size();
                match WgpuRenderer::new_windowed(
                    Arc::clone(&win),
                    size.width.max(1),
                    size.height.max(1),
                ) {
                    Ok(renderer) => {
                        #[cfg(all(feature = "director", feature = "bus"))]
                        if self.config.dev_mode {
                            self.overlay = Some(EguiOverlayRenderer::new(
                                renderer.device(),
                                renderer.surface_format(),
                                &win,
                            ));
                        }
                        self.renderer = Some(renderer);
                        self.window = Some(win);
                    }
                    Err(err) => {
                        self.fatal_error = Some(AppError::Render(err));
                        event_loop.exit();
                    }
                }
            }
            Err(err) => {
                self.fatal_error = Some(AppError::Message(format!("create_window failed: {err}")));
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        #[cfg(all(feature = "director", feature = "bus"))]
        let egui_consumed = if self.config.dev_mode {
            if let (Some(ref win), Some(ref mut overlay)) = (&self.window, &mut self.overlay) {
                overlay.on_window_event(win, &event).consumed
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(all(feature = "director", feature = "bus")))]
        let egui_consumed = false;

        match event {
            WindowEvent::CloseRequested => {
                #[cfg(feature = "bus")]
                if let AppScreen::Active(ref mut session) = self.screen {
                    session.engine.stop_bus_daemon();
                }
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(ref mut renderer) = self.renderer {
                    renderer.resize(new_size.width.max(1), new_size.height.max(1));
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            let fresh = self.keys.insert(code);
                            if fresh {
                                let wants_kb = self.egui_wants_keyboard();
                                #[cfg(all(feature = "director", feature = "bus"))]
                                if self.config.dev_mode && !wants_kb {
                                    if let AppScreen::Active(ref mut session) = self.screen {
                                        if session.director_state.handle_key_shortcut(code) {
                                            return;
                                        }
                                    }
                                }

                                if matches!(self.screen, AppScreen::Active(_))
                                    && !self.is_designer_mode()
                                    && !wants_kb
                                {
                                    match code {
                                        KeyCode::Space => self.jump_pending = true,
                                        KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                                            self.dash_pending = true;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        ElementState::Released => {
                            self.keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if !matches!(self.screen, AppScreen::Active(_)) {
                    return;
                }

                if button == MouseButton::Right {
                    if state == ElementState::Pressed && !egui_consumed {
                        self.right_mouse_down = true;
                    } else if state == ElementState::Released {
                        self.right_mouse_down = false;
                    }
                }

                #[cfg(all(feature = "director", feature = "bus"))]
                if button == MouseButton::Left
                    && state == ElementState::Pressed
                    && self.is_designer_mode()
                    && !egui_consumed
                    && !self.egui_wants_pointer()
                {
                    if let (
                        Some((cx, cy)),
                        Some(ref renderer),
                        AppScreen::Active(ref mut session),
                    ) = (self.cursor_pos, &self.renderer, &mut self.screen)
                    {
                        let px = cx.max(0.0) as u32;
                        let py = cy.max(0.0) as u32;
                        let cam_data = session.camera.designer_camera();
                        let (ray_origin, ray_dir) = ray_from_cursor(
                            cx as f32,
                            cy as f32,
                            renderer.width(),
                            renderer.height(),
                            &cam_data,
                        );
                        match session.director_state.select_mode {
                            SelectMode::Volumes => {
                                let shared_rt = session.engine.shared_runtime();
                                let hit = {
                                    let rt = shared_rt.read();
                                    pick_volume_by_ray(ray_origin, ray_dir, &rt.volumes)
                                };
                                session.director_state.select_volume(hit);
                            }
                            SelectMode::Objects => {
                                let picked = renderer.pick_entity_at(px, py);
                                session.director_state.select_entity(picked);
                            }
                            SelectMode::Smart => {
                                let picked = renderer.pick_entity_at(px, py);
                                let shared_rt = session.engine.shared_runtime();
                                let vol_hit = {
                                    let rt = shared_rt.read();
                                    let is_floor = picked.is_some_and(|raw_id| {
                                        rt.world.get_semantic_meta(EntityId(raw_id)).is_some_and(
                                            |m| {
                                                m.role.eq_ignore_ascii_case("floor")
                                                    || m.slot_id == "slot://env/arena_floor"
                                            },
                                        )
                                    });
                                    if picked.is_none() || is_floor {
                                        pick_volume_by_ray(ray_origin, ray_dir, &rt.volumes)
                                    } else {
                                        None
                                    }
                                };
                                if let Some(vol_id) = vol_hit {
                                    session.director_state.select_volume(Some(vol_id));
                                } else {
                                    session.director_state.select_entity(picked);
                                }
                            }
                        }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !egui_consumed && !self.egui_wants_pointer() {
                    let scroll_lines = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 40.0,
                    };
                    if scroll_lines.abs() > 1e-4 {
                        let designer = self.is_designer_mode();
                        if let Some(session) = self.screen.active_mut() {
                            if designer {
                                let new_speed = session.camera.adjust_fly_speed(scroll_lines);
                                #[cfg(all(feature = "director", feature = "bus"))]
                                session
                                    .director_state
                                    .push_toast(format!("Fly speed: {new_speed:.1} m/s"), 1.2);
                                #[cfg(not(all(feature = "director", feature = "bus")))]
                                let _ = new_speed;
                            } else {
                                session.camera.zoom_play_distance(scroll_lines);
                            }
                        }
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((prev_x, prev_y)) = self.cursor_pos {
                    if self.right_mouse_down {
                        let dx = (position.x - prev_x) as f32;
                        let dy = (position.y - prev_y) as f32;
                        let designer = self.is_designer_mode();
                        if let Some(session) = self.screen.active_mut() {
                            session.camera.apply_mouse_delta(dx, dy, designer);
                        }
                    }
                }
                self.cursor_pos = Some((position.x, position.y));
            }
            WindowEvent::RedrawRequested => {
                self.render_and_step();
                if let Some(ref win) = self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }
}

/// Unprojects a window-space cursor coordinate `(cx, cy)` (top-left origin) into a world-space
/// ray `(origin, unit_dir)` matching `CameraUniformData::view_proj`.
#[cfg(all(feature = "director", feature = "bus"))]
pub(crate) fn ray_from_cursor(
    cx: f32,
    cy: f32,
    width: u32,
    height: u32,
    cam_data: &CameraUniformData,
) -> (Vec3, Vec3) {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let aspect = w / h;
    let ndc_x = (cx / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (cy / h) * 2.0;

    let inv_vp = cam_data.view_proj(aspect).inverse();
    let near_h = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let far_h = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);

    let near = if near_h.w.abs() > 1e-6 {
        near_h.truncate() / near_h.w
    } else {
        cam_data.position
    };
    let far = if far_h.w.abs() > 1e-6 {
        far_h.truncate() / far_h.w
    } else {
        cam_data.target
    };
    let dir = (far - near).normalize_or_zero();
    let origin = if cam_data.is_orthographic() {
        near
    } else {
        cam_data.position
    };
    (origin, dir)
}

#[cfg(all(feature = "director", feature = "bus"))]
fn ray_intersect_aabb(origin: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;

    let orig_arr = origin.to_array();
    let dir_arr = dir.to_array();
    let min_arr = min.to_array();
    let max_arr = max.to_array();

    for i in 0..3 {
        if dir_arr[i].abs() < 1e-7 {
            if orig_arr[i] < min_arr[i] || orig_arr[i] > max_arr[i] {
                return None;
            }
        } else {
            let inv_d = 1.0 / dir_arr[i];
            let mut t1 = (min_arr[i] - orig_arr[i]) * inv_d;
            let mut t2 = (max_arr[i] - orig_arr[i]) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }

    if tmax < 0.0 {
        return None;
    }
    Some(if tmin >= 0.0 { tmin } else { tmax })
}

#[cfg(all(feature = "director", feature = "bus"))]
fn ray_intersect_volume_shape(origin: Vec3, dir: Vec3, shape: &VolumeShape) -> Option<f32> {
    match shape {
        VolumeShape::OrientedBox {
            center,
            half_extents,
            yaw_deg,
        } => {
            let rel = origin - Vec3::from_array(*center);
            let rad = (-yaw_deg).to_radians();
            let (sin, cos) = rad.sin_cos();
            let local_origin = Vec3::new(
                rel.x * cos - rel.z * sin,
                rel.y,
                rel.x * sin + rel.z * cos,
            );
            let local_dir = Vec3::new(
                dir.x * cos - dir.z * sin,
                dir.y,
                dir.x * sin + dir.z * cos,
            );
            let he = Vec3::from_array(*half_extents).abs();
            ray_intersect_aabb(local_origin, local_dir, -he, he)
        }
        VolumeShape::Cylinder { .. } | VolumeShape::SplinePrism { .. } => {
            let (min, max) = shape.aabb();
            ray_intersect_aabb(origin, dir, min, max)
        }
    }
}

/// Raycasts against all [`InformativeVolume`]s and returns the canonical ID of the nearest hit.
#[cfg(all(feature = "director", feature = "bus"))]
pub(crate) fn pick_volume_by_ray(
    origin: Vec3,
    dir: Vec3,
    volumes: &BTreeMap<String, InformativeVolume>,
) -> Option<String> {
    if dir.length_squared() < 1e-8 {
        return None;
    }
    let unit_dir = dir.normalize();
    let mut best: Option<(f32, &str)> = None;
    for (id, vol) in volumes {
        if let Some(t) = ray_intersect_volume_shape(origin, unit_dir, &vol.shape) {
            let is_closer = match best {
                Some((best_t, _)) => t < best_t,
                None => true,
            };
            if is_closer {
                best = Some((t, id.as_str()));
            }
        }
    }
    best.map(|(_, id)| id.to_string())
}

/// Runs the native windowed Sagittarius application loop.
pub fn run_windowed(config: WindowedConfig) -> Result<(), AppError> {
    let mut app = WindowedApp::new(config)?;

    let event_loop = EventLoop::new()
        .map_err(|e| AppError::Message(format!("winit EventLoop::new failed: {e}")))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop
        .run_app(&mut app)
        .map_err(|e| AppError::Message(format!("winit run_app failed: {e}")))?;

    if let Some(err) = app.fatal_error.take() {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_mouse_wheel_clamps_play_distance_and_fly_speed() {
        let mut cam = CameraController::default();

        // Zoom in hard -> clamps to 3.0m
        cam.zoom_play_distance(100.0);
        assert!((cam.play_distance - 3.0).abs() < 1e-4);

        // Zoom out hard -> clamps to 22.0m
        cam.zoom_play_distance(-100.0);
        assert!((cam.play_distance - 22.0).abs() < 1e-4);

        // Increase fly speed hard -> clamps to 45.0 m/s
        assert!((cam.adjust_fly_speed(100.0) - 45.0).abs() < 1e-4);

        // Decrease fly speed hard -> clamps to 4.0 m/s
        assert!((cam.adjust_fly_speed(-100.0) - 4.0).abs() < 1e-4);
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    #[test]
    fn ray_from_cursor_and_pick_volume_selects_nearest_oriented_box() {
        let cam = CameraUniformData {
            position: Vec3::new(0.0, 2.0, 20.0),
            target: Vec3::new(0.0, 2.0, 0.0),
            up: Vec3::Y,
            mode: CameraMode::default(),
        };

        // Screen center ray points directly along -Z from (0, 2, 20).
        let (origin, dir) = ray_from_cursor(640.0, 360.0, 1280, 720, &cam);
        assert!((origin - cam.position).length() < 1e-4);
        assert!((dir - Vec3::NEG_Z).length() < 1e-4);

        let mut volumes = BTreeMap::new();
        volumes.insert(
            "vol/far_room".to_string(),
            InformativeVolume {
                id: "vol/far_room".to_string(),
                name: "Far Room".to_string(),
                shape: VolumeShape::OrientedBox {
                    center: [0.0, 2.0, -5.0],
                    half_extents: [4.0, 3.0, 4.0],
                    yaw_deg: 0.0,
                },
                brief_path: "brief.md".to_string(),
                ref_images: Vec::new(),
                constraints: VolumeConstraints::default(),
                locked: false,
            },
        );
        volumes.insert(
            "vol/near_room".to_string(),
            InformativeVolume {
                id: "vol/near_room".to_string(),
                name: "Near Room".to_string(),
                shape: VolumeShape::OrientedBox {
                    center: [0.0, 2.0, 8.0],
                    half_extents: [3.0, 3.0, 2.0],
                    yaw_deg: 45.0,
                },
                brief_path: "brief.md".to_string(),
                ref_images: Vec::new(),
                constraints: VolumeConstraints::default(),
                locked: false,
            },
        );

        assert_eq!(
            pick_volume_by_ray(origin, dir, &volumes).as_deref(),
            Some("vol/near_room")
        );

        // Aim far off to the right -> misses both boxes.
        let (off_origin, off_dir) = ray_from_cursor(1260.0, 360.0, 1280, 720, &cam);
        assert_eq!(pick_volume_by_ray(off_origin, off_dir, &volumes), None);
    }
}
