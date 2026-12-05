//! Windowed `winit 0.30` + `wgpu 23` application loop for `sag-app` / `Sagittarius` v2.0.
//!
//! - **Startup Project Launcher** (`feature = "director"` + `feature = "bus"`): rendered via
//!   `wgpu` + `egui` whenever launched without `--project` or when clicking `"Projects"`.
//! - **Viewport Browse (`BridgeMode::Designer`, default in dev mode)**: simulation paused at `Tick 0`,
//!   `>= 75%` clear `MainViewport` scissor hole, `RMB`-gated fly-camera, unmodified `W/E/R/Q` 3D Gizmos,
//!   3-tier viewport picker, dirty-only `ObjectEditorPreview`, `.sag/board.jsonl` Message Board,
//!   opt-in **Open Engine for Connect**, and `256`-step `O(delta)` `UndoStack`.
//! - **Playtest / CoW PIE (`BridgeMode::Playtest` or `shipping-static`)**: runs deterministic 60 Hz
//!   simulation on isolated CoW `Pie*` forks (in dev) or standalone world (in `shipping-static`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use sag_assets::{BotanicalTreePreset, VoxelDistanceConfig};
use sag_kernel::FixedClock;
use sag_render::{
    compute_pie_internal_resolution, CameraMode, CameraUniformData, ClusteredPhase3Engine,
    HorizonVistaCellInput, Phase3SceneInput, RenderFrameInput, RenderStats, SharedGpuContext,
    SurfaceId, HIGHLIGHT_NONE,
};
use sag_terrain::ScatteredFoliageInstanceGpu;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

#[cfg(all(feature = "director", feature = "bus"))]
use winit::window::CursorGrabMode;

#[cfg(all(feature = "director", feature = "bus"))]
use glam::Vec4;
#[cfg(all(feature = "director", feature = "bus"))]
use sag_bus::{
    load_volume_brief, remove_editor_lock_if_owned, save_volume_to_project, write_editor_lock,
    ActorKind, AgentWorkState, BoardAuthor, BoardMessage, BusOp, CameraPose, CommandBatch,
    ComponentReqKind, InformativeVolume, ReviserEventKind, VolumeConstraints, VolumeShape,
};
#[cfg(all(feature = "director", feature = "bus", feature = "net"))]
use sag_director::build_mesh_zone_overlays;
#[cfg(all(feature = "director", feature = "bus"))]
use sag_director::{
    apply_accumulated_gizmo_drag, build_gizmo_draw_spec, build_volume_overlays,
    compute_drop_to_floor_position, draw_director_ui, draw_launcher_ui, extract_volume_yaws,
    ray_pick_gizmo, ray_pick_oriented_volume, volume_id_from_name, DirectorAction, DirectorState,
    DirectorViewSnapshot, DockTab, EditorDelta, EditorSceneIndex, EguiOverlayRenderer,
    LauncherAction, LauncherState, SelectMode, StudioDockWorkspace, TransformRecord, ViewportRay,
};
#[cfg(all(feature = "director", feature = "bus"))]
use sag_render::{
    build_post_tonemap_gizmo_and_volume_lines, GizmoAxisId, RenderBackend, ViewportRect,
    VisionCaptureRequest, VisionPassKind, WgpuRenderer,
};
use sag_world::WorldInstanceId;
#[cfg(all(feature = "director", feature = "bus"))]
use sag_world::{
    EntityId, LocalTransform, FLAG16_INSTANCE_LOCKED, FLAG16_TRANSFORM_LOCKED, FLAG_HUMAN_LOCKED,
};

use crate::engine::{classify_entity_skin_slot, AppError, EngineRunner, InputFrame};
use crate::project_scaffold;

/// Launch parameters for windowed execution.
#[derive(Clone, Debug)]
pub struct WindowedConfig {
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

    #[allow(dead_code)]
    fn ctrl_held(&self) -> bool {
        self.contains(&KeyCode::ControlLeft) || self.contains(&KeyCode::ControlRight)
    }

    #[allow(dead_code)]
    fn shift_held(&self) -> bool {
        self.contains(&KeyCode::ShiftLeft) || self.contains(&KeyCode::ShiftRight)
    }
}

/// Dual-mode camera controller supporting third-person Playtest follow and `RMB`-gated free-fly Designer views.
#[derive(Clone, Debug)]
struct CameraController {
    first_person: bool,
    play_yaw: f32,
    play_pitch: f32,
    play_distance: f32,
    fly_pos: Vec3,
    fly_yaw: f32,
    fly_pitch: f32,
    #[allow(dead_code)]
    fly_speed: f32,
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            first_person: false,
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
            let max_up = if self.first_person { 1.35 } else { 0.35 };
            self.play_pitch = (self.play_pitch - dy * SENSITIVITY).clamp(-1.35, max_up);
        }
    }

    fn zoom_play_distance(&mut self, scroll_lines: f32) {
        let was_at_min = self.play_distance <= 3.05;
        self.play_distance = (self.play_distance - scroll_lines * 0.9).clamp(3.0, 22.0);
        if self.first_person && scroll_lines < -0.5 {
            self.first_person = false;
        } else if !self.first_person && was_at_min && scroll_lines > 0.5 {
            self.first_person = true;
        }
    }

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
            let boost = if keys.shift_held() { 2.5 } else { 1.0 };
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
        if self.first_person {
            let eye = player_pos + Vec3::new(0.0, 1.54, 0.0);
            let cp = self.play_pitch.cos();
            let fwd = Vec3::new(
                -self.play_yaw.sin() * cp,
                self.play_pitch.sin(),
                -self.play_yaw.cos() * cp,
            )
            .normalize_or_zero();
            let safe_fwd = if fwd.length_squared() > 0.25 {
                fwd
            } else {
                Vec3::NEG_Z
            };
            return CameraUniformData {
                position: eye,
                target: eye + safe_fwd * 12.0,
                up: Vec3::Y,
                mode: CameraMode::Perspective3D {
                    fov_y_deg: 68.0,
                    near: 0.06,
                    far: 4500.0,
                },
            };
        }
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
            mode: CameraMode::Perspective3D {
                fov_y_deg: 60.0,
                near: 0.1,
                far: 4500.0,
            },
        }
    }

    #[allow(dead_code)]
    fn designer_camera(&self) -> CameraUniformData {
        let forward = self.fly_forward();
        CameraUniformData {
            position: self.fly_pos,
            target: self.fly_pos + forward * 10.0,
            up: Vec3::Y,
            mode: CameraMode::Perspective3D {
                fov_y_deg: 60.0,
                near: 0.1,
                far: 4500.0,
            },
        }
    }
}

/// Active loaded project session state (simulation + camera + dev director + incremental scene index).
struct ActiveSession {
    engine: EngineRunner,
    clock: FixedClock,
    camera: CameraController,
    #[cfg(all(feature = "director", feature = "bus"))]
    director_state: DirectorState,
    #[cfg(all(feature = "director", feature = "bus"))]
    scene_index: EditorSceneIndex,
    #[cfg(all(feature = "director", feature = "bus"))]
    cached_volume_brief: Option<(String, u64, String)>,
    #[cfg(all(feature = "director", feature = "bus"))]
    last_cached_frame: Option<RenderFrameInput>,
    #[cfg(all(feature = "director", feature = "bus"))]
    pending_clipboard_text: Option<String>,
}

impl ActiveSession {
    fn open(project_root: &std::path::Path, dev_mode: bool) -> Result<Self, AppError> {
        let start_watchers = dev_mode && cfg!(feature = "bus");
        let engine = EngineRunner::load(project_root, start_watchers)?;

        let mut camera = CameraController::default();
        if engine.is_first_person_mode() {
            camera.first_person = true;
            camera.play_pitch = -0.05;
        }
        if let Some((pos, yaw)) = engine.player_pose() {
            camera.play_yaw = yaw;
            camera.fly_pos = pos + Vec3::new(0.0, 12.0, 16.0);
        }

        #[cfg(feature = "director")]
        if dev_mode {
            project_scaffold::record_recent_project(&engine.project_name(), project_root);
        }

        #[cfg(all(feature = "director", feature = "bus"))]
        let director_state = {
            let mut state = DirectorState::new();
            if dev_mode {
                // Opt-in Open-for-Connect starts CLOSED by default (`TDD-002` §3.1):
                // write `.sag_cache/editor.lock` with `connect_open: false` for split-brain protection!
                let _ = write_editor_lock(&engine.project_root(), false);
                let layout_path = StudioDockWorkspace::default_layout_path();
                if layout_path.is_file() {
                    state.dock = StudioDockWorkspace::load_from_file_clamped(
                        &layout_path,
                        egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1920.0, 1080.0)),
                    );
                    state.sync_flags_from_dock();
                }
            }
            state
        };

        Ok(Self {
            engine,
            clock: FixedClock::new(),
            camera,
            #[cfg(all(feature = "director", feature = "bus"))]
            director_state,
            #[cfg(all(feature = "director", feature = "bus"))]
            scene_index: EditorSceneIndex::new(),
            #[cfg(all(feature = "director", feature = "bus"))]
            cached_volume_brief: None,
            #[cfg(all(feature = "director", feature = "bus"))]
            last_cached_frame: None,
            #[cfg(all(feature = "director", feature = "bus"))]
            pending_clipboard_text: None,
        })
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn shutdown_editor(&mut self) {
        let _ = self
            .director_state
            .dock
            .save_to_file(&StudioDockWorkspace::default_layout_path());
        self.engine.stop_pie();
        self.engine.stop_bus_daemon();
        remove_editor_lock_if_owned(&self.engine.project_root());
    }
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
fn build_launcher_state() -> LauncherState {
    let recent = project_scaffold::load_recent_projects();
    let bundled = project_scaffold::discover_bundled_samples();
    let sample_available = !bundled.is_empty() || project_scaffold::locate_bundled_sample().is_some();
    let default_parent = project_scaffold::default_projects_parent_dir()
        .to_string_lossy()
        .into_owned();
    LauncherState::new(recent, sample_available, default_parent).with_bundled_samples(bundled)
}

enum AppScreen {
    #[cfg(all(feature = "director", feature = "bus"))]
    Launcher(Box<LauncherState>),
    Active(Box<ActiveSession>),
}

impl AppScreen {
    fn active_ref(&self) -> Option<&ActiveSession> {
        match self {
            #[cfg(all(feature = "director", feature = "bus"))]
            Self::Launcher(_) => None,
            Self::Active(session) => Some(session),
        }
    }

    fn active_mut(&mut self) -> Option<&mut ActiveSession> {
        match self {
            #[cfg(all(feature = "director", feature = "bus"))]
            Self::Launcher(_) => None,
            Self::Active(session) => Some(session),
        }
    }
}

struct SecondaryPieViewport {
    surface_id: SurfaceId,
    player_idx: u8,
    instance_id: WorldInstanceId,
    window: Arc<Window>,
    camera: CameraController,
    p3: ClusteredPhase3Engine,
    slot_batch_cache: BTreeMap<(String, [u8; 32]), u32>,
    species_seeded: bool,
    synced_terrain_sig: Option<u64>,
    cached_scattered_trees: Vec<ScatteredFoliageInstanceGpu>,
    cached_vista_cells: Vec<HorizonVistaCellInput>,
    cached_voxel_cfg: VoxelDistanceConfig,
}

struct WindowedApp {
    config: WindowedConfig,
    screen: AppScreen,
    keys: PressedKeys,
    jump_pending: bool,
    dash_pending: bool,
    fire_pending: bool,
    left_mouse_down: bool,
    right_mouse_down: bool,
    cursor_pos: Option<(f64, f64)>,
    last_frame: Instant,
    #[allow(dead_code)]
    smoothed_fps: f32,
    window: Option<Arc<Window>>,
    gpu_ctx: Option<SharedGpuContext>,
    phase3_engine: Option<ClusteredPhase3Engine>,
    secondary_pie_windows: Vec<SecondaryPieViewport>,
    pending_pie_window_sync: bool,
    focused_surface_id: SurfaceId,
    slot_batch_cache: BTreeMap<(String, [u8; 32]), u32>,
    species_seeded: bool,
    synced_terrain_sig: Option<u64>,
    cached_scattered_trees: Vec<ScatteredFoliageInstanceGpu>,
    cached_vista_cells: Vec<HorizonVistaCellInput>,
    cached_voxel_cfg: VoxelDistanceConfig,
    last_render_stats: RenderStats,
    #[cfg(all(feature = "director", feature = "bus"))]
    renderer: Option<WgpuRenderer>,
    #[cfg(all(feature = "director", feature = "bus"))]
    overlay: Option<EguiOverlayRenderer>,
    fatal_error: Option<AppError>,
}

impl WindowedApp {
    fn new(config: WindowedConfig) -> Result<Self, AppError> {
        let screen = match &config.project_root {
            Some(path) => AppScreen::Active(Box::new(ActiveSession::open(path, config.dev_mode)?)),
            None => {
                #[cfg(all(feature = "director", feature = "bus"))]
                {
                    if config.dev_mode {
                        AppScreen::Launcher(Box::new(build_launcher_state()))
                    } else {
                        let fallback = project_scaffold::locate_staged_or_bundled_project()
                            .unwrap_or_else(|| PathBuf::from("samples/arena_proving_ground"));
                        AppScreen::Active(Box::new(ActiveSession::open(&fallback, false)?))
                    }
                }
                #[cfg(not(all(feature = "director", feature = "bus")))]
                {
                    let fallback = project_scaffold::locate_staged_or_bundled_project()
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
            fire_pending: false,
            left_mouse_down: false,
            right_mouse_down: false,
            cursor_pos: None,
            last_frame: Instant::now(),
            smoothed_fps: 60.0,
            window: None,
            gpu_ctx: None,
            phase3_engine: None,
            secondary_pie_windows: Vec::new(),
            pending_pie_window_sync: false,
            focused_surface_id: SurfaceId(0),
            slot_batch_cache: BTreeMap::new(),
            species_seeded: false,
            synced_terrain_sig: None,
            cached_scattered_trees: Vec::new(),
            cached_vista_cells: Vec::new(),
            cached_voxel_cfg: VoxelDistanceConfig::default(),
            last_render_stats: RenderStats::default(),
            #[cfg(all(feature = "director", feature = "bus"))]
            renderer: None,
            #[cfg(all(feature = "director", feature = "bus"))]
            overlay: None,
            fatal_error: None,
        })
    }

    fn desired_window_title(&self) -> String {
        match &self.screen {
            #[cfg(all(feature = "director", feature = "bus"))]
            AppScreen::Launcher(_) => "Sagittarius Engine v2.0 — Project Launcher".to_string(),
            AppScreen::Active(session) => format!(
                "Sagittarius Engine v2.0 — {}{}",
                session.engine.project_name(),
                if self.config.dev_mode {
                    " [Studio Bridge]"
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
        self.fire_pending = false;
        self.left_mouse_down = false;
        self.right_mouse_down = false;
    }

    #[allow(dead_code)]
    fn reset_phase3_project_caches(&mut self) {
        self.slot_batch_cache.clear();
        self.species_seeded = false;
        self.synced_terrain_sig = None;
        self.cached_scattered_trees.clear();
        self.cached_vista_cells.clear();
        self.cached_voxel_cfg = VoxelDistanceConfig::default();
        if let Some(ref ctx) = self.gpu_ctx {
            let (w, h, fmt) = self
                .phase3_engine
                .as_ref()
                .map(|e| (e.width(), e.height(), e.output_format()))
                .unwrap_or((1280, 720, wgpu::TextureFormat::Bgra8UnormSrgb));
            self.phase3_engine = Some(ClusteredPhase3Engine::new(ctx, w, h, fmt));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_phase3_scene_caches(
        session: &mut ActiveSession,
        gpu_ctx: &SharedGpuContext,
        p3: &mut ClusteredPhase3Engine,
        slot_batch_cache: &mut BTreeMap<(String, [u8; 32]), u32>,
        species_seeded: &mut bool,
        synced_terrain_sig: &mut Option<u64>,
        cached_scattered_trees: &mut Vec<ScatteredFoliageInstanceGpu>,
        cached_vista_cells: &mut Vec<HorizonVistaCellInput>,
        cached_voxel_cfg: &mut VoxelDistanceConfig,
        frame: &RenderFrameInput,
        hide_entity_raw: Option<u64>,
    ) -> Vec<(u32, glam::Mat4, u32)> {
        let cur_sig = session.engine.terrain_revision_signature();
        if *synced_terrain_sig != Some(cur_sig) {
            let (has_tiles, rule_specs) = session.engine.with_terrain_mut(|t| {
                let specs: Vec<(BotanicalTreePreset, f32, u64)> = if t.scatter_rules.is_empty() {
                    vec![(BotanicalTreePreset::AlpineSpruce, 20.0, 2026)]
                } else {
                    t.scatter_rules
                        .iter()
                        .map(|r| {
                            (
                                r.tree_preset.unwrap_or(BotanicalTreePreset::AlpineSpruce),
                                r.dag_height_m,
                                r.dag_seed,
                            )
                        })
                        .collect()
                };
                (t.tile_count() > 0, specs)
            });
            if has_tiles && !*species_seeded {
                for (preset, height_m, seed) in rule_specs {
                    if let Ok(dag) = sag_assets::cook_botanical_tree_dag(preset, height_m, seed) {
                        p3.upload_voxel_nanite_dag(gpu_ctx, &dag);
                    }
                }
                *species_seeded = true;
            }
            cached_scattered_trees.clear();
            cached_vista_cells.clear();
            let terrain_clone = session.engine.with_terrain_mut(|terrain| {
                *cached_voxel_cfg = terrain.voxel_distance_config;
                for v in &terrain.horizon_vista_cells {
                    cached_vista_cells.push(HorizonVistaCellInput {
                        cell_xz: v.cell_xz,
                        base_elevation_m: v.base_elevation_m,
                        canopy_density: v.canopy_density,
                    });
                }
                let cells: Vec<[i32; 2]> = terrain.tiles().map(|(&c, _)| c).collect();
                for cell_xz in cells {
                    cached_scattered_trees
                        .extend_from_slice(terrain.scatter_foliage_for_cell(cell_xz));
                }
                terrain.clone()
            });
            session.engine.with_assets_mut(|assets| {
                p3.upload_terrain_world_with_assets(gpu_ctx, &terrain_clone, Some(assets));
            });
            *synced_terrain_sig = Some(cur_sig);
        }

        session.engine.with_assets(|assets| {
            let mut opaque_instances = Vec::with_capacity(frame.instances.len());
            for inst in &frame.instances {
                if hide_entity_raw == Some(inst.entity_id) {
                    continue;
                }
                let Some(mesh) = assets.get_mesh(&inst.slot_id) else {
                    continue;
                };
                let hash = mesh.content_hash();
                let key = (inst.slot_id.clone(), hash);
                let batch_id = if let Some(&existing) = slot_batch_cache.get(&key) {
                    existing
                } else if let Ok(cooked) = sag_assets::cook_mesh_data(mesh) {
                    let is_proxy = matches!(mesh.source, sag_assets::AssetSource::ProceduralProxy);
                    if let Some(bid) = p3.register_cooked_mesh(
                        gpu_ctx,
                        &cooked,
                        [1.0, 1.0, 1.0, 1.0],
                        0.06,
                        if is_proxy { 0.72 } else { 0.62 },
                    ) {
                        p3.upload_material_slot_textures(gpu_ctx, assets, &inst.slot_id, bid);
                        slot_batch_cache.insert(key, bid);
                        bid
                    } else {
                        continue;
                    }
                } else {
                    continue;
                };
                let skin_slot = classify_entity_skin_slot(&inst.slot_id);
                let (model, extra_flags) =
                    if hide_entity_raw.is_some() && inst.slot_id.contains("crossbow") {
                        (
                            crate::engine::first_person_viewmodel_matrix(&frame.camera),
                            sag_render::OBJ_FLAG_NO_SHADOW_CAST,
                        )
                    } else {
                        (inst.model, 0)
                    };
                let packed_flags =
                    (skin_slot << 16) | ((inst.highlight_mode | extra_flags) & 0xFFFF);
                opaque_instances.push((batch_id, model, packed_flags));
            }
            opaque_instances
        })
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
    fn work_area_for_window(win: &Window) -> egui::Rect {
        let sf = win.scale_factor().max(0.5);
        let win_sz = win.inner_size();
        let mut w = (win_sz.width.max(320) as f64 / sf) as f32;
        let mut h = (win_sz.height.max(240) as f64 / sf) as f32;
        if let Some(mon) = win.current_monitor() {
            let mon_sz = mon.size();
            let mon_w = (mon_sz.width.max(320) as f64 / sf) as f32;
            let mon_h = (mon_sz.height.max(240) as f64 / sf) as f32;
            w = w.min(mon_w);
            h = h.min(mon_h);
        }
        egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w.max(240.0), h.max(180.0)))
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn open_project_from_launcher(&mut self, path: &std::path::Path) {
        match ActiveSession::open(path, self.config.dev_mode) {
            Ok(mut session) => {
                if let Some(ref win) = self.window {
                    let rect = Self::work_area_for_window(win);
                    session.director_state.dock.clamp_floating_windows(rect);
                }
                self.reset_input_state();
                self.reset_phase3_project_caches();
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

    fn close_secondary_pie_windows(&mut self) {
        if let Some(ref mut gpu_ctx) = self.gpu_ctx {
            for sec in self.secondary_pie_windows.drain(..) {
                gpu_ctx.remove_surface(sec.surface_id);
            }
            gpu_ctx.set_focused_surface(Some(SurfaceId(0)));
            if let (Some(ref win), Some(ref mut p3)) = (&self.window, &mut self.phase3_engine) {
                let sz = win.inner_size();
                if sz.width > 0 && sz.height > 0 && (p3.width() != sz.width || p3.height() != sz.height) {
                    p3.resize(gpu_ctx, sz.width, sz.height);
                }
            }
        } else {
            self.secondary_pie_windows.clear();
        }
        self.focused_surface_id = SurfaceId(0);
    }

    fn sync_secondary_pie_windows(&mut self, event_loop: &ActiveEventLoop) {
        if !self.pending_pie_window_sync {
            return;
        }
        self.pending_pie_window_sync = false;
        self.close_secondary_pie_windows();

        let Some(session) = self.screen.active_ref().filter(|s| s.engine.is_pie_active()) else {
            return;
        };
        let (secondary_clients, player_count, proj_name) = (
            session.engine.secondary_pie_client_instances(),
            session.engine.active_pie_player_count(),
            session.engine.project_name(),
        );

        // Apply `0.75x` (`960x540`) internal render scale on primary window when `player_count >= 3`!
        if let (Some(ref mut gpu_ctx), Some(ref win), Some(ref mut p3)) =
            (&mut self.gpu_ctx, &self.window, &mut self.phase3_engine)
        {
            let sz = win.inner_size();
            let (iw, ih) = compute_pie_internal_resolution(sz.width, sz.height, player_count);
            if p3.width() != iw || p3.height() != ih {
                p3.resize(gpu_ctx, iw, ih);
            }
        }

        if secondary_clients.is_empty() {
            return;
        }

        let Some(ref mut gpu_ctx) = self.gpu_ctx else {
            return;
        };
        let srgb_fmt = gpu_ctx
            .surface_format(SurfaceId(0))
            .unwrap_or(wgpu::TextureFormat::Bgra8UnormSrgb);

        for (p_idx, inst_id) in secondary_clients {
            let sid = SurfaceId(u64::from(p_idx));
            let attrs = WindowAttributes::default()
                .with_title(format!(
                    "{proj_name} — PIE Player {} ({})",
                    p_idx + 1,
                    inst_id.as_cli_slug()
                ))
                .with_inner_size(LogicalSize::new(960u32, 540u32));
            if let Ok(sec_win) = event_loop.create_window(attrs) {
                let sec_win = Arc::new(sec_win);
                let sz = sec_win.inner_size();
                let sw = sz.width.max(1);
                let sh = sz.height.max(1);
                if gpu_ctx
                    .register_surface(sid, Arc::clone(&sec_win), sw, sh, false)
                    .is_ok()
                {
                    let (iw, ih) = compute_pie_internal_resolution(sw, sh, player_count);
                    let sec_p3 = ClusteredPhase3Engine::new(gpu_ctx, iw, ih, srgb_fmt);
                    let mut sec_cam = CameraController::default();
                    if let Some(s) = self.screen.active_ref() {
                        if s.engine.is_first_person_mode() {
                            sec_cam.first_person = true;
                            sec_cam.play_pitch = -0.05;
                        }
                    }
                    self.secondary_pie_windows.push(SecondaryPieViewport {
                        surface_id: sid,
                        player_idx: p_idx,
                        instance_id: inst_id,
                        window: sec_win,
                        camera: sec_cam,
                        p3: sec_p3,
                        slot_batch_cache: BTreeMap::new(),
                        species_seeded: false,
                        synced_terrain_sig: None,
                        cached_scattered_trees: Vec::new(),
                        cached_vista_cells: Vec::new(),
                        cached_voxel_cfg: VoxelDistanceConfig::default(),
                    });
                }
            }
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn return_to_launcher(&mut self) {
        self.close_secondary_pie_windows();
        if let AppScreen::Active(ref mut session) = self.screen {
            session.shutdown_editor();
        }
        self.reset_input_state();
        self.reset_phase3_project_caches();
        self.screen = AppScreen::Launcher(Box::new(build_launcher_state()));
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

        let ui_captures_keys = self.egui_wants_keyboard();
        let designer_mode = self.is_designer_mode();

        let (cam_data, scrub_tick) = {
            let Some(session) = self.screen.active_mut() else {
                return;
            };

            #[cfg(all(feature = "director", feature = "bus"))]
            let scrub_tick = if self.config.dev_mode {
                session.director_state.tick_toast(real_dt);
                session.director_state.rmb_camera_held = self.right_mouse_down;
                session.director_state.timeline_tick
            } else {
                None
            };
            #[cfg(not(all(feature = "director", feature = "bus")))]
            let scrub_tick: Option<u64> = None;

            // `RMB`-gated free-fly camera in Bridge Designer mode (`TDD-003` §3 & Risk #5):
            // W/A/S/D/E/Q move camera ONLY while Right Mouse Button is held!
            if designer_mode && self.right_mouse_down && !ui_captures_keys {
                session.camera.update_free_fly(&self.keys, real_dt);
            }

            // Paused `ViewportBrowse` (`TDD-003` §1 & §3): simulation Stages 2..5 run ONLY during
            // active Playtest / CoW PIE (or in standalone `shipping-static` builds)!
            let should_step_sim = !designer_mode || session.engine.is_pie_active();
            if !should_step_sim {
                session.engine.ingest_only_editor();
                self.jump_pending = false;
                self.dash_pending = false;
            } else if scrub_tick.is_none() {
                let steps = session.clock.advance_clamped(real_dt, 4);
                let commit_snapshots = self.config.dev_mode;
                let (focused_move_dir, focused_yaw, focused_pitch) = if let Some(sec) = self
                    .secondary_pie_windows
                    .iter()
                    .find(|s| s.surface_id == self.focused_surface_id)
                {
                    (
                        sec.camera.playtest_move_dir(&self.keys),
                        sec.camera.play_yaw,
                        sec.camera.play_pitch,
                    )
                } else {
                    (
                        session.camera.playtest_move_dir(&self.keys),
                        session.camera.play_yaw,
                        session.camera.play_pitch,
                    )
                };
                session
                    .engine
                    .set_focused_aim_angles(focused_yaw, focused_pitch);
                for _ in 0..steps {
                    let input = if !designer_mode && !ui_captures_keys {
                        InputFrame {
                            move_dir: focused_move_dir,
                            jump_pressed: self.jump_pending,
                            dash_pressed: self.dash_pending,
                            fire_pressed: self.fire_pending,
                        }
                    } else {
                        InputFrame::default()
                    };
                    self.jump_pending = false;
                    self.dash_pending = false;
                    self.fire_pending = false;
                    let _ =
                        session
                            .engine
                            .step_fixed(&input, session.clock.fixed_dt, commit_snapshots);
                }
            } else {
                self.jump_pending = false;
                self.dash_pending = false;
            }

            let player_pos = if !self.secondary_pie_windows.is_empty() {
                session
                    .engine
                    .primary_pie_instance()
                    .and_then(|id| session.engine.player_pose_for_instance(id))
                    .or_else(|| session.engine.player_pose())
                    .map(|(p, _)| p)
                    .unwrap_or(Vec3::new(0.0, 1.0, 0.0))
            } else {
                session
                    .engine
                    .player_pose()
                    .map(|(p, _)| p)
                    .unwrap_or(Vec3::new(0.0, 1.0, 0.0))
            };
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

        if let (Some(ref mut gpu_ctx), Some(ref mut p3)) =
            (&mut self.gpu_ctx, &mut self.phase3_engine)
        {
            let Ok(Some(surface_tex)) = gpu_ctx.acquire_surface_frame(SurfaceId(0)) else {
                return;
            };
            let surface_view = surface_tex
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let hide_fp = session
                .camera
                .first_person
                .then(|| session.engine.local_player_entity_raw())
                .flatten();
            let opaque_instances = Self::sync_phase3_scene_caches(
                session,
                gpu_ctx,
                p3,
                &mut self.slot_batch_cache,
                &mut self.species_seeded,
                &mut self.synced_terrain_sig,
                &mut self.cached_scattered_trees,
                &mut self.cached_vista_cells,
                &mut self.cached_voxel_cfg,
                &frame,
                hide_fp,
            );
            let w = p3.width().max(1);
            let h = p3.height().max(1);
            let dpi = self
                .window
                .as_ref()
                .map(|win| win.scale_factor() as f32)
                .unwrap_or(1.0);
            let hud_prims = session.engine.build_shipping_hud_primitives(
                w as f32,
                h as f32,
                dpi,
                cam_data.view_proj((w as f32) / (h as f32)),
            );
            let clipmap_rings = sag_terrain::build_clipmap_rings(
                [cam_data.position.x, cam_data.position.z],
                8,
                1.0,
                64,
            );
            let atmo = session.engine.atmosphere_params();
            let scene_in = Phase3SceneInput {
                camera: cam_data,
                sun: frame.sun,
                point_lights: &frame.point_lights,
                spot_lights: &[],
                opaque_instances: &opaque_instances,
                bone_palettes_3x4: session.engine.pawn_skin_palette(),
                terrain_clipmap_rings: &clipmap_rings,
                vnanite_trees: &self.cached_scattered_trees,
                horizon_vista_cells: &self.cached_vista_cells,
                voxel_distance_cfg: self.cached_voxel_cfg,
                vfx_particles: session.engine.vfx_system().gpu_particles(),
                post_tonemap_lines: &[],
                hud_primitives: &hud_prims,
                time_sec: (session.engine.tick() as f32) / 60.0,
                wind_dir_xz: atmo.wind_dir_xz,
                wind_speed: atmo.wind_speed,
                fog_color: frame.fog_color,
                fog_density: frame.fog_density,
                bloom_intensity: atmo.bloom_intensity,
                exposure: atmo.exposure,
            };
            let tel = p3.render_frame_phase3(gpu_ctx, &scene_in, Some(&surface_view));
            surface_tex.present();
            self.last_render_stats = RenderStats {
                draw_calls: tel.indirect_draw_calls_issued,
                triangle_count: 0,
                instance_count: tel.submitted_pbr_instances + tel.submitted_vnanite_trees,
                gpu_mesh_count: self.slot_batch_cache.len(),
            };
        }
        if let Some(ref mut gpu_ctx) = self.gpu_ctx {
            Self::render_secondary_pie_viewports(session, gpu_ctx, &mut self.secondary_pie_windows);
        }
    }

    fn render_secondary_pie_viewports(
        session: &mut ActiveSession,
        gpu_ctx: &mut SharedGpuContext,
        secondary_pie_windows: &mut [SecondaryPieViewport],
    ) {
        for sec in secondary_pie_windows {
            if let Ok(Some(sec_tex)) = gpu_ctx.acquire_surface_frame(sec.surface_id) {
                let sec_view = sec_tex
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let p_pos = session
                    .engine
                    .player_pose_for_instance(sec.instance_id)
                    .map_or(Vec3::new(0.0, 1.0, 0.0), |(p, _)| p);
                let sec_cam = sec.camera.playtest_camera(p_pos);
                let sec_frame =
                    session
                        .engine
                        .extract_render_frame_for_instance(sec.instance_id, sec_cam);
                let hide_sec_fp = sec
                    .camera
                    .first_person
                    .then(|| session.engine.player_entity_raw_for_instance(sec.instance_id))
                    .flatten();
                let sec_opaque = Self::sync_phase3_scene_caches(
                    session,
                    gpu_ctx,
                    &mut sec.p3,
                    &mut sec.slot_batch_cache,
                    &mut sec.species_seeded,
                    &mut sec.synced_terrain_sig,
                    &mut sec.cached_scattered_trees,
                    &mut sec.cached_vista_cells,
                    &mut sec.cached_voxel_cfg,
                    &sec_frame,
                    hide_sec_fp,
                );
                let sw = sec.p3.width().max(1);
                let sh = sec.p3.height().max(1);
                let sec_dpi = sec.window.scale_factor() as f32;
                let sec_hud = session.engine.build_shipping_hud_primitives(
                    sw as f32,
                    sh as f32,
                    sec_dpi,
                    sec_cam.view_proj((sw as f32) / (sh as f32)),
                );
                let sec_rings = sag_terrain::build_clipmap_rings(
                    [sec_cam.position.x, sec_cam.position.z],
                    8,
                    1.0,
                    64,
                );
                let atmo = session.engine.atmosphere_params();
                let sec_in = Phase3SceneInput {
                    camera: sec_cam,
                    sun: sec_frame.sun,
                    point_lights: &sec_frame.point_lights,
                    spot_lights: &[],
                    opaque_instances: &sec_opaque,
                    bone_palettes_3x4: session.engine.pawn_skin_palette(),
                    terrain_clipmap_rings: &sec_rings,
                    vnanite_trees: &sec.cached_scattered_trees,
                    horizon_vista_cells: &sec.cached_vista_cells,
                    voxel_distance_cfg: sec.cached_voxel_cfg,
                    vfx_particles: session.engine.vfx_system().gpu_particles(),
                    post_tonemap_lines: &[],
                    hud_primitives: &sec_hud,
                    time_sec: (session.engine.tick() as f32) / 60.0,
                    wind_dir_xz: atmo.wind_dir_xz,
                    wind_speed: atmo.wind_speed,
                    fog_color: sec_frame.fog_color,
                    fog_density: sec_frame.fog_density,
                    bloom_intensity: atmo.bloom_intensity,
                    exposure: atmo.exposure,
                };
                let _ = sec.p3.render_frame_phase3(gpu_ctx, &sec_in, Some(&sec_view));
                sec_tex.present();
            }
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn render_launcher_frame(&mut self) {
        let mut action: Option<LauncherAction> = None;
        if let (Some(ref window), Some(ref mut overlay), AppScreen::Launcher(ref mut launcher)) =
            (&self.window, &mut self.overlay, &mut self.screen)
        {
            action = overlay.prepare_frame(window, |ctx| draw_launcher_ui(ctx, launcher));
        }

        if let (Some(ref mut gpu_ctx), Some(ref p3)) = (&mut self.gpu_ctx, &self.phase3_engine) {
            if let Ok(Some(surface_tex)) = gpu_ctx.acquire_surface_frame(SurfaceId(0)) {
                let view = surface_tex
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let mut encoder =
                    gpu_ctx
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("sag_launcher_encoder"),
                        });
                {
                    let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("sag_launcher_bg_clear"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.015,
                                    g: 0.020,
                                    b: 0.032,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                }
                if let Some(ref mut ov) = self.overlay {
                    let surf_w = surface_tex.texture.width().max(1);
                    let surf_h = surface_tex.texture.height().max(1);
                    let _ = p3;
                    ov.render_prepared(
                        &gpu_ctx.device,
                        &gpu_ctx.queue,
                        &mut encoder,
                        &view,
                        surf_w,
                        surf_h,
                    );
                }
                gpu_ctx.queue.submit(std::iter::once(encoder.finish()));
                surface_tex.present();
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
        }
    }

    #[cfg(all(feature = "director", feature = "bus"))]
    fn render_dev_frame(&mut self, cam_data: CameraUniformData, scrub_tick: Option<u64>) {
        let render_stats = self.last_render_stats;

        let (frame, actions) = {
            let AppScreen::Active(ref mut session) = self.screen else {
                return;
            };
            let shared_rt = session.engine.shared_runtime();
            if session.director_state.connect_open {
                session.director_state.connected_agent = session.engine.daemon_primary_agent();
            }

            // 1. Incremental O(1) EditorSceneIndex sync (`0` per-frame `world.entities()` loops!)
            let (volume_overlays, volume_yaws, board_entries) = {
                let rt = shared_rt.read();
                session.scene_index.sync_if_needed(&rt);
                session.director_state.observe_ledger_updates(&rt.ledger);

                // Cache selected volume's `brief.md` strictly per `(vol_id, world_rev)` (zero per-frame disk I/O!)
                if let Some(ref sel_vol) = session.director_state.selected_volume {
                    let needs_load = session
                        .cached_volume_brief
                        .as_ref()
                        .is_none_or(|(id, rev, _)| id != sel_vol || *rev != rt.world_rev);
                    if needs_load {
                        let brief = rt
                            .volumes
                            .get(sel_vol)
                            .and_then(|v| load_volume_brief(&rt.project_root, v))
                            .unwrap_or_default();
                        session.cached_volume_brief =
                            Some((sel_vol.clone(), rt.world_rev, brief));
                    }
                }

                #[allow(unused_mut)]
                let mut overlays = build_volume_overlays(
                    &rt.volumes,
                    session.director_state.selected_volume.as_deref(),
                    session.director_state.mode.is_designer()
                        && session.director_state.layers.volumes,
                );
                #[cfg(feature = "net")]
                if session.director_state.show_mesh_inspector {
                    let mesh_snap = session.engine.mesh_inspector_snapshot();
                    overlays.extend(build_mesh_zone_overlays(mesh_snap.as_ref(), true));
                }
                let yaws = extract_volume_yaws(&rt.volumes);
                let need_board = session.director_state.show_board_panel
                    || session.director_state.connect_open
                    || session
                        .director_state
                        .dock
                        .has_tab(&DockTab::EngineMessageBoard);
                let board = if need_board {
                    let entries = rt.board.list(None, false, 64);
                    let latest_status = entries.iter().rev().find_map(|f| match &f.payload {
                        BoardMessage::AgentStatus { state, summary, .. } => {
                            Some((*state != AgentWorkState::Idle, summary.clone()))
                        }
                        _ => None,
                    });
                    if let Some((is_busy, msg)) = latest_status {
                        if is_busy && session.director_state.connect_open {
                            session.director_state.agent_busy = true;
                            session.director_state.agent_status_text = Some(msg);
                        } else {
                            session.director_state.agent_busy = false;
                            session.director_state.agent_status_text = None;
                        }
                    } else {
                        session.director_state.agent_busy = false;
                        session.director_state.agent_status_text = None;
                    }
                    entries
                } else {
                    Vec::new()
                };
                (overlays, yaws, board)
            };

            let selected_set = session.director_state.multi_selection.clone();
            let change_glow = session.director_state.layers.change_glow;
            let scene_index_ref = &session.scene_index;
            let frame = session.engine.extract_render_frame(
                cam_data,
                false,
                volume_overlays,
                scrub_tick,
                |eid| scene_index_ref.entity_highlight_o1(eid, &selected_set, change_glow),
            );
            session.last_cached_frame = Some(frame.clone());

            // 2. Dirty-only Object Editor 3-point Studio Preview (`<= 768x768`, 0.00 ms GPU when idle!)
            if session.director_state.preview_dirty {
                let active_arch = session
                    .director_state
                    .dock
                    .dock_state
                    .iter_all_tabs()
                    .find_map(|(_, tab)| match tab {
                        DockTab::ObjectEditorPreview { archetype_id } => Some(archetype_id.clone()),
                        _ => None,
                    });
                if let (Some(arch_id), Some(ref mut renderer), Some(ref mut overlay)) =
                    (active_arch, &mut self.renderer, &mut self.overlay)
                {
                    let yaw = session.director_state.preview_orbit_yaw;
                    let pitch = session.director_state.preview_orbit_pitch;
                    let zoom = session.director_state.preview_zoom;
                    let existing = session.director_state.preview_texture_id;
                    let rendered = session.engine.with_assets(|assets| {
                        renderer
                            .render_object_preview_if_dirty(
                                &arch_id,
                                yaw.to_radians(),
                                pitch.to_radians(),
                                3.8 / zoom.max(0.2),
                                768,
                                true,
                                assets,
                            )
                            .is_ok()
                    });
                    if rendered {
                        if let Some((device, view)) = renderer.object_preview_device_and_view() {
                            let tex_id = overlay.register_or_update_preview_texture(
                                device,
                                view,
                                existing,
                            );
                            session.director_state.preview_texture_id = Some(tex_id);
                        }
                    }
                }
                session.director_state.preview_dirty = false;
            }

            // 3. Prepare egui Studio Dock HUD frame & collect DirectorActions.
            let mut actions = Vec::new();
            let mut gizmo_spec = None;
            if let (Some(ref window), Some(ref mut overlay)) = (&self.window, &mut self.overlay) {
                let look_target = compute_camera_look_target(
                    &cam_data,
                    session.director_state.mode.is_designer(),
                );
                session.director_state.camera_look_target = Some(look_target);
                let dash_cd = session.engine.player_dash_cooldown_status();
                #[cfg(feature = "net")]
                let net_tel = session.engine.net_telemetry();
                #[cfg(feature = "net")]
                let mesh_snap = session.engine.mesh_inspector_snapshot();
                let rt = shared_rt.read();
                let mut snap = DirectorViewSnapshot::from_runtime_indexed(
                    &rt,
                    &session.scene_index,
                    &board_entries,
                    session.director_state.selected_entity,
                    self.smoothed_fps,
                    render_stats,
                )
                .with_player_dash_cd(dash_cd);
                #[cfg(feature = "net")]
                {
                    snap = snap
                        .with_net_telemetry(net_tel.as_ref())
                        .with_mesh_inspector(mesh_snap.as_ref());
                }

                if let Some((ref vid, _, ref brief)) = session.cached_volume_brief {
                    snap = snap.with_volume_brief(vid.clone(), brief.clone());
                }

                if session.director_state.mode.is_designer() {
                    if let Some(ref sel) = snap.selected_entity {
                        gizmo_spec = build_gizmo_draw_spec(
                            cam_data.position,
                            sel.position,
                            sel.rotation_deg,
                            session.director_state.transform_mode,
                            session.director_state.transform_space,
                            session.director_state.active_gizmo_axis,
                        );
                    }
                }

                let pending_clip = session.pending_clipboard_text.take();
                let director_state = &mut session.director_state;
                actions = overlay.prepare_frame(window, |ctx| {
                    if let Some(clip) = pending_clip.as_ref() {
                        ctx.copy_text(clip.clone());
                    }
                    draw_director_ui(ctx, director_state, &snap)
                });
            }

            // 4. Render 3D viewport via Phase 3 `ClusteredPhase3Engine` (`SharedGpuContext` `SurfaceId(0)`)
            //    with post-tonemap sRGB 3D Gizmos, `yaw_deg` Volumes, PIE `sag-ui` HUD, and `EguiOverlayRenderer`!
            if let Some(ref mut renderer) = self.renderer {
                renderer.set_viewport_rect(session.director_state.main_viewport_rect);
            }
            if let (Some(ref mut gpu_ctx), Some(ref mut p3)) =
                (&mut self.gpu_ctx, &mut self.phase3_engine)
            {
                if let Ok(Some(surface_tex)) = gpu_ctx.acquire_surface_frame(SurfaceId(0)) {
                    let surface_view = surface_tex
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    let hide_fp = (!session.director_state.mode.is_designer()
                        && session.camera.first_person)
                        .then(|| session.engine.local_player_entity_raw())
                        .flatten();
                    let opaque_instances = Self::sync_phase3_scene_caches(
                        session,
                        gpu_ctx,
                        p3,
                        &mut self.slot_batch_cache,
                        &mut self.species_seeded,
                        &mut self.synced_terrain_sig,
                        &mut self.cached_scattered_trees,
                        &mut self.cached_vista_cells,
                        &mut self.cached_voxel_cfg,
                        &frame,
                        hide_fp,
                    );
                    let w = p3.width().max(1);
                    let h = p3.height().max(1);
                    let post_lines = build_post_tonemap_gizmo_and_volume_lines(
                        cam_data.position,
                        &frame.volumes,
                        &volume_yaws,
                        gizmo_spec.as_ref(),
                    );
                    let hud_prims = if !session.director_state.mode.is_designer() {
                        let dpi = self
                            .window
                            .as_ref()
                            .map(|win| win.scale_factor() as f32)
                            .unwrap_or(1.0);
                        session.engine.build_shipping_hud_primitives(
                            w as f32,
                            h as f32,
                            dpi,
                            cam_data.view_proj((w as f32) / (h as f32)),
                        )
                    } else {
                        Vec::new()
                    };
                    let clipmap_rings = sag_terrain::build_clipmap_rings(
                        [cam_data.position.x, cam_data.position.z],
                        8,
                        1.0,
                        64,
                    );
                    let atmo = session.engine.atmosphere_params();
                    let overlay_opt = &mut self.overlay;
                    let scene_in = Phase3SceneInput {
                        camera: cam_data,
                        sun: frame.sun,
                        point_lights: &frame.point_lights,
                        spot_lights: &[],
                        opaque_instances: &opaque_instances,
                        bone_palettes_3x4: session.engine.pawn_skin_palette(),
                        terrain_clipmap_rings: &clipmap_rings,
                        vnanite_trees: &self.cached_scattered_trees,
                        horizon_vista_cells: &self.cached_vista_cells,
                        voxel_distance_cfg: self.cached_voxel_cfg,
                        vfx_particles: session.engine.vfx_system().gpu_particles(),
                        post_tonemap_lines: &post_lines,
                        hud_primitives: &hud_prims,
                        time_sec: (session.engine.tick() as f32) / 60.0,
                        wind_dir_xz: atmo.wind_dir_xz,
                        wind_speed: atmo.wind_speed,
                        fog_color: frame.fog_color,
                        fog_density: frame.fog_density,
                        bloom_intensity: atmo.bloom_intensity,
                        exposure: atmo.exposure,
                    };
                    let surf_w = surface_tex.texture.width().max(1);
                    let surf_h = surface_tex.texture.height().max(1);
                    let tel = p3.render_frame_phase3_with_overlay(
                        gpu_ctx,
                        &scene_in,
                        Some(&surface_view),
                        |device, queue, encoder, view| {
                            if let Some(ref mut ov) = overlay_opt {
                                ov.render_prepared(device, queue, encoder, view, surf_w, surf_h);
                            }
                        },
                    );
                    surface_tex.present();
                    self.last_render_stats = RenderStats {
                        draw_calls: tel.indirect_draw_calls_issued,
                        triangle_count: 0,
                        instance_count: tel.submitted_pbr_instances + tel.submitted_vnanite_trees,
                        gpu_mesh_count: self.slot_batch_cache.len(),
                    };
                }

                // 5. Render secondary Multi-Window PIE viewports (`SurfaceId(1..=3)`, `Mailbox` unfocused / `Fifo` focused)!
                Self::render_secondary_pie_viewports(
                    session,
                    gpu_ctx,
                    &mut self.secondary_pie_windows,
                );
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

        if let AppScreen::Active(ref mut session) = self.screen {
            let shared_rt = session.engine.shared_runtime();

            for action in actions {
                match action {
                    DirectorAction::SetConnectOpen(open) => {
                        let proj_root = session.engine.project_root();
                        if open {
                            match session.engine.start_bus_daemon() {
                                Ok(addr) => {
                                    let tok = session.engine.daemon_session_token();
                                    session.director_state.connect_open = true;
                                    session.director_state.daemon_addr_display =
                                        Some(addr.to_string());
                                    session.director_state.session_token_preview = tok;
                                    let _ = write_editor_lock(&proj_root, true);
                                    session.director_state.push_toast(
                                        format!("Open for Connect listening on {addr}"),
                                        4.0,
                                    );
                                }
                                Err(err) => {
                                    session.director_state.connect_open = false;
                                    session.director_state.push_toast(
                                        format!("Failed to open Connect bus: {err}"),
                                        4.5,
                                    );
                                }
                            }
                        } else {
                            session.engine.stop_bus_daemon();
                            session.director_state.connect_open = false;
                            session.director_state.connected_agent = None;
                            session.director_state.daemon_addr_display = None;
                            session.director_state.session_token_preview = None;
                            let _ = write_editor_lock(&proj_root, false);
                            session
                                .director_state
                                .push_toast("Closed Open-for-Connect listener", 3.0);
                        }
                    }

                    DirectorAction::CopyConnectCommand => {
                        if let Some(tok) = session.engine.daemon_session_token() {
                            let cmd = format!(
                                "sag --project \"{}\" connect --agent antigravity --token {tok}",
                                session.engine.project_root().display()
                            );
                            session.pending_clipboard_text = Some(cmd);
                            session.director_state.push_toast(
                                "Copied `sag connect` command to clipboard",
                                3.0,
                            );
                        }
                    }

                    DirectorAction::PostBoardPrompt {
                        prompt_markdown,
                        volume_ids,
                    } => {
                        let rt = shared_rt.read();
                        let res = rt.board.append(
                            BoardAuthor::Human,
                            BoardMessage::LevelBlockoutPrompt {
                                level_id: rt.start_level.clone(),
                                prompt_markdown,
                                target_game_mode: rt
                                    .world
                                    .game_mode_rules()
                                    .map(|g| g.mode_id.clone()),
                                volume_ids,
                                ref_images: Vec::new(),
                            },
                        );
                        if let Ok(env) = res {
                            session.director_state.push_toast(
                                format!("Posted Prompt #{} to .sag/board.jsonl", env.seq),
                                3.0,
                            );
                        }
                    }

                    DirectorAction::AcknowledgeBoardSeqs(seqs) => {
                        let _ = shared_rt
                            .read()
                            .board
                            .ack(BoardAuthor::Human, seqs, None);
                    }

                    DirectorAction::RequestObjectComponent {
                        archetype_id,
                        description,
                    } => {
                        let rt = shared_rt.read();
                        let res = rt.board.append(
                            BoardAuthor::Human,
                            BoardMessage::ObjectComponentRequest {
                                archetype_id: archetype_id.clone(),
                                request_kind: ComponentReqKind::AddComponent,
                                component_name: None,
                                slot_name: None,
                                description,
                                affected_instance_count: 0,
                            },
                        );
                        if let Ok(env) = res {
                            session.director_state.push_toast(
                                format!("Posted Component Request #{} for {archetype_id}", env.seq),
                                3.5,
                            );
                        }
                    }

                    DirectorAction::OpenObjectEditor { .. } => {
                        session.director_state.preview_dirty = true;
                    }

                    DirectorAction::LaunchPie(cfg) => {
                        // Commit any active two-phase gizmo drag & exit TransformMode before forking CoW PIE (`TDD-003` §2).
                        let _ = session.director_state.prepare_pie_launch(cfg.spawn_origin);
                        if session.director_state.undo_stack.end_drag().is_some() {
                            let mut rt_guard = shared_rt.write();
                            let rt = &mut *rt_guard;
                            rt.physics.rebuild_from_world(&rt.world);
                            if rt.project_root.is_dir() {
                                let _ = rt.save_world_manifest();
                            }
                        }
                        match session.engine.launch_pie(&cfg) {
                            Ok(report) => {
                                session.director_state.pie_running = true;
                                session.director_state.pie_cursor_grabbed = true;
                                self.pending_pie_window_sync = true;
                                if let Some(ref win) = self.window {
                                    let _ = win.set_cursor_grab(CursorGrabMode::Confined);
                                }
                                session.director_state.push_toast(
                                    format!(
                                        "PIE forked in {:.2} ms ({} instance(s))",
                                        report.fork_elapsed_us as f64 / 1000.0,
                                        report.instances_spawned.len()
                                    ),
                                    3.5,
                                );
                            }
                            Err(err) => {
                                session.director_state.pie_running = false;
                                session
                                    .director_state
                                    .push_toast(format!("PIE launch failed: {err}"), 4.5);
                            }
                        }
                    }

                    DirectorAction::StopPie => {
                        session.engine.stop_pie();
                        session.director_state.pie_running = false;
                        session.director_state.pie_cursor_grabbed = false;
                        self.pending_pie_window_sync = false;
                        if let Some(ref win) = self.window {
                            let _ = win.set_cursor_grab(CursorGrabMode::None);
                            win.set_cursor_visible(true);
                        }
                        session
                            .director_state
                            .push_toast("Stopped PIE — EditorAuthored world untouched", 3.0);
                    }

                    DirectorAction::ReleasePieCursor => {
                        session.director_state.pie_cursor_grabbed = false;
                        if let Some(ref win) = self.window {
                            let _ = win.set_cursor_grab(CursorGrabMode::None);
                            win.set_cursor_visible(true);
                        }
                        session
                            .director_state
                            .push_toast("Released cursor (PIE still running)", 2.5);
                    }

                    DirectorAction::SetPieAudioFocus(idx) => {
                        session.engine.set_pie_audio_focus(idx);
                    }

                    DirectorAction::TeleportCamera(pos) => {
                        session.camera.fly_pos = Vec3::from_array(pos);
                    }

                    DirectorAction::FocusSelection => {
                        let target_pos = {
                            let rt = shared_rt.read();
                            session
                                .director_state
                                .selected_entity
                                .and_then(|raw| {
                                    rt.world
                                        .get_local_transform(EntityId::upgrade_legacy_v1_raw(raw))
                                        .map(|t| t.position)
                                })
                                .or_else(|| {
                                    session
                                        .director_state
                                        .selected_volume
                                        .as_deref()
                                        .and_then(|vid| rt.volumes.get(vid))
                                        .map(|v| {
                                            let (mn, mx) = v.shape.aabb();
                                            (mn + mx) * 0.5
                                        })
                                })
                        };
                        if let Some(p) = target_pos {
                            let fwd = session.camera.fly_forward();
                            session.camera.fly_pos = p - fwd * 8.0;
                        }
                    }

                    DirectorAction::DropEntityToFloor(raw_id) => {
                        let mut targets = if session.director_state.multi_selection.len() > 1
                            && session.director_state.multi_selection.contains(&raw_id)
                        {
                            session.director_state.multi_selection.clone()
                        } else {
                            vec![raw_id]
                        };
                        targets.dedup();

                        let mut ids = Vec::new();
                        let mut before_vec = Vec::new();
                        let mut after_vec = Vec::new();
                        let mut pending_moves = Vec::new();
                        {
                            let rt = shared_rt.read();
                            for tid in targets {
                                let eid = EntityId::upgrade_legacy_v1_raw(tid);
                                if let (Some(tf), Some(new_pos)) = (
                                    rt.world.get_local_transform(eid).copied(),
                                    compute_drop_to_floor_position(
                                        &rt.world,
                                        &rt.physics,
                                        &rt.assets,
                                        eid,
                                    ),
                                ) {
                                    let (yaw, pitch, roll) =
                                        tf.rotation.to_euler(glam::EulerRot::YXZ);
                                    let rot_deg =
                                        [yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees()];
                                    let scale = tf.scale.to_array();
                                    ids.push(eid.raw());
                                    before_vec.push(TransformRecord {
                                        position: tf.position.to_array(),
                                        rotation_ypr_deg: rot_deg,
                                        scale,
                                    });
                                    after_vec.push(TransformRecord {
                                        position: new_pos,
                                        rotation_ypr_deg: rot_deg,
                                        scale,
                                    });
                                    pending_moves.push((eid, new_pos, rot_deg, tf.scale));
                                }
                            }
                        }
                        if !ids.is_empty() {
                            session.director_state.undo_stack.push(
                                EditorDelta::TransformBatch {
                                    ids,
                                    before: before_vec,
                                    after: after_vec,
                                },
                            );
                            let mut rt = shared_rt.write();
                            for (eid, new_pos, rot_deg, scale) in pending_moves {
                                let _ = rt.set_entity_transform_human(
                                    eid,
                                    Vec3::from_array(new_pos),
                                    rot_deg,
                                    scale,
                                    session.director_state.auto_lock_on_manual_edit,
                                );
                            }
                        }
                    }

                    DirectorAction::SetEntityLocks {
                        entity_id,
                        transform_locked,
                        instance_locked,
                    } => {
                        let eid = EntityId::upgrade_legacy_v1_raw(entity_id);
                        let mut rt = shared_rt.write();
                        if let Some(tl) = transform_locked {
                            if tl {
                                let _ = rt.world.set_flags_u16(eid, FLAG16_TRANSFORM_LOCKED);
                            } else {
                                let _ = rt.world.clear_flags_u16(eid, FLAG16_TRANSFORM_LOCKED);
                            }
                        }
                        if let Some(il) = instance_locked {
                            if il {
                                let _ = rt.world.set_flags_u16(eid, FLAG16_INSTANCE_LOCKED);
                            } else {
                                let _ = rt.world.clear_flags_u16(eid, FLAG16_INSTANCE_LOCKED);
                            }
                        }
                        rt.world_rev = rt.world_rev.saturating_add(1);
                    }

                    DirectorAction::ApplyUndoDelta(delta) => match delta {
                        EditorDelta::TransformBatch { ids, after, .. } => {
                            let mut rt = shared_rt.write();
                            for (raw_id, rec) in ids.into_iter().zip(after) {
                                let _ = rt.set_entity_transform_human(
                                    EntityId::upgrade_legacy_v1_raw(raw_id),
                                    Vec3::from_array(rec.position),
                                    rec.rotation_ypr_deg,
                                    Vec3::from_array(rec.scale),
                                    false,
                                );
                            }
                        }
                        EditorDelta::ConfigTune {
                            config,
                            field,
                            after,
                            ..
                        } => {
                            let mut rt = shared_rt.write();
                            let _ = rt.configs.set_human(&config, &field, after);
                            let _ = rt.configs.save_config(&config);
                        }
                        EditorDelta::VolumeEdit {
                            volume_id, after, ..
                        } => {
                            if let Some(boxed) = after {
                                let (vol, brief) = *boxed;
                                let mut rt = shared_rt.write();
                                if rt.project_root.is_dir() {
                                    let _ = save_volume_to_project(
                                        &rt.project_root,
                                        &vol,
                                        Some(&brief),
                                    );
                                }
                                rt.volumes.insert(volume_id, vol);
                                rt.world_rev = rt.world_rev.saturating_add(1);
                            } else {
                                let _ = shared_rt.write().delete_volume(&volume_id);
                            }
                        }
                        EditorDelta::TerrainPatch { .. } => {}
                    },

                    DirectorAction::ToggleSceneGroupExpand(key) => {
                        session.scene_index.toggle_group_expanded(&key);
                    }

                    DirectorAction::SetSceneFilterQuery(q) => {
                        session.scene_index.set_filter_query(&q);
                    }

                    DirectorAction::ApplyTerrainBrush {
                        center_xz,
                        radius_m,
                        strength,
                        op,
                        splat_layer,
                    } => {
                        let mut inline = Vec::with_capacity(16);
                        inline.extend_from_slice(&center_xz[0].to_le_bytes());
                        inline.extend_from_slice(&center_xz[1].to_le_bytes());
                        inline.extend_from_slice(&radius_m.to_le_bytes());
                        inline.extend_from_slice(&strength.to_le_bytes());
                        inline.push(splat_layer);
                        let batch = CommandBatch {
                            actor: ActorKind::Human,
                            reason: "Studio Terrain Brush stroke".to_string(),
                            ops: vec![BusOp::SculptTerrainOrFoliage {
                                cell: [0, 0],
                                op_kind: op,
                                payload: sag_bus::BulkPayloadRef::InlineBytes(inline),
                            }],
                            ..CommandBatch::default()
                        };
                        let _ = shared_rt.write().execute_batch(batch);
                    }

                    DirectorAction::ResetDockLayout => {
                        let _ = session
                            .director_state
                            .dock
                            .save_to_file(&StudioDockWorkspace::default_layout_path());
                    }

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
                        if shared_rt.write().execute_batch(batch).is_ok() {
                            session.director_state.selected_volume = Some(vol_id.clone());
                            session
                                .director_state
                                .push_toast(format!("Saved volume {vol_id}"), 3.5);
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
                                target: target.clone(),
                                message: message.clone(),
                                author: Some("human".to_string()),
                                allow_lock_override,
                                camera_pose: Some(cam_pose),
                            }],
                            ..CommandBatch::default()
                        };
                        let res = shared_rt.write().execute_batch(batch);
                        if let Ok(report) = res {
                            let rev_id = report
                                .created_revisers
                                .first()
                                .cloned()
                                .unwrap_or_else(|| "reviser".to_string());
                            if dispatch_now {
                                let _ = shared_rt.read().board.append(
                                    BoardAuthor::Human,
                                    BoardMessage::ReviserNotification {
                                        reviser_id: rev_id.clone(),
                                        action: ReviserEventKind::Created,
                                        target,
                                        summary: message,
                                        allow_lock_override,
                                    },
                                );
                                session.director_state.push_toast(
                                    format!("Posted {rev_id} to .sag/board.jsonl for CLI agent"),
                                    3.5,
                                );
                            } else {
                                session.director_state.push_toast(
                                    format!("Saved {rev_id} to world/revisers/"),
                                    3.5,
                                );
                            }
                        }
                    }

                    DirectorAction::ReturnToLauncher => {
                        return_to_launcher = true;
                        break;
                    }

                    DirectorAction::AcknowledgeBatch(batch_id) => {
                        if shared_rt.write().acknowledge_batch(batch_id).is_ok() {
                            session
                                .director_state
                                .push_toast(format!("Acknowledged Batch #{batch_id}"), 3.0);
                        }
                    }

                    DirectorAction::RevertBatch(batch_id) => {
                        if shared_rt.write().revert_batch(batch_id).is_ok() {
                            session
                                .director_state
                                .push_toast(format!("Reverted Batch #{batch_id}"), 3.5);
                        }
                    }

                    DirectorAction::ToggleHumanLock { entity_id, locked } => {
                        let _ = shared_rt
                            .write()
                            .set_entity_lock(EntityId(entity_id), locked);
                    }

                    DirectorAction::SetHumanConfig {
                        config,
                        field,
                        value,
                    } => {
                        let mut rt = shared_rt.write();
                        if let Some(before) = rt
                            .configs
                            .get_doc(&config)
                            .and_then(|d| d.fields.get(&field))
                            .map(|f| f.value.clone())
                        {
                            session.director_state.undo_stack.push(
                                EditorDelta::ConfigTune {
                                    config: config.clone(),
                                    field: field.clone(),
                                    before,
                                    after: value.clone(),
                                },
                            );
                        }
                        if rt.configs.set_human(&config, &field, value).is_ok() {
                            let _ = rt.configs.save_config(&config);
                        }
                    }

                    DirectorAction::SeekTimelineTick(tick_opt) => {
                        session.director_state.timeline_tick = tick_opt;
                    }

                    DirectorAction::RevertToTick(tick) => {
                        let mut rt_guard = shared_rt.write();
                        let rt = &mut *rt_guard;
                        if rt.world.restore_snapshot(tick).is_ok() {
                            rt.physics.rebuild_from_world(&rt.world);
                            rt.world.sync_hierarchy();
                            rt.world_rev = rt.world_rev.saturating_add(1);
                            session.director_state.timeline_tick = None;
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
                            let _ = session.engine.with_assets(|assets| {
                                renderer.capture_vision_passes(&req, frame, assets, &out_dir)
                            });
                        }
                    }

                    DirectorAction::AutoFitSlotOverride(slot_id) => {
                        if shared_rt.write().assets.auto_fit_slot(&slot_id).is_ok() {
                            session.director_state.preview_dirty = true;
                            session
                                .director_state
                                .push_toast(format!("Auto-fit override for {slot_id}"), 3.5);
                        }
                    }

                    DirectorAction::SetEntityTransform {
                        entity_id,
                        position,
                        rotation_deg,
                        scale,
                        auto_lock,
                    } => {
                        // Canonical v2.0 `EulerRot::YXZ` (`[yaw, pitch, roll]`) end-to-end (`XDRIFT-16`)!
                        let res = shared_rt.write().set_entity_transform_human(
                            EntityId(entity_id),
                            Vec3::from_array(position),
                            rotation_deg,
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
                        if shared_rt.write().execute_batch(batch).is_ok() {
                            session.director_state.select_volume(Some(vol_id));
                        }
                    }

                    DirectorAction::UpdateVolume(volume, brief_md) => {
                        let vol_id = volume.id.clone();
                        let mut rt = shared_rt.write();
                        if rt.project_root.is_dir() {
                            let _ = save_volume_to_project(
                                &rt.project_root,
                                &volume,
                                Some(&brief_md),
                            );
                        }
                        rt.volumes.insert(vol_id, volume);
                        rt.world_rev = rt.world_rev.saturating_add(1);
                    }

                    DirectorAction::DeleteVolume(vol_id) => {
                        if shared_rt.write().delete_volume(&vol_id).is_ok()
                            && session.director_state.selected_volume.as_deref()
                                == Some(vol_id.as_str())
                        {
                            session.director_state.selected_volume = None;
                            session.director_state.edit_volume_loaded_id = None;
                        }
                    }

                    DirectorAction::ResolveReviser(reviser_id) => {
                        let _ = shared_rt.write().resolve_reviser(&reviser_id);
                    }

                    DirectorAction::DeleteReviser(reviser_id) => {
                        let _ = shared_rt.write().delete_reviser(&reviser_id);
                    }

                    DirectorAction::ClearResolvedRevisers => {
                        let _ = shared_rt.write().clear_resolved_revisers();
                    }
                }
            }
            if !return_to_launcher {
                session.engine.sync_daemon_editor_view();
            }
        }

        if return_to_launcher {
            self.return_to_launcher();
        } else if matches!(self.screen, AppScreen::Active(ref s) if !s.engine.is_pie_active())
            && !self.secondary_pie_windows.is_empty()
        {
            self.close_secondary_pie_windows();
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
                let w = size.width.max(1);
                let h = size.height.max(1);
                let pso_dir = match &self.screen {
                    AppScreen::Active(s) => Some(s.engine.project_root().join(".sag_cache").join("pso")),
                    #[cfg(all(feature = "director", feature = "bus"))]
                    AppScreen::Launcher(_) => None,
                };
                match SharedGpuContext::new_with_primary_surface(
                    SurfaceId(0),
                    Arc::clone(&win),
                    w,
                    h,
                    pso_dir.as_deref(),
                ) {
                    Ok(gpu_ctx) => {
                        let srgb_fmt = gpu_ctx
                            .surface_format(SurfaceId(0))
                            .unwrap_or(wgpu::TextureFormat::Bgra8UnormSrgb);
                        let p3 = ClusteredPhase3Engine::new(&gpu_ctx, w, h, srgb_fmt);
                        #[cfg(all(feature = "director", feature = "bus"))]
                        if self.config.dev_mode {
                            if let Ok(aux) =
                                WgpuRenderer::new_on_shared_context(&gpu_ctx, w, h, srgb_fmt)
                            {
                                self.renderer = Some(aux);
                            }
                            self.overlay = Some(EguiOverlayRenderer::new(
                                &gpu_ctx.device,
                                srgb_fmt,
                                &win,
                            ));
                            let work_rect = Self::work_area_for_window(&win);
                            if let AppScreen::Active(ref mut session) = self.screen {
                                session.director_state.dock.clamp_floating_windows(work_rect);
                            }
                        }
                        self.gpu_ctx = Some(gpu_ctx);
                        self.phase3_engine = Some(p3);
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

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.pending_pie_window_sync {
            self.sync_secondary_pie_windows(event_loop);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if self.pending_pie_window_sync {
            self.sync_secondary_pie_windows(event_loop);
        }

        // Route events addressed to secondary Multi-Window PIE viewports (`SurfaceId(1..=3)`)!
        if let Some(sec_pos) = self
            .secondary_pie_windows
            .iter()
            .position(|s| s.window.id() == window_id)
        {
            let sid = self.secondary_pie_windows[sec_pos].surface_id;
            let p_idx = self.secondary_pie_windows[sec_pos].player_idx;
            match event {
                WindowEvent::Focused(true) => {
                    self.focused_surface_id = sid;
                    self.cursor_pos = None;
                    if let Some(ref mut gpu_ctx) = self.gpu_ctx {
                        gpu_ctx.set_focused_surface(Some(sid));
                    }
                    if let Some(session) = self.screen.active_mut() {
                        session.engine.set_pie_audio_focus(p_idx);
                        #[cfg(all(feature = "director", feature = "bus"))]
                        {
                            session.director_state.pie_focused_instance = p_idx;
                        }
                    }
                    return;
                }
                WindowEvent::Focused(false) => {
                    if self.focused_surface_id == sid {
                        if let Some(ref mut gpu_ctx) = self.gpu_ctx {
                            gpu_ctx.set_focused_surface(None);
                        }
                        self.reset_input_state();
                        self.cursor_pos = None;
                    }
                    return;
                }
                WindowEvent::KeyboardInput { event: kb_ev, .. } => {
                    if let PhysicalKey::Code(code) = kb_ev.physical_key {
                        match kb_ev.state {
                            ElementState::Pressed => {
                                if self.keys.insert(code) {
                                    match code {
                                        KeyCode::Space => self.jump_pending = true,
                                        KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                                            self.dash_pending = true;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            ElementState::Released => {
                                self.keys.remove(&code);
                            }
                        }
                    }
                    return;
                }
                WindowEvent::MouseInput { state, button, .. } => {
                    match button {
                        MouseButton::Right => {
                            self.right_mouse_down = state == ElementState::Pressed;
                        }
                        MouseButton::Left => {
                            self.left_mouse_down = state == ElementState::Pressed;
                            if state == ElementState::Pressed {
                                self.fire_pending = true;
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let scroll_lines = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 40.0,
                    };
                    if scroll_lines.abs() > 1e-4 {
                        self.secondary_pie_windows[sec_pos]
                            .camera
                            .zoom_play_distance(scroll_lines);
                    }
                    return;
                }
                WindowEvent::CursorMoved { position, .. } => {
                    if let Some((prev_x, prev_y)) = self.cursor_pos {
                        if self.right_mouse_down || self.focused_surface_id == sid {
                            let dx = (position.x - prev_x) as f32;
                            let dy = (position.y - prev_y) as f32;
                            self.secondary_pie_windows[sec_pos]
                                .camera
                                .apply_mouse_delta(dx, dy, false);
                        }
                    }
                    self.cursor_pos = Some((position.x, position.y));
                    return;
                }
                WindowEvent::Resized(new_sz) => {
                    let p_cnt = self
                        .screen
                        .active_ref()
                        .map_or(2, |s| s.engine.active_pie_player_count());
                    if let Some(ref mut gpu_ctx) = self.gpu_ctx {
                        gpu_ctx.resize_surface(sid, new_sz.width, new_sz.height);
                        let (iw, ih) =
                            compute_pie_internal_resolution(new_sz.width, new_sz.height, p_cnt);
                        self.secondary_pie_windows[sec_pos]
                            .p3
                            .resize(gpu_ctx, iw, ih);
                    }
                    return;
                }
                WindowEvent::CloseRequested => {
                    if let Some(session) = self.screen.active_mut() {
                        session.engine.stop_pie();
                        #[cfg(all(feature = "director", feature = "bus"))]
                        {
                            session.director_state.pie_running = false;
                            session.director_state.pie_cursor_grabbed = false;
                            session.director_state.mode = sag_director::BridgeMode::Designer;
                        }
                    }
                    self.close_secondary_pie_windows();
                    return;
                }
                WindowEvent::RedrawRequested => {
                    if let Some(ref primary) = self.window {
                        primary.request_redraw();
                    }
                    return;
                }
                _ => {}
            }
        }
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
                if let Some(ref gpu_ctx) = self.gpu_ctx {
                    let _ = gpu_ctx.flush_pipeline_cache();
                }
                #[cfg(all(feature = "director", feature = "bus"))]
                if let AppScreen::Active(ref mut session) = self.screen {
                    session.shutdown_editor();
                }
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                let p_cnt = self
                    .screen
                    .active_ref()
                    .filter(|s| s.engine.is_pie_active())
                    .map_or(1, |s| s.engine.active_pie_player_count());
                if let Some(ref mut gpu_ctx) = self.gpu_ctx {
                    gpu_ctx.resize_surface(SurfaceId(0), new_size.width, new_size.height);
                    if new_size.width > 0 && new_size.height > 0 {
                        if let Some(ref mut p3) = self.phase3_engine {
                            let (iw, ih) =
                                compute_pie_internal_resolution(new_size.width, new_size.height, p_cnt);
                            p3.resize(gpu_ctx, iw, ih);
                        }
                    }
                }
                #[cfg(all(feature = "director", feature = "bus"))]
                if new_size.width > 0 && new_size.height > 0 {
                    if let Some(ref mut renderer) = self.renderer {
                        renderer.resize(new_size.width, new_size.height);
                    }
                }
                #[cfg(all(feature = "director", feature = "bus"))]
                if let (Some(ref win), AppScreen::Active(ref mut session)) =
                    (&self.window, &mut self.screen)
                {
                    session
                        .director_state
                        .dock
                        .clamp_floating_windows(Self::work_area_for_window(win));
                }
            }
            WindowEvent::Focused(true) => {
                self.focused_surface_id = SurfaceId(0);
                self.cursor_pos = None;
                if let Some(ref mut gpu_ctx) = self.gpu_ctx {
                    gpu_ctx.set_focused_surface(Some(SurfaceId(0)));
                }
                if let Some(session) = self.screen.active_mut() {
                    if session.engine.is_pie_active() {
                        session.engine.set_pie_audio_focus(0);
                        #[cfg(all(feature = "director", feature = "bus"))]
                        {
                            session.director_state.pie_focused_instance = 0;
                        }
                    }
                }
            }
            WindowEvent::Focused(false) => {
                if self.focused_surface_id == SurfaceId(0) {
                    if let Some(ref mut gpu_ctx) = self.gpu_ctx {
                        gpu_ctx.set_focused_surface(None);
                    }
                    // Prevent stuck keys/mouse buttons on OS focus loss (`TDD-003` Risk #5),
                    // without clobbering focus/input when switching directly to a secondary PIE window!
                    self.reset_input_state();
                    self.cursor_pos = None;
                }
                #[cfg(all(feature = "director", feature = "bus"))]
                if let AppScreen::Active(ref mut session) = self.screen {
                    session.director_state.clear_gizmo_drag();
                    if session.director_state.pie_cursor_grabbed {
                        session.director_state.pie_cursor_grabbed = false;
                        if let Some(ref win) = self.window {
                            let _ = win.set_cursor_grab(CursorGrabMode::None);
                            win.set_cursor_visible(true);
                        }
                    }
                    if session.director_state.undo_stack.end_drag().is_some() {
                        let shared_rt = session.engine.shared_runtime();
                        {
                            let mut rt_guard = shared_rt.write();
                            let rt = &mut *rt_guard;
                            rt.physics.rebuild_from_world(&rt.world);
                            if rt.project_root.is_dir() {
                                let _ = rt.save_world_manifest();
                            }
                        }
                        session.engine.sync_daemon_editor_view();
                    }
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
                                    let ctrl = self.keys.ctrl_held();
                                    let shift = self.keys.shift_held();
                                    let rmb = self.right_mouse_down;
                                    let mut shortcut_action = None;
                                    let mut handled = false;
                                    let mut cam = CameraUniformData::default();
                                    let mut cached_frame = RenderFrameInput::default();
                                    if let AppScreen::Active(ref mut session) = self.screen {
                                        let (h, act) = session
                                            .director_state
                                            .handle_editor_shortcut(code, ctrl, shift, rmb);
                                        handled = h;
                                        shortcut_action = act;
                                        cam = session.camera.designer_camera();
                                        cached_frame =
                                            session.last_cached_frame.clone().unwrap_or_default();
                                    }
                                    if let Some(act) = shortcut_action {
                                        self.execute_director_actions(
                                            vec![act],
                                            cam,
                                            &cached_frame,
                                        );
                                    }
                                    if handled {
                                        return;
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

                if button == MouseButton::Left && state == ElementState::Released {
                    self.left_mouse_down = false;
                    #[cfg(all(feature = "director", feature = "bus"))]
                    if let AppScreen::Active(ref mut session) = self.screen {
                        session.director_state.clear_gizmo_drag();
                        if session.director_state.undo_stack.end_drag().is_some() {
                            let shared_rt = session.engine.shared_runtime();
                            {
                                let mut rt_guard = shared_rt.write();
                                let rt = &mut *rt_guard;
                                rt.physics.rebuild_from_world(&rt.world);
                                if rt.project_root.is_dir() {
                                    let _ = rt.save_world_manifest();
                                }
                            }
                            session.engine.sync_daemon_editor_view();
                        }
                    }
                }

                if button == MouseButton::Left
                    && state == ElementState::Pressed
                    && !self.is_designer_mode()
                    && !egui_consumed
                    && !self.egui_wants_pointer()
                {
                    self.fire_pending = true;
                }

                #[cfg(all(feature = "director", feature = "bus"))]
                if button == MouseButton::Left
                    && state == ElementState::Pressed
                    && self.is_designer_mode()
                    && !egui_consumed
                    && !self.egui_wants_pointer()
                {
                    self.left_mouse_down = true;
                    let shift_held = self.keys.shift_held();
                    if let (
                        Some((cx, cy)),
                        Some(ref mut renderer),
                        AppScreen::Active(ref mut session),
                    ) = (self.cursor_pos, &mut self.renderer, &mut self.screen)
                    {
                        let vp_rect = session.director_state.main_viewport_rect.unwrap_or(
                            ViewportRect {
                                x: 0,
                                y: 0,
                                width: renderer.width(),
                                height: renderer.height(),
                            },
                        );
                        let cam_data = session.camera.designer_camera();
                        if let Some(vp_ray) = ViewportRay::from_viewport_pixel(
                            &cam_data,
                            vp_rect,
                            cx as f32,
                            cy as f32,
                        ) {
                            // Tier 1 (< 0.01 ms CPU): Analytical Ray-vs-Gizmo Handle
                            if session.director_state.transform_mode.is_active() {
                                if let Some(sel_raw) = session.director_state.selected_entity {
                                    let shared_rt = session.engine.shared_runtime();
                                    let tf_opt = shared_rt
                                        .read()
                                        .world
                                        .get_local_transform(EntityId::upgrade_legacy_v1_raw(
                                            sel_raw,
                                        ))
                                        .copied();
                                    if let Some(tf) = tf_opt {
                                        let (y, p, r) = tf.rotation.to_euler(glam::EulerRot::YXZ);
                                        if let Some(gspec) = build_gizmo_draw_spec(
                                            cam_data.position,
                                            tf.position.to_array(),
                                            [y.to_degrees(), p.to_degrees(), r.to_degrees()],
                                            session.director_state.transform_mode,
                                            session.director_state.transform_space,
                                            GizmoAxisId::None,
                                        ) {
                                            let hit_axis = ray_pick_gizmo(vp_ray, &gspec);
                                            if hit_axis != GizmoAxisId::None {
                                                session.director_state.active_gizmo_axis = hit_axis;
                                                session.director_state.gizmo_drag_accum_delta_px =
                                                    [0.0, 0.0];
                                                session.director_state.gizmo_drag_pivot_initial =
                                                    Some(TransformRecord {
                                                        position: tf.position.to_array(),
                                                        rotation_ypr_deg: [
                                                            y.to_degrees(),
                                                            p.to_degrees(),
                                                            r.to_degrees(),
                                                        ],
                                                        scale: tf.scale.to_array(),
                                                    });
                                                let mut target_ids =
                                                    session.director_state.multi_selection.clone();
                                                if !target_ids.contains(&sel_raw) {
                                                    target_ids.push(sel_raw);
                                                }
                                                target_ids.dedup();
                                                let rt = shared_rt.read();
                                                let mut batch = Vec::with_capacity(target_ids.len());
                                                for raw_id in target_ids {
                                                    let eid =
                                                        EntityId::upgrade_legacy_v1_raw(raw_id);
                                                    if let Some(etf) =
                                                        rt.world.get_local_transform(eid).copied()
                                                    {
                                                        let (ey, ep, er) = etf
                                                            .rotation
                                                            .to_euler(glam::EulerRot::YXZ);
                                                        batch.push((
                                                            eid.raw(),
                                                            TransformRecord {
                                                                position: etf.position.to_array(),
                                                                rotation_ypr_deg: [
                                                                    ey.to_degrees(),
                                                                    ep.to_degrees(),
                                                                    er.to_degrees(),
                                                                ],
                                                                scale: etf.scale.to_array(),
                                                            },
                                                        ));
                                                    }
                                                }
                                                session.director_state.gizmo_drag_initial = batch;
                                                return;
                                            }
                                        }
                                    }
                                }
                            }

                            // Tier 2 (< 0.05 ms CPU) & Tier 3 (< 0.15 ms cropped 8x8 R32Uint GPU pick)
                            if let Some(ref cached) = session.last_cached_frame {
                                let _ = session
                                    .engine
                                    .with_assets(|assets| renderer.sync_pick_state(cached, assets));
                            }
                            let px = cx.max(0.0) as u32;
                            let py = cy.max(0.0) as u32;
                            let picked = renderer.pick_entity_at(px, py);

                            match session.director_state.select_mode {
                                SelectMode::Volumes => {
                                    let shared_rt = session.engine.shared_runtime();
                                    let hit = ray_pick_oriented_volume(
                                        vp_ray,
                                        &shared_rt.read().volumes,
                                    )
                                    .map(|(id, _)| id);
                                    session.director_state.select_volume(hit);
                                }
                                SelectMode::Objects => {
                                    if let (true, Some(id)) = (shift_held, picked) {
                                        session.director_state.toggle_multi_select_entity(id);
                                    } else {
                                        session.director_state.select_entity(picked);
                                    }
                                }
                                SelectMode::Smart => {
                                    let shared_rt = session.engine.shared_runtime();
                                    let vol_hit = {
                                        let rt = shared_rt.read();
                                        let is_floor = picked.is_some_and(|raw_id| {
                                            rt.world
                                                .get_semantic_meta(
                                                    EntityId::upgrade_legacy_v1_raw(raw_id),
                                                )
                                                .is_some_and(|m| {
                                                    m.role.eq_ignore_ascii_case("floor")
                                                        || m.slot_id == "slot://env/arena_floor"
                                                })
                                        });
                                        if picked.is_none() || is_floor {
                                            ray_pick_oriented_volume(vp_ray, &rt.volumes)
                                                .map(|(id, _)| id)
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(vol_id) = vol_hit {
                                        session.director_state.select_volume(Some(vol_id));
                                    } else if let (true, Some(id)) = (shift_held, picked) {
                                        session.director_state.toggle_multi_select_entity(id);
                                    } else {
                                        session.director_state.select_entity(picked);
                                    }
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
                    let dx = (position.x - prev_x) as f32;
                    let dy = (position.y - prev_y) as f32;
                    let designer = self.is_designer_mode();
                    #[cfg(all(feature = "director", feature = "bus"))]
                    let pie_grabbed = self
                        .screen
                        .active_ref()
                        .is_some_and(|s| s.director_state.pie_cursor_grabbed);
                    #[cfg(not(all(feature = "director", feature = "bus")))]
                    let pie_grabbed = !self.config.dev_mode;
                    if self.right_mouse_down || (!designer && pie_grabbed && !self.egui_wants_pointer()) {
                        if let Some(session) = self.screen.active_mut() {
                            session.camera.apply_mouse_delta(dx, dy, designer);
                        }
                    } else {
                        #[cfg(all(feature = "director", feature = "bus"))]
                        if self.left_mouse_down && self.is_designer_mode() {
                            if let AppScreen::Active(ref mut session) = self.screen {
                                let axis = session.director_state.active_gizmo_axis;
                                let tmode = session.director_state.transform_mode;
                                if axis != GizmoAxisId::None && tmode.is_active() {
                                    if let Some(sel_raw) = session.director_state.selected_entity {
                                        let cam = session.camera.designer_camera();
                                        let vp_rect = session
                                            .director_state
                                            .main_viewport_rect
                                            .unwrap_or(ViewportRect {
                                                x: 0,
                                                y: 0,
                                                width: 1280,
                                                height: 720,
                                            });
                                        let shared_rt = session.engine.shared_runtime();
                                        let mut rt = shared_rt.write();

                                        // Lazily initialize drag baseline if started outside MouseInput.
                                        if session.director_state.gizmo_drag_pivot_initial.is_none()
                                            || session.director_state.gizmo_drag_initial.is_empty()
                                        {
                                            let pivot_eid = EntityId::upgrade_legacy_v1_raw(sel_raw);
                                            if let Some(tf) =
                                                rt.world.get_local_transform(pivot_eid).copied()
                                            {
                                                let (y, p, r) =
                                                    tf.rotation.to_euler(glam::EulerRot::YXZ);
                                                let rec = TransformRecord {
                                                    position: tf.position.to_array(),
                                                    rotation_ypr_deg: [
                                                        y.to_degrees(),
                                                        p.to_degrees(),
                                                        r.to_degrees(),
                                                    ],
                                                    scale: tf.scale.to_array(),
                                                };
                                                session.director_state.gizmo_drag_pivot_initial =
                                                    Some(rec);
                                                session.director_state.gizmo_drag_initial =
                                                    vec![(pivot_eid.raw(), rec)];
                                            }
                                        }

                                        session.director_state.gizmo_drag_accum_delta_px[0] += dx;
                                        session.director_state.gizmo_drag_accum_delta_px[1] += dy;
                                        let accum = glam::Vec2::from_array(
                                            session.director_state.gizmo_drag_accum_delta_px,
                                        );

                                        if let Some(pivot_initial) =
                                            session.director_state.gizmo_drag_pivot_initial
                                        {
                                            if let Some(after_records) =
                                                apply_accumulated_gizmo_drag(
                                                    &cam,
                                                    vp_rect,
                                                    pivot_initial,
                                                    &session.director_state.gizmo_drag_initial,
                                                    tmode,
                                                    session.director_state.transform_space,
                                                    axis,
                                                    session.director_state.gizmo_snap,
                                                    accum,
                                                )
                                            {
                                                let ids: Vec<u64> = session
                                                    .director_state
                                                    .gizmo_drag_initial
                                                    .iter()
                                                    .map(|&(id, _)| id)
                                                    .collect();
                                                let before_records: Vec<TransformRecord> = session
                                                    .director_state
                                                    .gizmo_drag_initial
                                                    .iter()
                                                    .map(|&(_, rec)| rec)
                                                    .collect();
                                                session
                                                    .director_state
                                                    .undo_stack
                                                    .begin_or_update_drag(
                                                        ids.clone(),
                                                        before_records,
                                                        after_records.clone(),
                                                    );
                                                // Two-phase drag (`TDD-003` Risk #3): update in-memory ECS + hierarchy
                                                // with 0.00 ms disk writes and 0 physics world rebuilds until mouse release!
                                                for (&raw_id, after_rec) in
                                                    ids.iter().zip(after_records.iter())
                                                {
                                                    let eid = EntityId(raw_id);
                                                    let next_tf = LocalTransform {
                                                        position: Vec3::from_array(
                                                            after_rec.position,
                                                        ),
                                                        rotation: sag_bus::euler_deg_to_quat(
                                                            after_rec.rotation_ypr_deg,
                                                        ),
                                                        scale: Vec3::from_array(after_rec.scale),
                                                    };
                                                    let _ =
                                                        rt.world.set_local_transform(eid, next_tf);
                                                    if session
                                                        .director_state
                                                        .auto_lock_on_manual_edit
                                                    {
                                                        let _ = rt
                                                            .world
                                                            .set_flag(eid, FLAG_HUMAN_LOCKED);
                                                        let _ = rt.world.set_flags_u16(
                                                            eid,
                                                            FLAG16_TRANSFORM_LOCKED,
                                                        );
                                                    }
                                                }
                                                rt.world.sync_hierarchy();
                                                rt.world_rev = rt.world_rev.saturating_add(1);
                                            }
                                        }
                                    }
                                }
                            }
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
#[allow(dead_code)]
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

/// Raycasts against all [`InformativeVolume`]s and returns the canonical ID of the nearest hit.
#[cfg(all(feature = "director", feature = "bus"))]
#[allow(dead_code)]
pub(crate) fn pick_volume_by_ray(
    origin: Vec3,
    dir: Vec3,
    volumes: &BTreeMap<String, InformativeVolume>,
) -> Option<String> {
    if dir.length_squared() < 1e-8 {
        return None;
    }
    ray_pick_oriented_volume(
        ViewportRay {
            origin,
            dir: dir.normalize(),
        },
        volumes,
    )
    .map(|(id, _)| id)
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
        cam.zoom_play_distance(100.0);
        assert!((cam.play_distance - 3.0).abs() < 1e-4);

        cam.zoom_play_distance(-100.0);
        assert!((cam.play_distance - 22.0).abs() < 1e-4);

        assert!((cam.adjust_fly_speed(100.0) - 45.0).abs() < 1e-4);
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

        let (off_origin, off_dir) = ray_from_cursor(1260.0, 360.0, 1280, 720, &cam);
        assert_eq!(pick_volume_by_ray(off_origin, off_dir, &volumes), None);
    }

    #[test]
    fn engine_cow_pie_launch_and_stop_leaves_editor_authored_untouched() {
        let sample = project_scaffold::locate_bundled_sample().expect("bundled sample");
        let mut engine = EngineRunner::load(&sample, false).expect("load sample");
        let hash_before = engine.state_hash();
        let tick_before = engine.tick();
        let count_before = engine.entity_count();

        // Paused ViewportBrowse ingest must NOT advance tick or mutate state hash
        engine.ingest_only_editor();
        assert_eq!(engine.tick(), tick_before);
        assert_eq!(engine.state_hash(), hash_before);

        // Launch CoW PIE -> step 30 ticks with player movement -> Stop PIE
        let pie_cfg = sag_world::PieLaunchConfig::default();
        let report = engine.launch_pie(&pie_cfg).expect("launch_pie");
        assert!(engine.is_pie_active());
        assert!(!report.instances_spawned.is_empty());

        for _ in 0..30 {
            let _ = engine.step_fixed(
                &InputFrame {
                    move_dir: Vec3::new(0.0, 0.0, -1.0),
                    jump_pressed: true,
                    dash_pressed: false,
                    fire_pressed: false,
                },
                1.0 / 60.0,
                false,
            );
        }

        engine.stop_pie();
        assert!(!engine.is_pie_active());
        assert_eq!(engine.tick(), tick_before);
        assert_eq!(engine.entity_count(), count_before);
        assert_eq!(
            engine.state_hash(),
            hash_before,
            "EditorAuthored world must be bit-identical after CoW PIE stop!"
        );
    }

    #[cfg(feature = "net")]
    #[test]
    fn engine_networked_multi_pie_modes_and_render_scale() {
        assert_eq!(compute_pie_internal_resolution(1280, 720, 1), (1280, 720));
        assert_eq!(compute_pie_internal_resolution(1280, 720, 2), (1280, 720));
        assert_eq!(compute_pie_internal_resolution(1280, 720, 3), (960, 540));
        assert_eq!(compute_pie_internal_resolution(1280, 720, 4), (960, 540));

        let sample = project_scaffold::locate_bundled_sample().expect("bundled sample");
        let mut engine = EngineRunner::load(&sample, false).expect("load sample");
        let hash_before = engine.state_hash();

        // 1. ListenServer + 1 Client (2P): verify real handshake, host movement, focus-switch client movement, & KBps!
        let listen_cfg = sag_world::PieLaunchConfig {
            net_mode: sag_world::PieNetMode::ListenServer,
            player_count: 2,
            ..sag_world::PieLaunchConfig::default()
        };
        let rep = engine
            .launch_pie(&listen_cfg)
            .expect("launch ListenServer PIE");
        assert_eq!(rep.instances_spawned.len(), 2);
        assert_eq!(engine.secondary_pie_client_instances().len(), 1);
        let p0_start = engine.player_pose().expect("ListenServer Player 0 pose").0;
        let p1_start = engine
            .player_pose_for_instance(WorldInstanceId::PieClient(1))
            .expect("ListenServer Player 1 pose")
            .0;

        for _ in 0..35 {
            let _ = engine.step_fixed(
                &InputFrame {
                    move_dir: Vec3::new(1.0, 0.0, 0.0),
                    jump_pressed: false,
                    dash_pressed: false,
                    fire_pressed: false,
                },
                1.0 / 60.0,
                false,
            );
        }
        let p0_after = engine.player_pose().expect("ListenServer Player 0 moved").0;
        assert!(
            p0_after.x - p0_start.x > 1.0,
            "ListenServer host Player 0 must move +X ({p0_start:?} -> {p0_after:?})"
        );

        // Switch focus to secondary `PieClient(1)` (`Player 2`) and drive it `-Z` across >60 total ticks!
        engine.set_pie_audio_focus(1);
        for _ in 0..35 {
            let _ = engine.step_fixed(
                &InputFrame {
                    move_dir: Vec3::new(0.0, 0.0, -1.0),
                    jump_pressed: false,
                    dash_pressed: false,
                    fire_pressed: false,
                },
                1.0 / 60.0,
                false,
            );
        }
        let p1_after = engine
            .player_pose_for_instance(WorldInstanceId::PieClient(1))
            .expect("ListenServer Player 1 moved")
            .0;
        assert!(
            p1_after.z - p1_start.z < -1.0,
            "ListenServer remote Player 1 must predict & reconcile -Z ({p1_start:?} -> {p1_after:?})"
        );
        let tel = engine.net_telemetry().expect("ListenServer net telemetry");
        assert_eq!(tel.connected_peers, 1);
        assert!(
            tel.downstream_kbps_per_client > 0.0,
            "ListenServer must replicate >0 KB/s downstream to PieClient(1)"
        );
        engine.stop_pie();
        assert_eq!(engine.state_hash(), hash_before);

        // 2. DedicatedServer + 3 Clients (3P): verify all 3 clients connect, move independently, & replicate!
        let ded_cfg = sag_world::PieLaunchConfig {
            net_mode: sag_world::PieNetMode::DedicatedServer,
            player_count: 3,
            ..sag_world::PieLaunchConfig::default()
        };
        let rep_ded = engine
            .launch_pie(&ded_cfg)
            .expect("launch DedicatedServer PIE");
        assert_eq!(rep_ded.instances_spawned.len(), 4); // PieServer + PieClient(0..3)
        assert_eq!(engine.secondary_pie_client_instances().len(), 2);
        let ded_p0_start = engine
            .player_pose_for_instance(WorldInstanceId::PieClient(0))
            .expect("Dedicated P0 pose")
            .0;
        let ded_p1_start = engine
            .player_pose_for_instance(WorldInstanceId::PieClient(1))
            .expect("Dedicated P1 pose")
            .0;

        for _ in 0..35 {
            let _ = engine.step_fixed(
                &InputFrame {
                    move_dir: Vec3::new(0.0, 0.0, -1.0),
                    jump_pressed: false,
                    dash_pressed: true,
                    fire_pressed: false,
                },
                1.0 / 60.0,
                false,
            );
        }
        engine.set_pie_audio_focus(1);
        for _ in 0..35 {
            let _ = engine.step_fixed(
                &InputFrame {
                    move_dir: Vec3::new(1.0, 0.0, 0.0),
                    jump_pressed: false,
                    dash_pressed: false,
                    fire_pressed: false,
                },
                1.0 / 60.0,
                false,
            );
        }
        let ded_p0_after = engine
            .player_pose_for_instance(WorldInstanceId::PieClient(0))
            .unwrap()
            .0;
        let ded_p1_after = engine
            .player_pose_for_instance(WorldInstanceId::PieClient(1))
            .unwrap()
            .0;
        assert!(ded_p0_after.z - ded_p0_start.z < -1.0);
        assert!(ded_p1_after.x - ded_p1_start.x > 1.0);
        let ded_tel = engine.net_telemetry().expect("DedicatedServer telemetry");
        assert_eq!(ded_tel.connected_peers, 3);
        assert!(ded_tel.downstream_kbps_per_client > 0.0);
        engine.stop_pie();
        assert_eq!(engine.state_hash(), hash_before);

        // 3. LocalMesh (2 Nodes + Gateway + 3 Clients = 3P): verify gateway routing, pawn movement & replication!
        let mesh_cfg = sag_world::PieLaunchConfig {
            net_mode: sag_world::PieNetMode::LocalMesh { nodes: 2 },
            player_count: 3,
            ..sag_world::PieLaunchConfig::default()
        };
        let rep_mesh = engine.launch_pie(&mesh_cfg).expect("launch LocalMesh PIE");
        assert_eq!(rep_mesh.instances_spawned.len(), 5); // 2 MeshWorkers + 3 PieClients
        assert_eq!(engine.secondary_pie_client_instances().len(), 2);
        let mesh_p0_start = engine
            .player_pose_for_instance(WorldInstanceId::PieClient(0))
            .expect("LocalMesh P0 pose")
            .0;
        for _ in 0..65 {
            let _ = engine.step_fixed(
                &InputFrame {
                    move_dir: Vec3::new(0.0, 0.0, -1.0),
                    jump_pressed: false,
                    dash_pressed: false,
                    fire_pressed: false,
                },
                1.0 / 60.0,
                false,
            );
        }
        let mesh_p0_after = engine
            .player_pose_for_instance(WorldInstanceId::PieClient(0))
            .unwrap()
            .0;
        assert!(
            mesh_p0_after.z - mesh_p0_start.z < -2.0,
            "LocalMesh P0 must move across MeshGatewayRouter ({mesh_p0_start:?} -> {mesh_p0_after:?})"
        );
        let snap = engine.mesh_inspector_snapshot().expect("mesh snapshot");
        assert_eq!(snap.total_nodes, 2);
        assert_eq!(snap.connected_clients, 3);
        let mesh_tel = engine.net_telemetry().expect("LocalMesh telemetry");
        assert!(mesh_tel.downstream_kbps_per_client > 0.0);
        engine.stop_pie();
        assert_eq!(engine.state_hash(), hash_before);
    }
}
