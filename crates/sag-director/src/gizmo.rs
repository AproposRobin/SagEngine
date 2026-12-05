//! 3-Tier Viewport Picker (`< 0.01 ms` Analytical Ray-vs-Gizmo -> Oriented `yaw_deg` Volume OBB ->
//! Cropped `8x8` `R32Uint` GPU Pick), Screen-Constant 3D Gizmo Math, and Raycast + AABB-Bottom
//! **Drop to Floor** (`TDD-003` §1–§3 & §5).

use crate::undo::TransformRecord;
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3, Vec4};
use sag_assets::AssetRegistry;
use sag_bus::{InformativeVolume, VolumeShape};
use sag_render::{CameraUniformData, GizmoAxisId, GizmoDrawSpec, GizmoModeKind, ViewportRect};
use sag_world::{EntityId, PhysicsWorld, World};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Active 3D viewport manipulation mode (`W` = Move, `E` = Rotate, `R` = Scale, `Q`/`Esc` = Off).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum TransformMode {
    #[default]
    Off,
    Move,
    Rotate,
    Scale,
}

impl TransformMode {
    #[inline]
    pub fn is_active(self) -> bool {
        self != Self::Off
    }

    pub fn to_render_kind(self) -> Option<GizmoModeKind> {
        match self {
            Self::Off => None,
            Self::Move => Some(GizmoModeKind::Move),
            Self::Rotate => Some(GizmoModeKind::Rotate),
            Self::Scale => Some(GizmoModeKind::Scale),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Browse (Q)",
            Self::Move => "Move (W)",
            Self::Rotate => "Rotate (E)",
            Self::Scale => "Scale (R)",
        }
    }
}

/// World-axis vs. object-local gizmo orientation space.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum TransformSpace {
    #[default]
    World,
    Local,
}

/// Optional grid/angle/scale snap increments in Transform Mode.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GizmoSnapConfig {
    pub enabled: bool,
    pub translate_snap_m: f32,
    pub rotate_snap_deg: f32,
    pub scale_snap: f32,
}

impl Default for GizmoSnapConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            translate_snap_m: 0.25,
            rotate_snap_deg: 15.0,
            scale_snap: 0.10,
        }
    }
}

impl GizmoSnapConfig {
    #[inline]
    pub fn snap_translate(self, v: Vec3) -> Vec3 {
        if !self.enabled || self.translate_snap_m <= 1e-4 {
            return v;
        }
        let s = self.translate_snap_m;
        Vec3::new((v.x / s).round() * s, (v.y / s).round() * s, (v.z / s).round() * s)
    }

    #[inline]
    pub fn snap_angle_deg(self, deg: f32) -> f32 {
        if !self.enabled || self.rotate_snap_deg <= 1e-4 {
            return deg;
        }
        let s = self.rotate_snap_deg;
        (deg / s).round() * s
    }

    #[inline]
    pub fn snap_scale(self, v: Vec3) -> Vec3 {
        let clamped = v.max(Vec3::splat(0.05));
        if !self.enabled || self.scale_snap <= 1e-4 {
            return clamped;
        }
        let s = self.scale_snap;
        Vec3::new(
            ((clamped.x / s).round() * s).max(0.05),
            ((clamped.y / s).round() * s).max(0.05),
            ((clamped.z / s).round() * s).max(0.05),
        )
    }
}

/// World-space picking ray originating inside `DockTab::MainViewport`'s `ViewportRect`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ViewportRay {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl ViewportRay {
    /// Unprojects a physical window pixel `(cursor_px_x, cursor_px_y)` relative to `viewport_rect`
    /// (`TDD-003` Risk #4: `(cursor - rect.min)` so docked sidebars never shift pick rays!).
    pub fn from_viewport_pixel(
        camera: &CameraUniformData,
        viewport_rect: ViewportRect,
        cursor_px_x: f32,
        cursor_px_y: f32,
    ) -> Option<Self> {
        let rx = cursor_px_x - viewport_rect.x as f32;
        let ry = cursor_px_y - viewport_rect.y as f32;
        let w = viewport_rect.width.max(1) as f32;
        let h = viewport_rect.height.max(1) as f32;
        if rx < 0.0 || ry < 0.0 || rx > w || ry > h {
            return None;
        }
        let ndc_x = (rx / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (ry / h) * 2.0;

        let inv_vp = camera.view_proj(w / h).inverse();
        let near_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        if near_clip.w.abs() < 1e-6 || far_clip.w.abs() < 1e-6 {
            return None;
        }
        let near_ws = near_clip.truncate() / near_clip.w;
        let far_ws = far_clip.truncate() / far_clip.w;
        let dir = (far_ws - near_ws).normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return None;
        }
        Some(Self {
            origin: near_ws,
            dir,
        })
    }
}

/// Computes a screen-constant world scale for a 3D Gizmo at `origin` viewed from `camera_pos`.
pub fn compute_gizmo_world_scale(camera_pos: Vec3, origin: Vec3) -> f32 {
    let dist = (camera_pos - origin).length().max(0.5);
    (dist * 0.16).clamp(0.25, 64.0)
}

/// Builds a [`GizmoDrawSpec`] for the active selection if `mode != TransformMode::Off`.
pub fn build_gizmo_draw_spec(
    camera_pos: Vec3,
    entity_pos: [f32; 3],
    entity_rot_ypr_deg: [f32; 3],
    mode: TransformMode,
    space: TransformSpace,
    active_axis: GizmoAxisId,
) -> Option<GizmoDrawSpec> {
    let render_mode = mode.to_render_kind()?;
    let origin = Vec3::from_array(entity_pos);
    let rotation = match space {
        TransformSpace::World => Quat::IDENTITY,
        TransformSpace::Local => Quat::from_euler(
            EulerRot::YXZ,
            entity_rot_ypr_deg[0].to_radians(),
            entity_rot_ypr_deg[1].to_radians(),
            entity_rot_ypr_deg[2].to_radians(),
        ),
    };
    Some(GizmoDrawSpec {
        origin,
        rotation,
        world_scale: compute_gizmo_world_scale(camera_pos, origin),
        mode: render_mode,
        active_axis,
    })
}

/// Tier-1 Picker (`< 0.01 ms` CPU): Analytical Ray-vs-Gizmo handle intersection test.
pub fn ray_pick_gizmo(ray: ViewportRay, gizmo: &GizmoDrawSpec) -> GizmoAxisId {
    let o = gizmo.origin;
    let s = gizmo.world_scale.max(0.1);
    let ax = gizmo.rotation * Vec3::X;
    let ay = gizmo.rotation * Vec3::Y;
    let az = gizmo.rotation * Vec3::Z;

    match gizmo.mode {
        GizmoModeKind::Move | GizmoModeKind::Scale => {
            // Check planar quads first (Move mode only)
            if gizmo.mode == GizmoModeKind::Move {
                let lo = s * 0.20;
                let hi = s * 0.38;
                for (u, v, normal, id) in [
                    (ax, ay, az, GizmoAxisId::XY),
                    (ax, az, ay, GizmoAxisId::XZ),
                    (ay, az, ax, GizmoAxisId::YZ),
                ] {
                    let denom = ray.dir.dot(normal);
                    if denom.abs() > 1e-4 {
                        let t = (o - ray.origin).dot(normal) / denom;
                        if t > 0.0 {
                            let hit = ray.origin + ray.dir * t - o;
                            let cu = hit.dot(u);
                            let cv = hit.dot(v);
                            if (lo..=hi).contains(&cu) && (lo..=hi).contains(&cv) {
                                return id;
                            }
                        }
                    }
                }
            }

            // Check closest distance between ray and each axis segment [0..s]
            let radius_tol = s * 0.085;
            let mut best = (GizmoAxisId::None, radius_tol);
            for (dir, id) in [(ax, GizmoAxisId::X), (ay, GizmoAxisId::Y), (az, GizmoAxisId::Z)] {
                let dist = ray_segment_distance(ray.origin, ray.dir, o, o + dir * s);
                if dist < best.1 {
                    best = (id, dist);
                }
            }
            best.0
        }
        GizmoModeKind::Rotate => {
            let ring_tol = s * 0.10;
            let mut best = (GizmoAxisId::None, ring_tol);
            for (normal, id) in [(ax, GizmoAxisId::X), (ay, GizmoAxisId::Y), (az, GizmoAxisId::Z)] {
                let denom = ray.dir.dot(normal);
                if denom.abs() > 1e-4 {
                    let t = (o - ray.origin).dot(normal) / denom;
                    if t > 0.0 {
                        let hit = ray.origin + ray.dir * t;
                        let radial_err = ((hit - o).length() - s).abs();
                        if radial_err < best.1 {
                            best = (id, radial_err);
                        }
                    }
                }
            }
            best.0
        }
    }
}

/// Tier-2 Picker (`< 0.05 ms` CPU): Analytical Ray-vs-Oriented-Volume (`yaw_deg` OBB, Cylinder, SplinePrism).
pub fn ray_pick_oriented_volume(
    ray: ViewportRay,
    volumes: &BTreeMap<String, InformativeVolume>,
) -> Option<(String, f32)> {
    let mut best: Option<(String, f32)> = None;
    for (id, vol) in volumes {
        let hit_t = match &vol.shape {
            VolumeShape::OrientedBox {
                center,
                half_extents,
                yaw_deg,
            } => {
                let c = Vec3::from_array(*center);
                let h = Vec3::from_array(*half_extents).abs().max(Vec3::splat(0.05));
                let inv_rot = Quat::from_rotation_y(-yaw_deg.to_radians());
                let local_orig = inv_rot * (ray.origin - c);
                let local_dir = inv_rot * ray.dir;
                ray_aabb_hit(local_orig, local_dir, -h, h)
            }
            _ => {
                let (min, max) = vol.shape.aabb();
                ray_aabb_hit(ray.origin, ray.dir, min, max)
            }
        };
        if let Some(t) = hit_t {
            if best.as_ref().is_none_or(|(_, bt)| t < *bt) {
                best = Some((id.clone(), t));
            }
        }
    }
    best
}

/// Extracts per-volume `yaw_deg` map for `WgpuRenderer::set_volume_yaws` so 3D volume wireframes
/// render with their authored `OrientedBox.yaw_deg` rotation (`TDD-003` §3).
pub fn extract_volume_yaws(volumes: &BTreeMap<String, InformativeVolume>) -> BTreeMap<String, f32> {
    let mut out = BTreeMap::new();
    for (id, vol) in volumes {
        if let VolumeShape::OrientedBox { yaw_deg, .. } = vol.shape {
            if yaw_deg.abs() > 1e-4 {
                out.insert(id.clone(), yaw_deg);
            }
        }
    }
    out
}

/// Projects screen-space cursor delta into a world-space translation delta along `axis`.
pub fn compute_gizmo_drag_translation(
    camera: &CameraUniformData,
    viewport_rect: ViewportRect,
    gizmo: &GizmoDrawSpec,
    pointer_delta_px: Vec2,
) -> Vec3 {
    let dist = (camera.position - gizmo.origin).length().max(0.5);
    let meters_per_px = dist / viewport_rect.height.max(1) as f32;
    let right = (camera.target - camera.position)
        .cross(camera.up)
        .normalize_or_zero();
    let up = camera.up.normalize_or_zero();
    let world_drag = (right * pointer_delta_px.x - up * pointer_delta_px.y) * meters_per_px * 1.15;

    let ax = gizmo.rotation * Vec3::X;
    let ay = gizmo.rotation * Vec3::Y;
    let az = gizmo.rotation * Vec3::Z;
    match gizmo.active_axis {
        GizmoAxisId::X => ax * world_drag.dot(ax),
        GizmoAxisId::Y => ay * world_drag.dot(ay),
        GizmoAxisId::Z => az * world_drag.dot(az),
        GizmoAxisId::XY => ax * world_drag.dot(ax) + ay * world_drag.dot(ay),
        GizmoAxisId::XZ => ax * world_drag.dot(ax) + az * world_drag.dot(az),
        GizmoAxisId::YZ => ay * world_drag.dot(ay) + az * world_drag.dot(az),
        GizmoAxisId::Uniform | GizmoAxisId::None => Vec3::ZERO,
    }
}

/// Converts screen-space cursor drag into updated canonical `EulerRot::YXZ` `[yaw_deg, pitch_deg, roll_deg]`
/// for 3D Rotate (`E`) gizmo rings (`X`, `Y`, `Z`).
pub fn compute_gizmo_drag_rotation_deg(
    gizmo: &GizmoDrawSpec,
    current_ypr_deg: [f32; 3],
    pointer_delta_px: Vec2,
    snap: GizmoSnapConfig,
) -> [f32; 3] {
    let local_axis = match gizmo.active_axis {
        GizmoAxisId::X => Vec3::X,
        GizmoAxisId::Y => Vec3::Y,
        GizmoAxisId::Z => Vec3::Z,
        _ => return current_ypr_deg,
    };
    let delta_deg = (pointer_delta_px.x - pointer_delta_px.y) * 0.45;
    if delta_deg.abs() < 1e-5 {
        return current_ypr_deg;
    }
    let current_q = Quat::from_euler(
        EulerRot::YXZ,
        current_ypr_deg[0].to_radians(),
        current_ypr_deg[1].to_radians(),
        current_ypr_deg[2].to_radians(),
    );
    let axis_ws = (gizmo.rotation * local_axis).normalize_or_zero();
    if axis_ws.length_squared() < 0.5 {
        return current_ypr_deg;
    }
    let next_q = (Quat::from_axis_angle(axis_ws, delta_deg.to_radians()) * current_q).normalize();
    let (y, p, r) = next_q.to_euler(EulerRot::YXZ);
    [
        snap.snap_angle_deg(y.to_degrees()),
        snap.snap_angle_deg(p.to_degrees()),
        snap.snap_angle_deg(r.to_degrees()),
    ]
}

/// Converts screen-space cursor drag into updated non-negative `Vec3` scale (`>= 0.05`)
/// for 3D Scale (`R`) gizmo handles (`X`, `Y`, `Z`, or `Uniform`).
pub fn compute_gizmo_drag_scale(
    camera: &CameraUniformData,
    viewport_rect: ViewportRect,
    gizmo: &GizmoDrawSpec,
    current_scale: Vec3,
    pointer_delta_px: Vec2,
    snap: GizmoSnapConfig,
) -> Vec3 {
    if gizmo.active_axis == GizmoAxisId::Uniform {
        let factor = (1.0 + (pointer_delta_px.x - pointer_delta_px.y) * 0.008).clamp(0.2, 5.0);
        return snap.snap_scale(current_scale * factor);
    }
    let axis_delta_ws = compute_gizmo_drag_translation(camera, viewport_rect, gizmo, pointer_delta_px);
    let ax = gizmo.rotation * Vec3::X;
    let ay = gizmo.rotation * Vec3::Y;
    let az = gizmo.rotation * Vec3::Z;
    let scale_delta = match gizmo.active_axis {
        GizmoAxisId::X => Vec3::new(axis_delta_ws.dot(ax), 0.0, 0.0),
        GizmoAxisId::Y => Vec3::new(0.0, axis_delta_ws.dot(ay), 0.0),
        GizmoAxisId::Z => Vec3::new(0.0, 0.0, axis_delta_ws.dot(az)),
        _ => Vec3::ZERO,
    } / gizmo.world_scale.max(0.25);
    snap.snap_scale(current_scale + scale_delta)
}

/// Applies the total accumulated cursor delta (`accum_pointer_delta_px`) since gizmo drag start
/// against the unsnapped initial transforms of all selected entities (`initial_batch`),
/// preserving group relative offsets and stepping grid/angle/scale snapping smoothly across
/// high-frequency (`125–1000 Hz`) sub-pixel `CursorMoved` events (`TDD-003` §1.3, §6.2, Risk #3).
#[allow(clippy::too_many_arguments)]
pub fn apply_accumulated_gizmo_drag(
    camera: &CameraUniformData,
    viewport_rect: ViewportRect,
    pivot_initial: TransformRecord,
    initial_batch: &[(u64, TransformRecord)],
    mode: TransformMode,
    space: TransformSpace,
    axis: GizmoAxisId,
    snap: GizmoSnapConfig,
    accum_pointer_delta_px: Vec2,
) -> Option<Vec<TransformRecord>> {
    if !mode.is_active() || axis == GizmoAxisId::None || initial_batch.is_empty() {
        return None;
    }
    let gspec = build_gizmo_draw_spec(
        camera.position,
        pivot_initial.position,
        pivot_initial.rotation_ypr_deg,
        mode,
        space,
        axis,
    )?;

    let out = match mode {
        TransformMode::Move => {
            let raw_delta_ws =
                compute_gizmo_drag_translation(camera, viewport_rect, &gspec, accum_pointer_delta_px);
            let pivot_start = Vec3::from_array(pivot_initial.position);
            let snapped_pivot = snap.snap_translate(pivot_start + raw_delta_ws);
            let effective_delta = snapped_pivot - pivot_start;
            initial_batch
                .iter()
                .map(|(_, rec)| TransformRecord {
                    position: (Vec3::from_array(rec.position) + effective_delta).to_array(),
                    rotation_ypr_deg: rec.rotation_ypr_deg,
                    scale: rec.scale,
                })
                .collect()
        }
        TransformMode::Rotate => {
            let local_axis = match axis {
                GizmoAxisId::X => Vec3::X,
                GizmoAxisId::Y => Vec3::Y,
                GizmoAxisId::Z => Vec3::Z,
                _ => return Some(initial_batch.iter().map(|(_, r)| *r).collect()),
            };
            let raw_deg = (accum_pointer_delta_px.x - accum_pointer_delta_px.y) * 0.45;
            let snapped_deg = snap.snap_angle_deg(raw_deg);
            let axis_ws = (gspec.rotation * local_axis).normalize_or_zero();
            if axis_ws.length_squared() < 0.5 || snapped_deg.abs() < 1e-5 {
                return Some(initial_batch.iter().map(|(_, r)| *r).collect());
            }
            let rot_delta = Quat::from_axis_angle(axis_ws, snapped_deg.to_radians());
            initial_batch
                .iter()
                .map(|(_, rec)| {
                    let init_q = Quat::from_euler(
                        EulerRot::YXZ,
                        rec.rotation_ypr_deg[0].to_radians(),
                        rec.rotation_ypr_deg[1].to_radians(),
                        rec.rotation_ypr_deg[2].to_radians(),
                    );
                    let next_q = (rot_delta * init_q).normalize();
                    let (y, p, r) = next_q.to_euler(EulerRot::YXZ);
                    TransformRecord {
                        position: rec.position,
                        rotation_ypr_deg: [y.to_degrees(), p.to_degrees(), r.to_degrees()],
                        scale: rec.scale,
                    }
                })
                .collect()
        }
        TransformMode::Scale => {
            if axis == GizmoAxisId::Uniform {
                let factor = (1.0
                    + (accum_pointer_delta_px.x - accum_pointer_delta_px.y) * 0.008)
                    .clamp(0.1, 20.0);
                initial_batch
                    .iter()
                    .map(|(_, rec)| TransformRecord {
                        position: rec.position,
                        rotation_ypr_deg: rec.rotation_ypr_deg,
                        scale: snap
                            .snap_scale(Vec3::from_array(rec.scale) * factor)
                            .to_array(),
                    })
                    .collect()
            } else {
                let axis_delta_ws = compute_gizmo_drag_translation(
                    camera,
                    viewport_rect,
                    &gspec,
                    accum_pointer_delta_px,
                );
                let ax = gspec.rotation * Vec3::X;
                let ay = gspec.rotation * Vec3::Y;
                let az = gspec.rotation * Vec3::Z;
                let scale_delta = match axis {
                    GizmoAxisId::X => Vec3::new(axis_delta_ws.dot(ax), 0.0, 0.0),
                    GizmoAxisId::Y => Vec3::new(0.0, axis_delta_ws.dot(ay), 0.0),
                    GizmoAxisId::Z => Vec3::new(0.0, 0.0, axis_delta_ws.dot(az)),
                    _ => Vec3::ZERO,
                } / gspec.world_scale.max(0.25);
                initial_batch
                    .iter()
                    .map(|(_, rec)| TransformRecord {
                        position: rec.position,
                        rotation_ypr_deg: rec.rotation_ypr_deg,
                        scale: snap
                            .snap_scale(Vec3::from_array(rec.scale) + scale_delta)
                            .to_array(),
                    })
                    .collect()
            }
        }
        TransformMode::Off => initial_batch.iter().map(|(_, r)| *r).collect(),
    };
    Some(out)
}

/// Real **Drop to Floor** (`TDD-003` §1 & §6): casts a downward ray against `PhysicsWorld`
/// (ignoring the entity itself) and offsets by `-bounds_local.min.y * scale.y` so the bottom
/// of the object's AABB rests flush on the surface below!
pub fn compute_drop_to_floor_position(
    world: &World,
    physics: &PhysicsWorld,
    assets: &AssetRegistry,
    entity_id: EntityId,
) -> Option<[f32; 3]> {
    let tf = world.get_local_transform(entity_id)?;
    let slot_id = world
        .get_semantic_meta(entity_id)
        .map(|m| m.slot_id.as_str())
        .unwrap_or("");

    let bottom_offset_y = if let Some(mesh) = assets.get_mesh(slot_id) {
        (-mesh.bounds.min[1]) * tf.scale.y.abs()
    } else if let Some(pb) = world.get_physics_body(entity_id) {
        pb.collider.half_extents_aabb().y * tf.scale.y.abs()
    } else {
        0.0
    };

    // Cast downward from slightly above the entity's center; if the first hit is the entity itself,
    // step just below the entity's bottom and cast again!
    let start = tf.position + Vec3::new(0.0, 0.25, 0.0);
    let hit_y = match physics.raycast(start, Vec3::NEG_Y, 500.0) {
        Some(hit) if hit.entity.canonical() != entity_id.canonical() => hit.point.y,
        _ => {
            let below_self = tf.position - Vec3::new(0.0, bottom_offset_y + 0.02, 0.0);
            physics
                .raycast(below_self, Vec3::NEG_Y, 500.0)
                .filter(|h| h.entity.canonical() != entity_id.canonical())
                .map(|h| h.point.y)
                .unwrap_or(0.0)
        }
    };

    let _ = Mat4::IDENTITY;
    Some([tf.position.x, hit_y + bottom_offset_y, tf.position.z])
}

fn ray_segment_distance(ray_o: Vec3, ray_d: Vec3, seg_a: Vec3, seg_b: Vec3) -> f32 {
    let u = ray_d;
    let v = seg_b - seg_a;
    let w = ray_o - seg_a;
    let a = u.dot(u);
    let b = u.dot(v);
    let c = v.dot(v);
    let d = u.dot(w);
    let e = v.dot(w);
    let denom = a * c - b * b;

    let (sc, tc) = if denom < 1e-6 {
        (0.0, (e / c.max(1e-6)).clamp(0.0, 1.0))
    } else {
        let t_raw = (a * e - b * d) / denom;
        let tc = t_raw.clamp(0.0, 1.0);
        let sc = ((b * tc - d) / a.max(1e-6)).max(0.0);
        (sc, tc)
    };
    let p_ray = ray_o + u * sc;
    let p_seg = seg_a + v * tc;
    (p_ray - p_seg).length()
}

fn ray_aabb_hit(orig: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let mut tmin = 0.0_f32;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let o = orig[axis];
        let d = dir[axis];
        if d.abs() < 1e-6 {
            if o < min[axis] || o > max[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (min[axis] - o) * inv;
            let mut t2 = (max[axis] - o) * inv;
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
    (tmax >= 0.0).then_some(if tmin >= 0.0 { tmin } else { tmax })
}
