use std::collections::BTreeMap;
use std::f32::consts::TAU;

use glam::Vec3;

use crate::mesh::{MeshData, ProxyVertex};
use crate::slots::{Aabb, AssetSlot, AssetSource, ProxyRecipe};

/// Procedurally generates a deterministic, outward-facing greybox proxy mesh
/// scaled precisely to `slot.bounds_local`, tinted with `slot.semantic_role.proxy_rgba()`,
/// and populated with the slot's declared sockets.
pub fn generate_proxy_mesh(slot: &AssetSlot) -> MeshData {
    let color = slot.semantic_role.proxy_rgba();
    let min = Vec3::from(slot.bounds_local.min);
    let max = Vec3::from(slot.bounds_local.max);

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    match slot.proxy_recipe {
        ProxyRecipe::ChamferedBox {
            bevel,
            grid_scale_m,
        } => build_chamfered_box(
            &mut vertices,
            &mut indices,
            min,
            max,
            bevel,
            grid_scale_m,
            color,
        ),
        ProxyRecipe::Cylinder { segments } => {
            build_cylinder(&mut vertices, &mut indices, min, max, segments, color)
        }
        ProxyRecipe::Capsule { segments } => {
            build_capsule(&mut vertices, &mut indices, min, max, segments, color)
        }
        ProxyRecipe::StairRamp { steps } => {
            build_stair_ramp(&mut vertices, &mut indices, min, max, steps, color)
        }
        ProxyRecipe::Archway { thickness } => {
            build_archway(&mut vertices, &mut indices, min, max, thickness, color)
        }
        ProxyRecipe::Plane => build_plane(&mut vertices, &mut indices, min, max, color),
    }

    let bounds = Aabb::from_points(vertices.iter().map(|v| v.position));
    let sockets: BTreeMap<String, [f32; 3]> = slot
        .sockets
        .iter()
        .map(|s| (s.name.clone(), s.local_pos))
        .collect();
    let socket_transforms: BTreeMap<String, crate::object_bundle::SocketTransform> = slot
        .sockets
        .iter()
        .map(|s| {
            let rot = glam::Quat::from_euler(
                glam::EulerRot::YXZ,
                s.local_rot_deg[0].to_radians(),
                s.local_rot_deg[1].to_radians(),
                s.local_rot_deg[2].to_radians(),
            );
            (
                s.name.clone(),
                crate::object_bundle::SocketTransform {
                    translation: Vec3::from(s.local_pos),
                    rotation: rot,
                    scale: Vec3::ONE,
                },
            )
        })
        .collect();

    MeshData::with_socket_transforms(
        vertices,
        indices,
        bounds,
        sockets,
        socket_transforms,
        AssetSource::ProceduralProxy,
    )
}

fn triplanar_uv(pos: Vec3, normal: Vec3, grid_scale_m: f32) -> [f32; 2] {
    let scale = grid_scale_m.max(0.01);
    let nx = normal.x.abs();
    let ny = normal.y.abs();
    let nz = normal.z.abs();
    if nx >= ny && nx >= nz {
        [pos.z / scale, pos.y / scale]
    } else if ny >= nx && ny >= nz {
        [pos.x / scale, pos.z / scale]
    } else {
        [pos.x / scale, pos.y / scale]
    }
}

#[allow(clippy::too_many_arguments)]
fn push_flat_tri(
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    p0: Vec3,
    mut p1: Vec3,
    mut p2: Vec3,
    outward_hint: Vec3,
    grid_scale_m: f32,
    color: [f32; 4],
) {
    let mut raw_normal = (p1 - p0).cross(p2 - p0);
    if raw_normal.length_squared() < 1e-12 {
        return;
    }
    if raw_normal.dot(outward_hint) < 0.0 {
        std::mem::swap(&mut p1, &mut p2);
        raw_normal = -raw_normal;
    }
    let normal = raw_normal.normalize();
    let base = vertices.len() as u32;
    for p in [p0, p1, p2] {
        vertices.push(ProxyVertex {
            position: p.to_array(),
            normal: normal.to_array(),
            uv: triplanar_uv(p, normal, grid_scale_m),
            color,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

#[allow(clippy::too_many_arguments)]
fn push_flat_quad(
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    outward_hint: Vec3,
    grid_scale_m: f32,
    color: [f32; 4],
) {
    let mut c1 = p1;
    let mut c3 = p3;
    let mut raw_normal = (c1 - p0).cross(p2 - p0);
    if raw_normal.length_squared() < 1e-12 {
        return;
    }
    if raw_normal.dot(outward_hint) < 0.0 {
        std::mem::swap(&mut c1, &mut c3);
        raw_normal = -raw_normal;
    }
    let normal = raw_normal.normalize();
    let base = vertices.len() as u32;
    for p in [p0, c1, p2, c3] {
        vertices.push(ProxyVertex {
            position: p.to_array(),
            normal: normal.to_array(),
            uv: triplanar_uv(p, normal, grid_scale_m),
            color,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn push_axis_box(
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    min: Vec3,
    max: Vec3,
    grid_scale_m: f32,
    color: [f32; 4],
) {
    let p000 = Vec3::new(min.x, min.y, min.z);
    let p100 = Vec3::new(max.x, min.y, min.z);
    let p110 = Vec3::new(max.x, max.y, min.z);
    let p010 = Vec3::new(min.x, max.y, min.z);
    let p001 = Vec3::new(min.x, min.y, max.z);
    let p101 = Vec3::new(max.x, min.y, max.z);
    let p111 = Vec3::new(max.x, max.y, max.z);
    let p011 = Vec3::new(min.x, max.y, max.z);

    // +X, -X
    push_flat_quad(vertices, indices, p100, p110, p111, p101, Vec3::X, grid_scale_m, color);
    push_flat_quad(vertices, indices, p000, p001, p011, p010, Vec3::NEG_X, grid_scale_m, color);
    // +Y, -Y
    push_flat_quad(vertices, indices, p010, p011, p111, p110, Vec3::Y, grid_scale_m, color);
    push_flat_quad(vertices, indices, p000, p100, p101, p001, Vec3::NEG_Y, grid_scale_m, color);
    // +Z, -Z
    push_flat_quad(vertices, indices, p001, p101, p111, p011, Vec3::Z, grid_scale_m, color);
    push_flat_quad(vertices, indices, p000, p010, p110, p100, Vec3::NEG_Z, grid_scale_m, color);
}

fn build_chamfered_box(
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    min: Vec3,
    max: Vec3,
    bevel: f32,
    grid_scale_m: f32,
    color: [f32; 4],
) {
    let extents = max - min;
    let min_ext = extents.x.min(extents.y).min(extents.z);
    let b = bevel.clamp(0.0, (min_ext * 0.45).max(0.0));
    if b <= 1e-5 || min_ext <= 1e-5 {
        push_axis_box(vertices, indices, min, max, grid_scale_m, color);
        return;
    }

    let ix0 = min.x + b;
    let ix1 = max.x - b;
    let iy0 = min.y + b;
    let iy1 = max.y - b;
    let iz0 = min.z + b;
    let iz1 = max.z - b;

    // 6 inset main faces touching exact outer bounds
    push_flat_quad(
        vertices,
        indices,
        Vec3::new(max.x, iy0, iz0),
        Vec3::new(max.x, iy1, iz0),
        Vec3::new(max.x, iy1, iz1),
        Vec3::new(max.x, iy0, iz1),
        Vec3::X,
        grid_scale_m,
        color,
    );
    push_flat_quad(
        vertices,
        indices,
        Vec3::new(min.x, iy0, iz0),
        Vec3::new(min.x, iy0, iz1),
        Vec3::new(min.x, iy1, iz1),
        Vec3::new(min.x, iy1, iz0),
        Vec3::NEG_X,
        grid_scale_m,
        color,
    );
    push_flat_quad(
        vertices,
        indices,
        Vec3::new(ix0, max.y, iz0),
        Vec3::new(ix0, max.y, iz1),
        Vec3::new(ix1, max.y, iz1),
        Vec3::new(ix1, max.y, iz0),
        Vec3::Y,
        grid_scale_m,
        color,
    );
    push_flat_quad(
        vertices,
        indices,
        Vec3::new(ix0, min.y, iz0),
        Vec3::new(ix1, min.y, iz0),
        Vec3::new(ix1, min.y, iz1),
        Vec3::new(ix0, min.y, iz1),
        Vec3::NEG_Y,
        grid_scale_m,
        color,
    );
    push_flat_quad(
        vertices,
        indices,
        Vec3::new(ix0, iy0, max.z),
        Vec3::new(ix1, iy0, max.z),
        Vec3::new(ix1, iy1, max.z),
        Vec3::new(ix0, iy1, max.z),
        Vec3::Z,
        grid_scale_m,
        color,
    );
    push_flat_quad(
        vertices,
        indices,
        Vec3::new(ix0, iy0, min.z),
        Vec3::new(ix0, iy1, min.z),
        Vec3::new(ix1, iy1, min.z),
        Vec3::new(ix1, iy0, min.z),
        Vec3::NEG_Z,
        grid_scale_m,
        color,
    );

    // 4 X-aligned edge bevels (Y/Z)
    for (sy, fy, py) in [(1.0_f32, max.y, iy1), (-1.0_f32, min.y, iy0)] {
        for (sz, fz, pz) in [(1.0_f32, max.z, iz1), (-1.0_f32, min.z, iz0)] {
            push_flat_quad(
                vertices,
                indices,
                Vec3::new(ix0, fy, pz),
                Vec3::new(ix1, fy, pz),
                Vec3::new(ix1, py, fz),
                Vec3::new(ix0, py, fz),
                Vec3::new(0.0, sy, sz),
                grid_scale_m,
                color,
            );
        }
    }

    // 4 Y-aligned edge bevels (X/Z)
    for (sx, fx, px) in [(1.0_f32, max.x, ix1), (-1.0_f32, min.x, ix0)] {
        for (sz, fz, pz) in [(1.0_f32, max.z, iz1), (-1.0_f32, min.z, iz0)] {
            push_flat_quad(
                vertices,
                indices,
                Vec3::new(fx, iy0, pz),
                Vec3::new(fx, iy1, pz),
                Vec3::new(px, iy1, fz),
                Vec3::new(px, iy0, fz),
                Vec3::new(sx, 0.0, sz),
                grid_scale_m,
                color,
            );
        }
    }

    // 4 Z-aligned edge bevels (X/Y)
    for (sx, fx, px) in [(1.0_f32, max.x, ix1), (-1.0_f32, min.x, ix0)] {
        for (sy, fy, py) in [(1.0_f32, max.y, iy1), (-1.0_f32, min.y, iy0)] {
            push_flat_quad(
                vertices,
                indices,
                Vec3::new(fx, py, iz0),
                Vec3::new(fx, py, iz1),
                Vec3::new(px, fy, iz1),
                Vec3::new(px, fy, iz0),
                Vec3::new(sx, sy, 0.0),
                grid_scale_m,
                color,
            );
        }
    }

    // 8 corner bevel triangles
    for (sx, fx, px) in [(1.0_f32, max.x, ix1), (-1.0_f32, min.x, ix0)] {
        for (sy, fy, py) in [(1.0_f32, max.y, iy1), (-1.0_f32, min.y, iy0)] {
            for (sz, fz, pz) in [(1.0_f32, max.z, iz1), (-1.0_f32, min.z, iz0)] {
                push_flat_tri(
                    vertices,
                    indices,
                    Vec3::new(fx, py, pz),
                    Vec3::new(px, fy, pz),
                    Vec3::new(px, py, fz),
                    Vec3::new(sx, sy, sz),
                    grid_scale_m,
                    color,
                );
            }
        }
    }
}

/// Computes normalized 2D ring points `[(ux, uz)]` whose min/max X and Z exactly span `[-1, 1]`.
fn normalized_ring(segments: u32) -> Vec<(f32, f32)> {
    let seg = segments.max(3) as usize;
    let mut raw = Vec::with_capacity(seg);
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;

    for i in 0..seg {
        let theta = (i as f32 / seg as f32) * TAU;
        let x = theta.cos();
        let z = theta.sin();
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_z = min_z.min(z);
        max_z = max_z.max(z);
        raw.push((x, z));
    }

    let cx = (min_x + max_x) * 0.5;
    let cz = (min_z + max_z) * 0.5;
    let hx = ((max_x - min_x) * 0.5).max(1e-5);
    let hz = ((max_z - min_z) * 0.5).max(1e-5);

    raw.into_iter()
        .map(|(x, z)| ((x - cx) / hx, (z - cz) / hz))
        .collect()
}

fn push_oriented_smooth_tri(
    indices: &mut Vec<u32>,
    vertices: &[ProxyVertex],
    i0: u32,
    i1: u32,
    i2: u32,
) {
    let p0 = Vec3::from(vertices[i0 as usize].position);
    let p1 = Vec3::from(vertices[i1 as usize].position);
    let p2 = Vec3::from(vertices[i2 as usize].position);
    let n_avg = Vec3::from(vertices[i0 as usize].normal)
        + Vec3::from(vertices[i1 as usize].normal)
        + Vec3::from(vertices[i2 as usize].normal);
    let cross = (p1 - p0).cross(p2 - p0);
    if cross.length_squared() < 1e-12 {
        return;
    }
    if cross.dot(n_avg) >= 0.0 {
        indices.extend_from_slice(&[i0, i1, i2]);
    } else {
        indices.extend_from_slice(&[i0, i2, i1]);
    }
}

fn build_cylinder(
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    min: Vec3,
    max: Vec3,
    segments: u32,
    color: [f32; 4],
) {
    let center = (min + max) * 0.5;
    let half = (max - min) * 0.5;
    let ring = normalized_ring(segments);
    let seg = ring.len();

    // Side wall vertices (bottom ring then top ring)
    let side_base = vertices.len() as u32;
    for (i, &(ux, uz)) in ring.iter().enumerate() {
        let u = i as f32 / seg as f32;
        let x = center.x + ux * half.x;
        let z = center.z + uz * half.z;
        let n = Vec3::new(
            ux * half.z.max(1e-5),
            0.0,
            uz * half.x.max(1e-5),
        )
        .normalize_or_zero();
        let n = if n.length_squared() < 1e-6 {
            Vec3::X
        } else {
            n
        };
        vertices.push(ProxyVertex {
            position: [x, min.y, z],
            normal: n.to_array(),
            uv: [u, 0.0],
            color,
        });
        vertices.push(ProxyVertex {
            position: [x, max.y, z],
            normal: n.to_array(),
            uv: [u, (max.y - min.y).max(0.01)],
            color,
        });
    }

    for i in 0..seg {
        let next = (i + 1) % seg;
        let b0 = side_base + (i * 2) as u32;
        let t0 = b0 + 1;
        let b1 = side_base + (next * 2) as u32;
        let t1 = b1 + 1;
        push_oriented_smooth_tri(indices, vertices, b0, b1, t1);
        push_oriented_smooth_tri(indices, vertices, b0, t1, t0);
    }

    // Top and bottom caps
    let top_center_idx = vertices.len() as u32;
    vertices.push(ProxyVertex {
        position: [center.x, max.y, center.z],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
        color,
    });
    let top_ring_base = vertices.len() as u32;
    for &(ux, uz) in &ring {
        vertices.push(ProxyVertex {
            position: [center.x + ux * half.x, max.y, center.z + uz * half.z],
            normal: [0.0, 1.0, 0.0],
            uv: [ux * 0.5 + 0.5, uz * 0.5 + 0.5],
            color,
        });
    }
    for i in 0..seg {
        let next = (i + 1) % seg;
        push_oriented_smooth_tri(
            indices,
            vertices,
            top_center_idx,
            top_ring_base + next as u32,
            top_ring_base + i as u32,
        );
    }

    let bot_center_idx = vertices.len() as u32;
    vertices.push(ProxyVertex {
        position: [center.x, min.y, center.z],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.5],
        color,
    });
    let bot_ring_base = vertices.len() as u32;
    for &(ux, uz) in &ring {
        vertices.push(ProxyVertex {
            position: [center.x + ux * half.x, min.y, center.z + uz * half.z],
            normal: [0.0, -1.0, 0.0],
            uv: [ux * 0.5 + 0.5, uz * 0.5 + 0.5],
            color,
        });
    }
    for i in 0..seg {
        let next = (i + 1) % seg;
        push_oriented_smooth_tri(
            indices,
            vertices,
            bot_center_idx,
            bot_ring_base + i as u32,
            bot_ring_base + next as u32,
        );
    }
}

fn build_capsule(
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    min: Vec3,
    max: Vec3,
    segments: u32,
    color: [f32; 4],
) {
    let center = (min + max) * 0.5;
    let half = (max - min) * 0.5;
    let ring = normalized_ring(segments.max(4));
    let seg = ring.len();
    let hemi_steps = (seg / 4).max(2);

    let r_y = half.x.min(half.z).min(half.y).max(0.0);
    let cyl_bot = min.y + r_y;
    let cyl_top = max.y - r_y;

    // Build latitude rings from bottom hemisphere equator -> top hemisphere equator,
    // plus explicit south & north poles.
    let mut ring_specs: Vec<(f32, f32, f32)> = Vec::new(); // (y, radial_scale, ny)
    for k in 1..=hemi_steps {
        let frac = k as f32 / hemi_steps as f32;
        let angle = -std::f32::consts::FRAC_PI_2 * (1.0 - frac);
        ring_specs.push((cyl_bot + r_y * angle.sin(), angle.cos(), angle.sin()));
    }
    if (cyl_top - cyl_bot).abs() > 1e-5 {
        ring_specs.push((cyl_top, 1.0, 0.0));
    }
    for k in 1..hemi_steps {
        let frac = k as f32 / hemi_steps as f32;
        let angle = std::f32::consts::FRAC_PI_2 * frac;
        ring_specs.push((cyl_top + r_y * angle.sin(), angle.cos(), angle.sin()));
    }

    let south_pole_idx = vertices.len() as u32;
    vertices.push(ProxyVertex {
        position: [center.x, min.y, center.z],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.0],
        color,
    });

    let num_rings = ring_specs.len();
    let rings_start = vertices.len() as u32;
    for (r_idx, &(y, rad_scale, ny_hint)) in ring_specs.iter().enumerate() {
        let v = (r_idx + 1) as f32 / (num_rings + 1) as f32;
        for (i, &(ux, uz)) in ring.iter().enumerate() {
            let u = i as f32 / seg as f32;
            let px = center.x + ux * half.x * rad_scale;
            let pz = center.z + uz * half.z * rad_scale;
            let n = Vec3::new(
                ux * rad_scale / half.x.max(1e-5),
                ny_hint / r_y.max(1e-5),
                uz * rad_scale / half.z.max(1e-5),
            )
            .normalize_or_zero();
            let n = if n.length_squared() < 1e-6 {
                Vec3::Y
            } else {
                n
            };
            vertices.push(ProxyVertex {
                position: [px, y, pz],
                normal: n.to_array(),
                uv: [u, v],
                color,
            });
        }
    }

    let north_pole_idx = vertices.len() as u32;
    vertices.push(ProxyVertex {
        position: [center.x, max.y, center.z],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 1.0],
        color,
    });

    // South pole fan
    for i in 0..seg {
        let next = (i + 1) % seg;
        push_oriented_smooth_tri(
            indices,
            vertices,
            south_pole_idx,
            rings_start + i as u32,
            rings_start + next as u32,
        );
    }

    // Ring quads
    for r in 0..num_rings.saturating_sub(1) {
        let r0 = rings_start + (r * seg) as u32;
        let r1 = rings_start + ((r + 1) * seg) as u32;
        for i in 0..seg {
            let next = (i + 1) % seg;
            push_oriented_smooth_tri(indices, vertices, r0 + i as u32, r0 + next as u32, r1 + next as u32);
            push_oriented_smooth_tri(indices, vertices, r0 + i as u32, r1 + next as u32, r1 + i as u32);
        }
    }

    // North pole fan
    let last_ring = rings_start + ((num_rings - 1) * seg) as u32;
    for i in 0..seg {
        let next = (i + 1) % seg;
        push_oriented_smooth_tri(
            indices,
            vertices,
            north_pole_idx,
            last_ring + next as u32,
            last_ring + i as u32,
        );
    }
}

fn build_stair_ramp(
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    min: Vec3,
    max: Vec3,
    steps: u32,
    color: [f32; 4],
) {
    let n = steps.max(1);
    let extents = max - min;
    for i in 0..n {
        let t0 = i as f32 / n as f32;
        let t1 = (i + 1) as f32 / n as f32;
        let z0 = min.z + t0 * extents.z;
        let z1 = min.z + t1 * extents.z;
        let y1 = min.y + t1 * extents.y;
        push_axis_box(
            vertices,
            indices,
            Vec3::new(min.x, min.y, z0),
            Vec3::new(max.x, y1, z1),
            1.0,
            color,
        );
    }
}

fn build_archway(
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    min: Vec3,
    max: Vec3,
    thickness: f32,
    color: [f32; 4],
) {
    let extents = max - min;
    let tx = thickness.clamp((extents.x * 0.05).max(1e-4), (extents.x * 0.45).max(1e-4));
    let ty = thickness.clamp((extents.y * 0.05).max(1e-4), (extents.y * 0.45).max(1e-4));
    let lintel_y = max.y - ty;

    // Left pillar
    push_axis_box(
        vertices,
        indices,
        min,
        Vec3::new(min.x + tx, lintel_y, max.z),
        1.0,
        color,
    );
    // Right pillar
    push_axis_box(
        vertices,
        indices,
        Vec3::new(max.x - tx, min.y, min.z),
        Vec3::new(max.x, lintel_y, max.z),
        1.0,
        color,
    );
    // Top lintel
    push_axis_box(
        vertices,
        indices,
        Vec3::new(min.x, lintel_y, min.z),
        max,
        1.0,
        color,
    );
}

fn build_plane(
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    min: Vec3,
    max: Vec3,
    color: [f32; 4],
) {
    let extents = max - min;
    let (y_front, y_back) = if extents.y.abs() <= 1e-4 {
        let cy = (min.y + max.y) * 0.5;
        (cy, cy)
    } else {
        (min.y, max.y)
    };
    let p0 = Vec3::new(min.x, y_front, min.z);
    let p1 = Vec3::new(min.x, y_back, max.z);
    let p2 = Vec3::new(max.x, y_back, max.z);
    let p3 = Vec3::new(max.x, y_front, min.z);
    push_flat_quad(vertices, indices, p0, p1, p2, p3, Vec3::Y, 1.0, color);
}
