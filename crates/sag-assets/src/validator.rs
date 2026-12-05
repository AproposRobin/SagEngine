use std::collections::BTreeMap;
use std::path::Path;

use glam::{Mat3, Mat4, Vec3};
use serde::{Deserialize, Serialize};

use crate::cooker::CookedTexture;
use crate::error::AssetError;
use crate::mesh::{MeshData, ProxyVertex};
use crate::object_bundle::{AutoFitMode, SocketTransform};
use crate::slots::{Aabb, AssetSlot, AssetSource, PivotKind};

/// Severity classification for contract validation diagnostics.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IssueSeverity {
    Info,
    Warning,
    Error,
}

/// Single diagnostic produced by [`validate_override`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationIssue {
    pub severity: IssueSeverity,
    pub code: String,
    pub message: String,
}

/// Complete contract validation result for a resolved asset mesh against its [`AssetSlot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub slot_id: String,
    pub valid: bool,
    pub bounds_deviation_pct: f32,
    pub triangle_count: u32,
    pub missing_sockets: Vec<String>,
    pub issues: Vec<ValidationIssue>,
}

/// Imports a `.glb` or `.gltf` asset using `gltf::import`, extracting positions,
/// normals, UVs, vertex colors (falling back to `role_fallback_color`), triangle indices,
/// and named glTF scene nodes as attachment sockets.
pub fn load_glb_override(
    path: &Path,
    role_fallback_color: [f32; 4],
) -> Result<MeshData, AssetError> {
    let (document, buffers, _images) = gltf::import(path)?;

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut sockets = BTreeMap::new();
    let mut socket_transforms = BTreeMap::new();

    for scene in document.scenes() {
        for node in scene.nodes() {
            visit_gltf_node(
                &node,
                Mat4::IDENTITY,
                &buffers,
                role_fallback_color,
                &mut vertices,
                &mut indices,
                &mut sockets,
                &mut socket_transforms,
            );
        }
    }

    // Fallback for glTF files that define meshes outside a default scene graph.
    if vertices.is_empty() {
        for mesh in document.meshes() {
            extract_gltf_mesh(
                &mesh,
                Mat4::IDENTITY,
                &buffers,
                role_fallback_color,
                &mut vertices,
                &mut indices,
            );
        }
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err(AssetError::EmptyMesh(path.display().to_string()));
    }

    let bounds = Aabb::from_points(vertices.iter().map(|v| v.position));
    Ok(MeshData::with_socket_transforms(
        vertices,
        indices,
        bounds,
        sockets,
        socket_transforms,
        AssetSource::HumanOverride(path.to_path_buf()),
    ))
}

#[allow(clippy::too_many_arguments)]
fn visit_gltf_node(
    node: &gltf::Node<'_>,
    parent_xf: Mat4,
    buffers: &[gltf::buffer::Data],
    fallback_color: [f32; 4],
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
    sockets: &mut BTreeMap<String, [f32; 3]>,
    socket_transforms: &mut BTreeMap<String, SocketTransform>,
) {
    let local_xf = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world_xf = parent_xf * local_xf;

    if let Some(name) = node.name() {
        let sxf = SocketTransform::from_matrix(world_xf);
        sockets.insert(name.to_string(), sxf.translation.to_array());
        socket_transforms.insert(name.to_string(), sxf);
    }

    if let Some(mesh) = node.mesh() {
        extract_gltf_mesh(
            &mesh,
            world_xf,
            buffers,
            fallback_color,
            vertices,
            indices,
        );
    }

    for child in node.children() {
        visit_gltf_node(
            &child,
            world_xf,
            buffers,
            fallback_color,
            vertices,
            indices,
            sockets,
            socket_transforms,
        );
    }
}

fn extract_gltf_mesh(
    mesh: &gltf::Mesh<'_>,
    world_xf: Mat4,
    buffers: &[gltf::buffer::Data],
    fallback_color: [f32; 4],
    vertices: &mut Vec<ProxyVertex>,
    indices: &mut Vec<u32>,
) {
    let upper = Mat3::from_mat4(world_xf);
    let normal_mat = if upper.determinant().abs() > 1e-8 {
        upper.inverse().transpose()
    } else {
        Mat3::IDENTITY
    };

    for primitive in mesh.primitives() {
        let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(|d| &d[..]));
        let Some(pos_iter) = reader.read_positions() else {
            continue;
        };
        let raw_positions: Vec<[f32; 3]> = pos_iter.collect();
        if raw_positions.is_empty() {
            continue;
        }

        let raw_normals: Vec<[f32; 3]> = reader
            .read_normals()
            .map(|it| it.collect())
            .unwrap_or_default();
        let raw_uvs: Vec<[f32; 2]> = reader
            .read_tex_coords(0)
            .map(|tc| tc.into_f32().collect())
            .unwrap_or_default();
        let raw_colors: Vec<[f32; 4]> = reader
            .read_colors(0)
            .map(|c| c.into_rgba_f32().collect())
            .unwrap_or_default();

        let raw_indices: Vec<u32> = match reader.read_indices() {
            Some(idx_reader) => idx_reader.into_u32().collect(),
            None => (0..raw_positions.len() as u32).collect(),
        };

        let mut tri_indices = Vec::new();
        match primitive.mode() {
            gltf::mesh::Mode::Triangles => {
                for chunk in raw_indices.as_chunks::<3>().0 {
                    tri_indices.extend_from_slice(chunk);
                }
            }
            gltf::mesh::Mode::TriangleStrip => {
                for i in 0..raw_indices.len().saturating_sub(2) {
                    let (a, b, c) = (raw_indices[i], raw_indices[i + 1], raw_indices[i + 2]);
                    if i % 2 == 0 {
                        tri_indices.extend_from_slice(&[a, b, c]);
                    } else {
                        tri_indices.extend_from_slice(&[a, c, b]);
                    }
                }
            }
            gltf::mesh::Mode::TriangleFan => {
                for i in 1..raw_indices.len().saturating_sub(1) {
                    tri_indices.extend_from_slice(&[
                        raw_indices[0],
                        raw_indices[i],
                        raw_indices[i + 1],
                    ]);
                }
            }
            _ => continue,
        }

        if tri_indices.is_empty() {
            continue;
        }

        let base_vertex = vertices.len() as u32;
        let has_normals = raw_normals.len() == raw_positions.len();

        for (i, pos) in raw_positions.iter().enumerate() {
            let world_pos = world_xf.transform_point3(Vec3::from(*pos));
            let world_norm = if has_normals {
                (normal_mat * Vec3::from(raw_normals[i])).normalize_or_zero()
            } else {
                Vec3::Y
            };
            let uv = raw_uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            let color = raw_colors.get(i).copied().unwrap_or(fallback_color);

            vertices.push(ProxyVertex {
                position: world_pos.to_array(),
                normal: world_norm.to_array(),
                uv,
                color,
            });
        }

        // Compute flat face normals if the glTF primitive omitted vertex normals.
        if !has_normals {
            let mut accum = vec![Vec3::ZERO; raw_positions.len()];
            for tri in tri_indices.as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 < raw_positions.len()
                    && i1 < raw_positions.len()
                    && i2 < raw_positions.len()
                {
                    let p0 = Vec3::from(vertices[base_vertex as usize + i0].position);
                    let p1 = Vec3::from(vertices[base_vertex as usize + i1].position);
                    let p2 = Vec3::from(vertices[base_vertex as usize + i2].position);
                    let fn_vec = (p1 - p0).cross(p2 - p0);
                    accum[i0] += fn_vec;
                    accum[i1] += fn_vec;
                    accum[i2] += fn_vec;
                }
            }
            for (i, acc) in accum.into_iter().enumerate() {
                let n = acc.normalize_or_zero();
                vertices[base_vertex as usize + i].normal = if n.length_squared() > 1e-8 {
                    n.to_array()
                } else {
                    [0.0, 1.0, 0.0]
                };
            }
        }

        for idx in tri_indices {
            if (idx as usize) < raw_positions.len() {
                indices.push(base_vertex + idx);
            }
        }
    }
}

/// Validates an override mesh against an [`AssetSlot`] contract.
/// Checks:
/// - Bounds extent deviation (`> 15%` triggers a warning)
/// - Pivot alignment (`BottomCenter` vs `Center`)
/// - Missing required [`crate::slots::SocketDef`] entries
/// - Triangle budget (`max_triangles_pc` warning, `max_triangles_mobile` info)
pub fn validate_override(slot: &AssetSlot, mesh: &MeshData) -> ValidationReport {
    validate_override_for_slot("", slot, mesh)
}

/// Validates an override mesh against an [`AssetSlot`] contract with an explicit `slot_id`.
pub fn validate_override_for_slot(
    slot_id: &str,
    slot: &AssetSlot,
    mesh: &MeshData,
) -> ValidationReport {
    let mut issues = Vec::new();
    let mut valid = true;

    let slot_ext = slot.bounds_local.extents();
    let mesh_ext = mesh.bounds.extents();

    let mut max_dev_pct: f32 = 0.0;
    for i in 0..3 {
        let dev = if slot_ext[i].abs() > 1e-5 {
            ((mesh_ext[i] - slot_ext[i]).abs() / slot_ext[i].abs()) * 100.0
        } else if mesh_ext[i].abs() > 1e-5 {
            100.0
        } else {
            0.0
        };
        if dev > max_dev_pct {
            max_dev_pct = dev;
        }
    }

    if max_dev_pct > 15.0 {
        valid = false;
        issues.push(ValidationIssue {
            severity: IssueSeverity::Warning,
            code: "BOUNDS_DEVIATION".to_string(),
            message: format!(
                "mesh bounds diverge by {max_dev_pct:.1}% from slot bounds_local (limit 15.0%)"
            ),
        });
    }

    // Pivot alignment check
    let slot_anchor = pivot_anchor(&slot.bounds_local, slot.pivot);
    let mesh_anchor = pivot_anchor(&mesh.bounds, slot.pivot);
    let anchor_delta = Vec3::from(mesh_anchor) - Vec3::from(slot_anchor);
    let ref_scale = Vec3::from(slot_ext).max_element().max(0.1);
    let anchor_dev_pct = (anchor_delta.length() / ref_scale) * 100.0;
    if anchor_dev_pct > 15.0 {
        valid = false;
        issues.push(ValidationIssue {
            severity: IssueSeverity::Warning,
            code: "PIVOT_MISMATCH".to_string(),
            message: format!(
                "mesh pivot {:?} is offset by {:.3}m ({anchor_dev_pct:.1}% of slot extent)",
                slot.pivot,
                anchor_delta.length()
            ),
        });
    }

    // Required sockets check
    let mut missing_sockets = Vec::new();
    for socket in &slot.sockets {
        if !mesh.sockets.contains_key(&socket.name) {
            missing_sockets.push(socket.name.clone());
        }
    }
    if !missing_sockets.is_empty() {
        valid = false;
        issues.push(ValidationIssue {
            severity: IssueSeverity::Warning,
            code: "MISSING_SOCKETS".to_string(),
            message: format!(
                "missing required glTF socket nodes: {}",
                missing_sockets.join(", ")
            ),
        });
    }

    // Triangle budget check
    let triangle_count = mesh.triangle_count();
    if triangle_count > slot.budgets.max_triangles_pc {
        valid = false;
        issues.push(ValidationIssue {
            severity: IssueSeverity::Warning,
            code: "TRIANGLE_BUDGET_EXCEEDED".to_string(),
            message: format!(
                "triangle count {triangle_count} exceeds PC budget {}",
                slot.budgets.max_triangles_pc
            ),
        });
    } else if triangle_count > slot.budgets.max_triangles_mobile {
        issues.push(ValidationIssue {
            severity: IssueSeverity::Info,
            code: "MOBILE_TRIANGLE_BUDGET".to_string(),
            message: format!(
                "triangle count {triangle_count} exceeds mobile budget {} (PC budget {} OK)",
                slot.budgets.max_triangles_mobile, slot.budgets.max_triangles_pc
            ),
        });
    }

    ValidationReport {
        slot_id: slot_id.to_string(),
        valid,
        bounds_deviation_pct: max_dev_pct,
        triangle_count,
        missing_sockets,
        issues,
    }
}

/// Scales and translates `mesh` (and its socket positions) so its bounding box
/// and pivot align precisely with `slot.bounds_local` and `slot.pivot`.
pub fn auto_fit_mesh_to_slot(slot: &AssetSlot, mesh: &mut MeshData) {
    if mesh.vertices.is_empty() {
        return;
    }

    mesh.recompute_bounds();
    let mesh_ext = Vec3::from(mesh.bounds.extents());
    let slot_ext = Vec3::from(slot.bounds_local.extents());

    let scale = Vec3::new(
        if mesh_ext.x.abs() > 1e-6 {
            slot_ext.x / mesh_ext.x
        } else {
            1.0
        },
        if mesh_ext.y.abs() > 1e-6 {
            slot_ext.y / mesh_ext.y
        } else {
            1.0
        },
        if mesh_ext.z.abs() > 1e-6 {
            slot_ext.z / mesh_ext.z
        } else {
            1.0
        },
    );

    let mesh_anchor = Vec3::from(pivot_anchor(&mesh.bounds, slot.pivot));
    let target_anchor = Vec3::from(pivot_anchor(&slot.bounds_local, slot.pivot));

    let inv_scale = Vec3::new(
        if scale.x.abs() > 1e-6 {
            1.0 / scale.x
        } else {
            1.0
        },
        if scale.y.abs() > 1e-6 {
            1.0 / scale.y
        } else {
            1.0
        },
        if scale.z.abs() > 1e-6 {
            1.0 / scale.z
        } else {
            1.0
        },
    );

    for v in &mut mesh.vertices {
        let p = Vec3::from(v.position);
        v.position = (target_anchor + (p - mesh_anchor) * scale).to_array();
        let n = (Vec3::from(v.normal) * inv_scale).normalize_or_zero();
        if n.length_squared() > 1e-8 {
            v.normal = n.to_array();
        }
    }

    for pos in mesh.sockets.values_mut() {
        let s = Vec3::from(*pos);
        *pos = (target_anchor + (s - mesh_anchor) * scale).to_array();
    }
    for sxf in mesh.socket_transforms.values_mut() {
        sxf.translation = target_anchor + (sxf.translation - mesh_anchor) * scale;
    }

    mesh.recompute_bounds();
}

/// Aspect-preserving uniform Auto-Fit (`TDD-005` §3 & `OQ-15` default!).
///
/// Scales `mesh` uniformly by `min_axis(slot_ext / mesh_ext)` so characters and props
/// never squash non-uniformly when aspect ratios differ from the greybox proxy.
pub fn auto_fit_mesh_uniform(slot: &AssetSlot, mesh: &mut MeshData) {
    if mesh.vertices.is_empty() {
        return;
    }
    mesh.recompute_bounds();
    let mesh_ext = Vec3::from(mesh.bounds.extents());
    let slot_ext = Vec3::from(slot.bounds_local.extents());

    let mut uniform_factor = f32::MAX;
    for i in 0..3 {
        if mesh_ext[i].abs() > 1e-6 && slot_ext[i].abs() > 1e-6 {
            uniform_factor = uniform_factor.min(slot_ext[i] / mesh_ext[i]);
        }
    }
    if !uniform_factor.is_finite() || uniform_factor == f32::MAX || uniform_factor <= 0.0 {
        uniform_factor = 1.0;
    }
    let scale = Vec3::splat(uniform_factor);
    let mesh_anchor = Vec3::from(pivot_anchor(&mesh.bounds, slot.pivot));
    let target_anchor = Vec3::from(pivot_anchor(&slot.bounds_local, slot.pivot));

    for v in &mut mesh.vertices {
        let p = Vec3::from(v.position);
        v.position = (target_anchor + (p - mesh_anchor) * scale).to_array();
    }
    for pos in mesh.sockets.values_mut() {
        let s = Vec3::from(*pos);
        *pos = (target_anchor + (s - mesh_anchor) * scale).to_array();
    }
    for sxf in mesh.socket_transforms.values_mut() {
        sxf.translation = target_anchor + (sxf.translation - mesh_anchor) * scale;
    }
    mesh.recompute_bounds();
}

/// Applies Auto-Fit according to `mode` (`UniformPreserveAspect` vs `StretchExactBox`).
pub fn auto_fit_mesh_with_mode(slot: &AssetSlot, mesh: &mut MeshData, mode: AutoFitMode) {
    match mode {
        AutoFitMode::UniformPreserveAspect => auto_fit_mesh_uniform(slot, mesh),
        AutoFitMode::StretchExactBox => auto_fit_mesh_to_slot(slot, mesh),
    }
}

/// Appends texture resolution budget checks (`max_tex_dim`) onto a [`ValidationReport`].
pub fn validate_textures_for_slot(
    max_tex_dim: u32,
    textures: &BTreeMap<String, CookedTexture>,
    report: &mut ValidationReport,
) {
    for (tex_name, tex) in textures {
        if tex.exceeds_budget(max_tex_dim) {
            report.valid = false;
            report.issues.push(ValidationIssue {
                severity: IssueSeverity::Warning,
                code: "TEX_DIM_BUDGET_EXCEEDED".to_string(),
                message: format!(
                    "texture '{tex_name}' ({}x{}) exceeds max_tex_dim budget {max_tex_dim}",
                    tex.width, tex.height
                ),
            });
        }
    }
}

fn pivot_anchor(bounds: &Aabb, pivot: PivotKind) -> [f32; 3] {
    let center = bounds.center();
    match pivot {
        PivotKind::BottomCenter => [center[0], bounds.min[1], center[2]],
        PivotKind::Center => center,
    }
}
