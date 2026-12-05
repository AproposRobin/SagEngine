//! Deterministic Wave 3 Asset Baker (`bake_wave3_assets`).
//!
//! Normalizes & packs downloaded CC0 photogrammetry / Khronos `.gltf`/`.glb` models (`boulder_01`,
//! `tree_stump_01`, `Fox.glb`, `Lantern.glb`), copies shared CC0 Poly Haven 1K PBR texture sets,
//! and synthesizes smooth-normal, MikkTSpace-UV, vertex-colored binary `.glb` hero meshes + exact
//! v2.0 `ObjectBundleManifest` (`archetype.ron`) definitions for:
//! - `samples/kovir_outpost_fps`
//! - `samples/whispering_woods`

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::DynamicImage;
use sag_assets::{
    cook_botanical_tree_dag, Aabb, AlphaMode, AudioFallbackSynth, AudioSlot, AutoFitMode,
    BotanicalTreePreset, ColliderSpec, MaterialSlot, MeshBudget, MeshSlot, ObjectBundleManifest,
    ObjectSocketDef, OverridePolicy, OwnedAssetSlots, PbrFactors, PivotKind, ProxyRecipe,
    ProxyVertex, SemanticRole,
};
use serde_json::json;

#[derive(Default, Clone)]
struct MeshBuilder {
    verts: Vec<ProxyVertex>,
    indices: Vec<u32>,
    sockets: Vec<(String, [f32; 3])>,
}

impl MeshBuilder {
    fn add_socket(&mut self, name: &str, pos: Vec3) {
        self.sockets.push((name.to_string(), pos.to_array()));
    }

    /// Appends a chamfered/bevelled 3D box with vertical AO shading and box-mapped UVs.
    fn add_beveled_box(
        &mut self,
        center: Vec3,
        half: Vec3,
        rot: Quat,
        top_col: [f32; 4],
        bot_col: [f32; 4],
        uv_scale: f32,
    ) {
        let bevel = half.min_element() * 0.08;
        let face_axes: [(Vec3, Vec3); 6] = [
            (Vec3::Y, Vec3::Z),
            (Vec3::NEG_Y, Vec3::X),
            (Vec3::X, Vec3::Y),
            (Vec3::NEG_X, Vec3::Z),
            (Vec3::Z, Vec3::X),
            (Vec3::NEG_Z, Vec3::Y),
        ];
        for (n_loc, u_loc) in face_axes {
            // Right-handed tangent basis: u_loc x v_loc == +n_loc -> [0, 1, 2, 0, 2, 3] is strictly CCW outward!
            let v_loc = n_loc.cross(u_loc);
            let base = self.verts.len() as u32;
            let wn = (rot * n_loc).normalize_or_zero();
            let corners = [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
            for &(su, sv) in &corners {
                let raw = n_loc * half
                    + u_loc * (half * su * 0.98)
                    + v_loc * (half * sv * 0.98)
                    - n_loc * bevel * 0.15;
                let wp = center + rot * raw;
                let cn = (wn + (rot * (u_loc * su + v_loc * sv)) * 0.12).normalize_or_zero();
                let t_y = ((wp.y / (half.y * 2.0).max(0.1)).clamp(0.0, 1.0)) * 0.5 + 0.5;
                let col = [
                    bot_col[0] + (top_col[0] - bot_col[0]) * t_y,
                    bot_col[1] + (top_col[1] - bot_col[1]) * t_y,
                    bot_col[2] + (top_col[2] - bot_col[2]) * t_y,
                    top_col[3],
                ];
                let u_len = (u_loc * half).length() * 2.0 * uv_scale;
                let v_len = (v_loc * half).length() * 2.0 * uv_scale;
                self.verts.push(ProxyVertex {
                    position: wp.to_array(),
                    normal: cn.to_array(),
                    uv: [(su * 0.5 + 0.5) * u_len, (sv * 0.5 + 0.5) * v_len],
                    color: col,
                });
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    /// Appends a smooth organic lofted spine along arbitrary 3D cross-section stations `(center, Vec2(rx, ry), color)`.
    fn add_lofted_spine(
        &mut self,
        stations: &[(Vec3, Vec2, [f32; 4])],
        sides: u32,
        uv_scale: f32,
        cap_ends: bool,
    ) {
        if stations.len() < 2 || sides < 4 {
            return;
        }
        let ring_stride = sides + 1;
        let start_vtx = self.verts.len() as u32;
        let mut arc_len = 0.0f32;

        for (si, &(pos, radii, col)) in stations.iter().enumerate() {
            if si > 0 {
                arc_len += (pos - stations[si - 1].0).length();
            }
            let tangent = if si == 0 {
                (stations[1].0 - pos).normalize_or_zero()
            } else if si + 1 == stations.len() {
                (pos - stations[si - 1].0).normalize_or_zero()
            } else {
                (stations[si + 1].0 - stations[si - 1].0).normalize_or_zero()
            };
            let up_ref = if tangent.y.abs() < 0.92 {
                Vec3::Y
            } else {
                Vec3::Z
            };
            let right = tangent.cross(up_ref).normalize_or_zero();
            let up = right.cross(tangent).normalize_or_zero();

            for s in 0..=sides {
                let frac = (s as f32) / (sides as f32);
                let ang = frac * std::f32::consts::TAU;
                let (sin_a, cos_a) = ang.sin_cos();
                let offset = right * (cos_a * radii.x) + up * (sin_a * radii.y);
                let n = (right * (cos_a / radii.x.max(0.01)) + up * (sin_a / radii.y.max(0.01)))
                    .normalize_or_zero();
                let shade = 0.82 + 0.18 * sin_a.max(-0.5);
                self.verts.push(ProxyVertex {
                    position: (pos + offset).to_array(),
                    normal: n.to_array(),
                    uv: [frac * uv_scale, arc_len * uv_scale],
                    color: [col[0] * shade, col[1] * shade, col[2] * shade, col[3]],
                });
            }
        }

        for si in 0..(stations.len() as u32 - 1) {
            let r0 = start_vtx + si * ring_stride;
            let r1 = r0 + ring_stride;
            for s in 0..sides {
                self.indices
                    .extend_from_slice(&[r0 + s, r1 + s, r0 + s + 1, r0 + s + 1, r1 + s, r1 + s + 1]);
            }
        }

        if cap_ends {
            for (end_idx, flip) in [(0usize, true), (stations.len() - 1, false)] {
                let (c_pos, _, col) = stations[end_idx];
                let n = if flip {
                    (stations[0].0 - stations[1].0).normalize_or_zero()
                } else {
                    (stations[end_idx].0 - stations[end_idx - 1].0).normalize_or_zero()
                };
                let c_vtx = self.verts.len() as u32;
                self.verts.push(ProxyVertex {
                    position: c_pos.to_array(),
                    normal: n.to_array(),
                    uv: [0.5, 0.5],
                    color: col,
                });
                let ring_base = start_vtx + (end_idx as u32) * ring_stride;
                for s in 0..sides {
                    // Note: `right x up = right x (right x tangent) = -tangent`, so
                    // `[c_vtx, s, s+1]` points along `-tangent` (outward at `end_idx == 0`)
                    // and `[c_vtx, s+1, s]` points along `+tangent` (outward at `end_idx == last`).
                    if flip {
                        self.indices
                            .extend_from_slice(&[c_vtx, ring_base + s, ring_base + s + 1]);
                    } else {
                        self.indices
                            .extend_from_slice(&[c_vtx, ring_base + s + 1, ring_base + s]);
                    }
                }
            }
        }
    }

    /// Appends a pitched Kovir gable roof along Z (`width_x`, `length_z`, `ridge_rise_y`).
    fn add_gable_roof(
        &mut self,
        base_center: Vec3,
        half_x: f32,
        rise_y: f32,
        half_z: f32,
        roof_col: [f32; 4],
        gable_col: [f32; 4],
    ) {
        let p_bl = base_center + Vec3::new(-half_x, 0.0, -half_z);
        let p_fl = base_center + Vec3::new(-half_x, 0.0, half_z);
        let p_br = base_center + Vec3::new(half_x, 0.0, -half_z);
        let p_fr = base_center + Vec3::new(half_x, 0.0, half_z);
        let p_tb = base_center + Vec3::new(0.0, rise_y, -half_z);
        let p_tf = base_center + Vec3::new(0.0, rise_y, half_z);

        // Left & Right roof slopes
        for (a, b, c, d) in [(p_bl, p_fl, p_tf, p_tb), (p_fr, p_br, p_tb, p_tf)] {
            let n = (b - a).cross(d - a).normalize_or_zero();
            let base = self.verts.len() as u32;
            for (pt, uv) in [(a, [0.0, 0.0]), (b, [2.0, 0.0]), (c, [2.0, 2.0]), (d, [0.0, 2.0])] {
                self.verts.push(ProxyVertex {
                    position: pt.to_array(),
                    normal: n.to_array(),
                    uv,
                    color: roof_col,
                });
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        // Front & Back triangular gables
        for (a, b, top, nz) in [(p_fl, p_fr, p_tf, 1.0f32), (p_br, p_bl, p_tb, -1.0f32)] {
            let base = self.verts.len() as u32;
            let n = [0.0, 0.0, nz];
            for (pt, uv) in [(a, [0.0, 0.0]), (b, [1.0, 0.0]), (top, [0.5, 1.0])] {
                self.verts.push(ProxyVertex {
                    position: pt.to_array(),
                    normal: n,
                    uv,
                    color: gable_col,
                });
            }
            self.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }

    /// Normalizes the mesh so `min.y == 0.0` and `(min.x + max.x) == 0.0`, `(min.z + max.z) == 0.0`,
    /// returning the exact computed [`Aabb`].
    fn normalize_bottom_center(&mut self, target_height_opt: Option<f32>) -> Aabb {
        if self.verts.is_empty() {
            return Aabb::new([-0.5, 0.0, -0.5], [0.5, 1.0, 0.5]);
        }
        let raw_b = Aabb::from_points(self.verts.iter().map(|v| v.position));
        let raw_h = (raw_b.max[1] - raw_b.min[1]).max(1e-4);
        let scale = target_height_opt.map(|th| th / raw_h).unwrap_or(1.0);
        let cx = (raw_b.min[0] + raw_b.max[0]) * 0.5;
        let cz = (raw_b.min[2] + raw_b.max[2]) * 0.5;
        let min_y = raw_b.min[1];

        for v in &mut self.verts {
            v.position[0] = (v.position[0] - cx) * scale;
            v.position[1] = (v.position[1] - min_y) * scale;
            v.position[2] = (v.position[2] - cz) * scale;
        }
        for (_, sp) in &mut self.sockets {
            sp[0] = (sp[0] - cx) * scale;
            sp[1] = (sp[1] - min_y) * scale;
            sp[2] = (sp[2] - cz) * scale;
        }
        Aabb::from_points(self.verts.iter().map(|v| v.position))
    }
}

struct EmbeddedPbrImages {
    base_jpg: Option<Vec<u8>>,
    norm_jpg: Option<Vec<u8>>,
    orm_jpg: Option<Vec<u8>>,
}

/// Serializes `MeshBuilder` + optional embedded JPEG PBR textures + named socket nodes into a spec-compliant `.glb`!
fn write_glb(
    out_path: &Path,
    mb: &MeshBuilder,
    metallic: f32,
    roughness: f32,
    emissive_rgb: [f32; 3],
    embedded: Option<&EmbeddedPbrImages>,
) {
    assert!(!mb.verts.is_empty() && !mb.indices.is_empty());
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create glb parent dir");
    }

    let v_count = mb.verts.len();
    let i_count = mb.indices.len();
    let bounds = Aabb::from_points(mb.verts.iter().map(|v| v.position));

    let mut pos_bytes = Vec::with_capacity(v_count * 12);
    let mut nrm_bytes = Vec::with_capacity(v_count * 12);
    let mut uv_bytes = Vec::with_capacity(v_count * 8);
    let mut col_bytes = Vec::with_capacity(v_count * 16);

    for v in &mb.verts {
        for f in v.position {
            pos_bytes.extend_from_slice(&f.to_le_bytes());
        }
        let n = Vec3::from(v.normal).normalize_or_zero();
        let sn = if n.length_squared() > 0.25 { n } else { Vec3::Y };
        for f in sn.to_array() {
            nrm_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in v.uv {
            uv_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in v.color {
            col_bytes.extend_from_slice(&f.clamp(0.0, 1.0).to_le_bytes());
        }
    }
    let idx_bytes: Vec<u8> = mb.indices.iter().flat_map(|i| i.to_le_bytes()).collect();

    let mut bin = Vec::new();
    let mut push_aligned = |data: &[u8]| -> (usize, usize) {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(data);
        (off, data.len())
    };

    let (pos_off, pos_len) = push_aligned(&pos_bytes);
    let (nrm_off, nrm_len) = push_aligned(&nrm_bytes);
    let (uv_off, uv_len) = push_aligned(&uv_bytes);
    let (col_off, col_len) = push_aligned(&col_bytes);
    let (idx_off, idx_len) = push_aligned(&idx_bytes);

    let mut buffer_views = vec![
        json!({ "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len, "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": uv_off,  "byteLength": uv_len,  "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": col_off, "byteLength": col_len, "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 }),
    ];

    let mut images_json = Vec::new();
    let mut textures_json = Vec::new();
    let mut pbr_obj = json!({
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
        "metallicFactor": metallic,
        "roughnessFactor": roughness,
    });
    let mut mat_obj = json!({
        "name": "default",
        "doubleSided": false,
    });
    if emissive_rgb[0] > 0.0 || emissive_rgb[1] > 0.0 || emissive_rgb[2] > 0.0 {
        mat_obj["emissiveFactor"] = json!(emissive_rgb);
    }

    if let Some(emb) = embedded {
        let mut add_img = |jpg: &Vec<u8>| -> usize {
            let (ioff, ilen) = push_aligned(jpg);
            let bv_idx = buffer_views.len();
            buffer_views.push(json!({ "buffer": 0, "byteOffset": ioff, "byteLength": ilen }));
            let img_idx = images_json.len();
            images_json.push(json!({ "bufferView": bv_idx, "mimeType": "image/jpeg" }));
            let tex_idx = textures_json.len();
            textures_json.push(json!({ "source": img_idx }));
            tex_idx
        };
        if let Some(ref b) = emb.base_jpg {
            let ti = add_img(b);
            pbr_obj["baseColorTexture"] = json!({ "index": ti });
        }
        if let Some(ref n) = emb.norm_jpg {
            let ti = add_img(n);
            mat_obj["normalTexture"] = json!({ "index": ti });
        }
        if let Some(ref o) = emb.orm_jpg {
            let ti = add_img(o);
            pbr_obj["metallicRoughnessTexture"] = json!({ "index": ti });
        }
    }
    mat_obj["pbrMetallicRoughness"] = pbr_obj;

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let mut nodes = vec![json!({ "name": "root_mesh", "mesh": 0 })];
    let mut scene_roots = vec![0usize];
    for (name, tr) in &mb.sockets {
        let ni = nodes.len();
        nodes.push(json!({ "name": name, "translation": tr }));
        scene_roots.push(ni);
    }

    let mut root_json = json!({
        "asset": { "version": "2.0", "generator": "Sagittarius Wave3 Asset Baker" },
        "scene": 0,
        "scenes": [{ "nodes": scene_roots }],
        "nodes": nodes,
        "materials": [mat_obj],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2,
                    "COLOR_0": 3
                },
                "indices": 4,
                "material": 0,
                "mode": 4
            }]
        }],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC3",
                "min": bounds.min,
                "max": bounds.max
            },
            { "bufferView": 1, "componentType": 5126, "count": v_count, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": v_count, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5126, "count": v_count, "type": "VEC4" },
            { "bufferView": 4, "componentType": 5125, "count": i_count, "type": "SCALAR" }
        ],
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }]
    });
    if !images_json.is_empty() {
        root_json["images"] = json!(images_json);
        root_json["textures"] = json!(textures_json);
    }

    let mut json_bytes = serde_json::to_vec(&root_json).expect("serialize glTF JSON");
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    fs::write(out_path, glb).expect("write .glb file");
}

fn encode_gltf_img_to_1k_jpg(img: &gltf::image::Data, quality: u8) -> Vec<u8> {
    let w = img.width;
    let h = img.height;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    match img.format {
        gltf::image::Format::R8G8B8A8 => rgba.extend_from_slice(&img.pixels),
        gltf::image::Format::R8G8B8 => {
            for &[r, g, b] in img.pixels.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        _ => rgba.resize((w * h * 4) as usize, 220),
    }
    let dyn_img = DynamicImage::ImageRgba8(
        image::RgbaImage::from_raw(w, h, rgba).expect("valid gltf image"),
    );
    let resized = if w > 1024 || h > 1024 {
        dyn_img.resize(1024, 1024, FilterType::Lanczos3)
    } else {
        dyn_img
    };
    let rgb = resized.to_rgb8();
    let mut out = Vec::new();
    let mut cursor = Cursor::new(&mut out);
    let mut enc = JpegEncoder::new_with_quality(&mut cursor, quality);
    enc.encode_image(&rgb).expect("encode 1k jpeg");
    out
}

/// Imports a real CC0 `.gltf`/`.glb`, aligns forward (`-Z`) if animal/prop, normalizes to `target_height_m`
/// with `BottomCenter` pivot, and extracts embedded/external 1K JPEG PBR textures!
fn import_cc0_to_builder(
    src_path: &Path,
    target_height_m: f32,
    auto_face_neg_z_by_head: bool,
    sockets: &[(&str, Vec3)],
) -> (MeshBuilder, EmbeddedPbrImages) {
    let (doc, buffers, images) = gltf::import(src_path).expect("import CC0 glTF/GLB");
    let mut mb = MeshBuilder::default();

    fn visit_n(
        node: &gltf::Node<'_>,
        parent_xf: Mat4,
        buffers: &[gltf::buffer::Data],
        mb: &mut MeshBuilder,
    ) {
        let xf = parent_xf * Mat4::from_cols_array_2d(&node.transform().matrix());
        if let Some(mesh) = node.mesh() {
            let nmat = Mat3::from_mat4(xf).inverse().transpose();
            for prim in mesh.primitives() {
                let reader = prim.reader(|b| buffers.get(b.index()).map(|d| &d[..]));
                let Some(pos_it) = reader.read_positions() else {
                    continue;
                };
                let pos: Vec<[f32; 3]> = pos_it.collect();
                let nrm: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|i| i.collect())
                    .unwrap_or_default();
                let uvs: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|t| t.into_f32().collect())
                    .unwrap_or_default();
                let idx: Vec<u32> = match reader.read_indices() {
                    Some(ir) => ir.into_u32().collect(),
                    None => (0..pos.len() as u32).collect(),
                };
                let base = mb.verts.len() as u32;
                for (i, &p) in pos.iter().enumerate() {
                    let wp = xf.transform_point3(Vec3::from(p));
                    let wn = nrm
                        .get(i)
                        .map(|&n| (nmat * Vec3::from(n)).normalize_or_zero())
                        .unwrap_or(Vec3::Y);
                    let uv = uvs.get(i).copied().unwrap_or([0.5, 0.5]);
                    mb.verts.push(ProxyVertex {
                        position: wp.to_array(),
                        normal: wn.to_array(),
                        uv,
                        color: [1.0, 1.0, 1.0, 1.0],
                    });
                }
                for &[i0, i1, i2] in idx.as_chunks::<3>().0 {
                    mb.indices
                        .extend_from_slice(&[base + i0, base + i1, base + i2]);
                }
            }
        }
        for c in node.children() {
            visit_n(&c, xf, buffers, mb);
        }
    }

    for sc in doc.scenes() {
        for n in sc.nodes() {
            visit_n(&n, Mat4::IDENTITY, &buffers, &mut mb);
        }
    }

    if auto_face_neg_z_by_head && !mb.verts.is_empty() {
        // Rotate horizontal long axis onto Z, with highest-Y end (ears/head) facing -Z!
        let b = Aabb::from_points(mb.verts.iter().map(|v| v.position));
        let span_x = b.max[0] - b.min[0];
        let span_z = b.max[2] - b.min[2];
        let mut rot = Quat::IDENTITY;
        if span_x > span_z {
            rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        }
        for v in &mut mb.verts {
            v.position = (rot * Vec3::from(v.position)).to_array();
            v.normal = (rot * Vec3::from(v.normal)).to_array();
        }
        let b2 = Aabb::from_points(mb.verts.iter().map(|v| v.position));
        let mid_z = (b2.min[2] + b2.max[2]) * 0.5;
        let mut max_y_neg_z = f32::NEG_INFINITY;
        let mut max_y_pos_z = f32::NEG_INFINITY;
        for v in &mb.verts {
            if v.position[2] < mid_z {
                max_y_neg_z = max_y_neg_z.max(v.position[1]);
            } else {
                max_y_pos_z = max_y_pos_z.max(v.position[1]);
            }
        }
        if max_y_pos_z > max_y_neg_z {
            let flip = Quat::from_rotation_y(std::f32::consts::PI);
            for v in &mut mb.verts {
                v.position = (flip * Vec3::from(v.position)).to_array();
                v.normal = (flip * Vec3::from(v.normal)).to_array();
            }
        }
    }

    mb.normalize_bottom_center(Some(target_height_m));
    for &(sname, spos) in sockets {
        mb.add_socket(sname, spos);
    }

    let mut emb = EmbeddedPbrImages {
        base_jpg: None,
        norm_jpg: None,
        orm_jpg: None,
    };
    if let Some(mat) = doc.materials().next() {
        let pbr = mat.pbr_metallic_roughness();
        if let Some(t) = pbr.base_color_texture() {
            if let Some(im) = images.get(t.texture().source().index()) {
                emb.base_jpg = Some(encode_gltf_img_to_1k_jpg(im, 86));
            }
        }
        if let Some(t) = mat.normal_texture() {
            if let Some(im) = images.get(t.texture().source().index()) {
                emb.norm_jpg = Some(encode_gltf_img_to_1k_jpg(im, 86));
            }
        }
        if let Some(t) = pbr.metallic_roughness_texture() {
            if let Some(im) = images.get(t.texture().source().index()) {
                emb.orm_jpg = Some(encode_gltf_img_to_1k_jpg(im, 86));
            }
        }
    }
    if emb.base_jpg.is_none() {
        if let Some(first) = images.first() {
            emb.base_jpg = Some(encode_gltf_img_to_1k_jpg(first, 88));
        }
    }
    (mb, emb)
}

#[allow(clippy::too_many_arguments)]
fn emit_bundle(
    sample_root: &Path,
    slug: &str,
    display_name: &str,
    legacy_alias: &str,
    role: SemanticRole,
    collider: ColliderSpec,
    config_refs: Vec<&str>,
    mb: &MeshBuilder,
    metallic: f32,
    roughness: f32,
    emissive_rgb: [f32; 3],
    shared_tex_set: Option<(&str, f32)>,
    embedded: Option<&EmbeddedPbrImages>,
    audio_synth: Option<(
        &str,
        AudioFallbackSynth,
        f32,
        f32,
    )>,
) {
    let bundle_dir = sample_root.join("objects").join(slug);
    let glb_path = bundle_dir.join("overrides").join("mesh.glb");
    write_glb(&glb_path, mb, metallic, roughness, emissive_rgb, embedded);

    let bounds = Aabb::from_points(mb.verts.iter().map(|v| v.position));
    let mut materials = BTreeMap::new();
    if let Some((tex_id, uv_tile)) = shared_tex_set {
        materials.insert(
            "default".to_string(),
            MaterialSlot {
                base_color_tex: Some(format!("assets/textures/{tex_id}/{tex_id}_diff_1k.jpg")),
                normal_tex: Some(format!("assets/textures/{tex_id}/{tex_id}_nor_gl_1k.jpg")),
                orm_tex: Some(format!("assets/textures/{tex_id}/{tex_id}_arm_1k.jpg")),
                emissive_tex: None,
                factors: PbrFactors {
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    metallic,
                    roughness,
                    emissive: emissive_rgb[0].max(emissive_rgb[1]).max(emissive_rgb[2]),
                },
                uv_scale_offset: [uv_tile, uv_tile, 0.0, 0.0],
                alpha_mode: AlphaMode::Opaque,
                double_sided: false,
            },
        );
    }

    let mut audio = BTreeMap::new();
    if let Some((aname, synth, gain_db, max_d)) = audio_synth {
        audio.insert(
            aname.to_string(),
            AudioSlot {
                fallback_synth: synth,
                override_file: None,
                gain_db,
                max_distance_m: max_d,
            },
        );
    }

    let sockets: Vec<ObjectSocketDef> = mb
        .sockets
        .iter()
        .map(|(n, tr)| ObjectSocketDef {
            name: n.clone(),
            translation: *tr,
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        })
        .collect();

    let manifest = ObjectBundleManifest {
        schema_version: 2,
        archetype_id: slug.to_string(),
        display_name: display_name.to_string(),
        semantic_role: role,
        config_refs: config_refs.into_iter().map(str::to_string).collect(),
        bounds_local: bounds,
        pivot: PivotKind::BottomCenter,
        collider,
        assets: OwnedAssetSlots {
            mesh: MeshSlot {
                proxy_recipe: ProxyRecipe::ChamferedBox {
                    bevel: 0.06,
                    grid_scale_m: 1.0,
                },
                override_file: Some("overrides/mesh.glb".to_string()),
                auto_fit_mode: AutoFitMode::UniformPreserveAspect,
                budgets: MeshBudget {
                    max_triangles_pc: 32_000,
                    max_triangles_mobile: 8_000,
                    max_tex_dim: 1024,
                },
            },
            materials,
            audio,
            vfx: BTreeMap::new(),
        },
        components: BTreeMap::new(),
        sockets,
        override_policy: OverridePolicy::AllowHumanAndAi,
        legacy_slot_alias: Some(legacy_alias.to_string()),
    };

    manifest
        .save_to_objects_dir(&sample_root.join("objects"))
        .expect("save archetype.ron");
}

// ---------------------------------------------------------------------------
// High-Detail Hero Procedural Asset Builders
// ---------------------------------------------------------------------------

fn build_kovir_watchtower() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let stone_top = [0.78, 0.79, 0.82, 1.0];
    let stone_bot = [0.48, 0.52, 0.48, 1.0];
    let quoin_col = [0.66, 0.68, 0.72, 1.0];
    let wood_warm = [0.76, 0.58, 0.40, 1.0];
    let wood_dark = [0.46, 0.33, 0.22, 1.0];
    let slate_roof = [0.34, 0.41, 0.50, 1.0];
    let iron = [0.30, 0.33, 0.37, 1.0];

    // Stepped battered mossy granite plinth (`0 .. 3.5m`) + projecting corner quoins
    mb.add_beveled_box(
        Vec3::new(0.0, 0.45, 0.0),
        Vec3::new(2.52, 0.45, 2.52),
        Quat::IDENTITY,
        stone_top,
        stone_bot,
        0.5,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 2.05, 0.0),
        Vec3::new(2.22, 1.45, 2.22),
        Quat::IDENTITY,
        stone_top,
        stone_bot,
        0.45,
    );
    for &sx in &[-2.18f32, 2.18] {
        for &sz in &[-2.18f32, 2.18] {
            for q in 0..4 {
                let qy = 0.85 + (q as f32) * 0.68;
                mb.add_beveled_box(
                    Vec3::new(sx, qy, sz),
                    Vec3::new(0.24, 0.22, 0.24),
                    Quat::IDENTITY,
                    quoin_col,
                    stone_bot,
                    0.7,
                );
            }
        }
    }
    // Stone stringcourse cornice capping foundation
    mb.add_beveled_box(
        Vec3::new(0.0, 3.48, 0.0),
        Vec3::new(2.36, 0.14, 2.36),
        Quat::IDENTITY,
        stone_top,
        quoin_col,
        0.6,
    );

    // 4 heavy corner timber posts (`3.4 .. 9.6m`)
    for &sx in &[-1.78f32, 1.78] {
        for &sz in &[-1.78f32, 1.78] {
            mb.add_beveled_box(
                Vec3::new(sx, 6.5, sz),
                Vec3::new(0.21, 3.1, 0.21),
                Quat::IDENTITY,
                wood_warm,
                wood_dark,
                0.65,
            );
        }
    }
    // Enclosed mid-shaft timber guard cabin (`3.55 .. 6.85m`) + timber framing studs & diagonal X-braces
    mb.add_beveled_box(
        Vec3::new(0.0, 5.2, 0.0),
        Vec3::new(1.64, 1.65, 1.64),
        Quat::IDENTITY,
        wood_warm,
        wood_dark,
        0.6,
    );
    for &(rot_y, fz) in &[
        (0.0f32, -1.72f32),
        (std::f32::consts::PI, 1.72),
        (std::f32::consts::FRAC_PI_2, 1.72),
        (-std::f32::consts::FRAC_PI_2, 1.72),
    ] {
        let face_rot = Quat::from_rotation_y(rot_y);
        for &diag in &[-0.68f32, 0.68] {
            mb.add_beveled_box(
                face_rot * Vec3::new(0.0, 5.2, fz.abs()),
                Vec3::new(1.55, 0.09, 0.08),
                face_rot * Quat::from_rotation_z(diag),
                wood_dark,
                wood_dark,
                0.8,
            );
        }
        // Recessed dark lookout slit
        mb.add_beveled_box(
            face_rot * Vec3::new(0.0, 5.55, fz.abs() + 0.02),
            Vec3::new(0.12, 0.42, 0.06),
            face_rot,
            iron,
            [0.06, 0.07, 0.09, 1.0],
            1.0,
        );
    }

    // Angled timber corbel brackets supporting projecting lookout gallery (`6.3 .. 7.0m`)
    for &s in &[-1.45f32, 0.0, 1.45] {
        for &(pos, rot) in &[
            (Vec3::new(s, 6.55, -2.05), Quat::from_rotation_x(0.62)),
            (Vec3::new(s, 6.55, 2.05), Quat::from_rotation_x(-0.62)),
            (Vec3::new(-2.05, 6.55, s), Quat::from_rotation_z(-0.62)),
            (Vec3::new(2.05, 6.55, s), Quat::from_rotation_z(0.62)),
        ] {
            mb.add_beveled_box(pos, Vec3::new(0.10, 0.52, 0.10), rot, wood_dark, wood_dark, 0.8);
        }
    }

    // Projecting lookout gallery deck + timber parapets & top rail (`6.9 .. 8.3m`)
    mb.add_beveled_box(
        Vec3::new(0.0, 7.02, 0.0),
        Vec3::new(2.44, 0.20, 2.44),
        Quat::IDENTITY,
        wood_warm,
        wood_dark,
        0.55,
    );
    for &(cx, cz, hx, hz) in &[
        (0.0f32, -2.26f32, 2.40f32, 0.13f32),
        (0.0, 2.26, 2.40, 0.13),
        (-2.26, 0.0, 0.13, 2.15),
        (2.26, 0.0, 0.13, 2.15),
    ] {
        mb.add_beveled_box(
            Vec3::new(cx, 7.72, cz),
            Vec3::new(hx, 0.52, hz),
            Quat::IDENTITY,
            wood_warm,
            wood_dark,
            0.65,
        );
    }

    // Steep Kovir alpine slate gable roof (`9.4 .. 12.6m`) + ridge beam + wrought-iron finial
    mb.add_gable_roof(
        Vec3::new(0.0, 9.42, 0.0),
        2.62,
        3.22,
        2.62,
        slate_roof,
        wood_dark,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 12.64, 0.0),
        Vec3::new(0.14, 0.14, 2.74),
        Quat::IDENTITY,
        wood_dark,
        iron,
        0.9,
    );
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 12.6, 0.0), Vec2::splat(0.13), iron),
            (Vec3::new(0.0, 13.5, 0.0), Vec2::splat(0.02), [0.76, 0.64, 0.34, 1.0]),
        ],
        8,
        1.0,
        true,
    );
    mb.normalize_bottom_center(Some(12.8));
    mb.add_socket("beacon", Vec3::new(0.0, 7.9, -2.1));
    mb
}

fn build_fortified_gatehouse() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let granite_hi = [0.62, 0.64, 0.67, 1.0];
    let granite_mid = [0.46, 0.48, 0.51, 1.0];
    let granite_lo = [0.30, 0.34, 0.32, 1.0];
    let timber_warm = [0.54, 0.39, 0.26, 1.0];
    let timber_dark = [0.28, 0.19, 0.13, 1.0];
    let slate_roof = [0.24, 0.29, 0.36, 1.0];
    let iron = [0.20, 0.22, 0.25, 1.0];
    let dark_slit = [0.05, 0.06, 0.08, 1.0];

    // Twin flanking Kovir granite bastions (`x = ±3.72`, keeping the `3.8m` central roadway 100% clear!)
    for &sx in &[-3.72f32, 3.72] {
        let sign_x = sx.signum();
        // Battered lower plinth
        mb.add_beveled_box(
            Vec3::new(sx, 0.65, 0.0),
            Vec3::new(1.92, 0.65, 2.42),
            Quat::IDENTITY,
            granite_mid,
            granite_lo,
            0.45,
        );
        // Main bastion masonry shaft
        mb.add_beveled_box(
            Vec3::new(sx, 3.75, 0.0),
            Vec3::new(1.74, 2.95, 2.20),
            Quat::IDENTITY,
            granite_hi,
            granite_lo,
            0.40,
        );
        // Stepped front/rear & outer corner buttresses + horizontal ashlar stringcourses
        for &bz in &[-2.18f32, 2.18] {
            mb.add_beveled_box(
                Vec3::new(sx + sign_x * 1.48, 2.65, bz),
                Vec3::new(0.36, 2.35, 0.34),
                Quat::IDENTITY,
                granite_mid,
                granite_lo,
                0.55,
            );
            // Recessed vertical arrow-slit embrasures on front & back bastion faces
            mb.add_beveled_box(
                Vec3::new(sx, 3.85, bz + bz.signum() * 0.03),
                Vec3::new(0.11, 0.72, 0.08),
                Quat::IDENTITY,
                dark_slit,
                dark_slit,
                1.0,
            );
            mb.add_beveled_box(
                Vec3::new(sx, 3.85, bz + bz.signum() * 0.01),
                Vec3::new(0.28, 0.86, 0.06),
                Quat::IDENTITY,
                granite_mid,
                granite_lo,
                0.7,
            );
        }
        for &cy in &[2.35f32, 5.15, 6.68] {
            mb.add_beveled_box(
                Vec3::new(sx, cy, 0.0),
                Vec3::new(1.84, 0.12, 2.30),
                Quat::IDENTITY,
                granite_hi,
                granite_mid,
                0.55,
            );
        }
        // Crenelated stone merlons + twin steep Kovir slate turret roofs crowning each bastion!
        for &mx in &[-1.32f32, 0.0, 1.32] {
            for &mz in &[-2.08f32, 2.08] {
                mb.add_beveled_box(
                    Vec3::new(sx + mx, 7.12, mz),
                    Vec3::new(0.36, 0.36, 0.24),
                    Quat::IDENTITY,
                    granite_hi,
                    granite_mid,
                    0.6,
                );
            }
        }
        mb.add_gable_roof(
            Vec3::new(sx, 6.82, 0.0),
            1.68,
            1.75,
            2.12,
            slate_roof,
            timber_dark,
        );
        mb.add_beveled_box(
            Vec3::new(sx, 8.58, 0.0),
            Vec3::new(0.11, 0.11, 2.20),
            Quat::IDENTITY,
            timber_dark,
            iron,
            0.9,
        );
    }

    // Segmented stone voussoir archway spanning `x = -1.98 .. +1.98`, `y = 3.55 .. 4.95m`
    let arch_segs = 7i32;
    for si in 0..arch_segs {
        let t = (si as f32 + 0.5) / (arch_segs as f32);
        let ang = std::f32::consts::PI * (1.0 - t); // pi -> 0
        let ax = ang.cos() * 1.88;
        let ay = 3.35 + ang.sin() * 1.28;
        let is_keystone = si == arch_segs / 2;
        let half_v = if is_keystone {
            Vec3::new(0.32, 0.44, 2.08)
        } else {
            Vec3::new(0.30, 0.34, 1.98)
        };
        mb.add_beveled_box(
            Vec3::new(ax, ay, 0.0),
            half_v,
            Quat::from_rotation_z(ang - std::f32::consts::FRAC_PI_2),
            granite_hi,
            granite_mid,
            0.55,
        );
    }

    // Heavy stone over-arch curtain bridge (`y = 4.65 .. 6.35m`)
    mb.add_beveled_box(
        Vec3::new(0.0, 5.50, 0.0),
        Vec3::new(2.08, 0.88, 1.94),
        Quat::IDENTITY,
        granite_hi,
        granite_lo,
        0.40,
    );

    // Corbelled dark-timber machicolation hoarding gallery (`y = 6.35 .. 7.75m`) with X-bracing & slate roof!
    for &kx in &[-1.55f32, -0.52, 0.52, 1.55] {
        for &kz in &[-2.02f32, 2.02] {
            mb.add_beveled_box(
                Vec3::new(kx, 6.18, kz),
                Vec3::new(0.11, 0.38, 0.18),
                Quat::from_rotation_x(kz.signum() * -0.45),
                timber_dark,
                timber_dark,
                0.8,
            );
        }
    }
    mb.add_beveled_box(
        Vec3::new(0.0, 6.95, 0.0),
        Vec3::new(2.15, 0.58, 2.26),
        Quat::IDENTITY,
        timber_warm,
        timber_dark,
        0.65,
    );
    for &kz in &[-2.28f32, 2.28] {
        for &bx in &[-1.05f32, 1.05] {
            for &diag in &[-0.62f32, 0.62] {
                mb.add_beveled_box(
                    Vec3::new(bx, 6.95, kz),
                    Vec3::new(0.82, 0.07, 0.06),
                    Quat::from_rotation_z(diag),
                    timber_dark,
                    timber_dark,
                    0.9,
                );
            }
        }
    }
    // Transverse pitched slate roof over central hoarding bridge
    mb.add_beveled_box(
        Vec3::new(0.0, 7.82, -1.12),
        Vec3::new(2.12, 0.09, 1.28),
        Quat::from_rotation_x(0.46),
        slate_roof,
        timber_dark,
        0.7,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 7.82, 1.12),
        Vec3::new(2.12, 0.09, 1.28),
        Quat::from_rotation_x(-0.46),
        slate_roof,
        timber_dark,
        0.7,
    );

    // Raised wrought-iron portcullis grid (vertical spiked bars + horizontal cross-irons) & open oak gate leaves!
    for ix in -3..=3 {
        let px = (ix as f32) * 0.48;
        mb.add_beveled_box(
            Vec3::new(px, 4.02, 0.0),
            Vec3::new(0.045, 0.58, 0.045),
            Quat::IDENTITY,
            iron,
            dark_slit,
            1.0,
        );
    }
    for &hy in &[3.68f32, 4.18] {
        mb.add_beveled_box(
            Vec3::new(0.0, hy, 0.0),
            Vec3::new(1.62, 0.045, 0.055),
            Quat::IDENTITY,
            iron,
            dark_slit,
            1.0,
        );
    }
    // Iron-strapped oak gate doors swung open flush against the inner passage walls (`x = ±1.86`, clear road!)
    for &gx in &[-1.86f32, 1.86] {
        mb.add_beveled_box(
            Vec3::new(gx, 1.75, 0.35),
            Vec3::new(0.08, 1.72, 0.86),
            Quat::from_rotation_y(gx.signum() * 0.10),
            timber_warm,
            timber_dark,
            0.7,
        );
        for &sy in &[0.55f32, 1.75, 2.95] {
            mb.add_beveled_box(
                Vec3::new(gx - gx.signum() * 0.07, sy, 0.35),
                Vec3::new(0.03, 0.06, 0.84),
                Quat::from_rotation_y(gx.signum() * 0.10),
                iron,
                iron,
                1.0,
            );
        }
    }

    mb.normalize_bottom_center(Some(8.2));
    mb.add_socket("arch_crest", Vec3::new(0.0, 4.8, -2.0));
    mb
}

fn build_stone_bridge_wall() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let stone_hi = [0.66, 0.65, 0.62, 1.0];
    let stone_lo = [0.38, 0.40, 0.37, 1.0];
    mb.add_beveled_box(
        Vec3::new(0.0, 0.95, 0.0),
        Vec3::new(3.0, 0.95, 0.58),
        Quat::IDENTITY,
        stone_hi,
        stone_lo,
        0.4,
    );
    for bx in [-2.4f32, -0.8, 0.8, 2.4] {
        mb.add_beveled_box(
            Vec3::new(bx, 1.1, 0.0),
            Vec3::new(0.32, 1.1, 0.72),
            Quat::IDENTITY,
            stone_hi,
            stone_lo,
            0.4,
        );
        mb.add_beveled_box(
            Vec3::new(bx, 2.22, 0.0),
            Vec3::new(0.45, 0.28, 0.62),
            Quat::IDENTITY,
            stone_hi,
            stone_lo,
            0.5,
        );
    }
    mb.normalize_bottom_center(Some(2.45));
    mb
}

fn build_torch_brazier() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let iron = [0.20, 0.21, 0.24, 0.0];
    let ember = [1.0, 0.56, 0.14, 1.0];
    // 3 splayed wrought-iron tripod legs (`alpha = 0.0` -> non-emissive dark forged iron!)
    for i in 0..3 {
        let ang = (i as f32) * std::f32::consts::TAU / 3.0;
        let foot = Vec3::new(ang.cos() * 0.40, 0.0, ang.sin() * 0.40);
        let neck = Vec3::new(ang.cos() * 0.16, 1.05, ang.sin() * 0.16);
        mb.add_lofted_spine(
            &[(foot, Vec2::splat(0.045), iron), (neck, Vec2::splat(0.035), iron)],
            6,
            1.0,
            true,
        );
    }
    // Wrought-iron fire basket bowl (`alpha = 0.0`) + glowing coal mound (`alpha = 1.0`)
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.98, 0.0), Vec2::splat(0.16), iron),
            (Vec3::new(0.0, 1.28, 0.0), Vec2::splat(0.38), iron),
            (Vec3::new(0.0, 1.36, 0.0), Vec2::splat(0.40), iron),
        ],
        10,
        1.0,
        true,
    );
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 1.30, 0.0), Vec2::splat(0.33), ember),
            (Vec3::new(0.0, 1.50, 0.0), Vec2::splat(0.15), [1.0, 0.86, 0.32, 1.0]),
        ],
        10,
        1.0,
        true,
    );
    mb.normalize_bottom_center(Some(1.62));
    mb.add_socket("flame_tip", Vec3::new(0.0, 1.48, 0.0));
    mb
}

fn build_supply_crate() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let plank = [0.78, 0.64, 0.46, 1.0];
    let strap = [0.24, 0.25, 0.27, 1.0];
    mb.add_beveled_box(
        Vec3::new(0.0, 0.52, 0.0),
        Vec3::new(0.54, 0.52, 0.54),
        Quat::IDENTITY,
        plank,
        [0.48, 0.38, 0.26, 1.0],
        0.8,
    );
    for &sy in &[0.08f32, 0.96] {
        mb.add_beveled_box(
            Vec3::new(0.0, sy, 0.0),
            Vec3::new(0.565, 0.045, 0.565),
            Quat::IDENTITY,
            strap,
            strap,
            1.0,
        );
    }
    mb.normalize_bottom_center(Some(1.05));
    mb
}

fn build_rune_target() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let wood = [0.68, 0.54, 0.38, 0.0];
    let iron_rim = [0.30, 0.32, 0.35, 0.0];
    let shield = [0.84, 0.74, 0.56, 0.0];
    let rune = [0.20, 0.95, 1.0, 1.0];
    mb.add_beveled_box(
        Vec3::new(0.0, 0.08, 0.0),
        Vec3::new(0.48, 0.08, 0.42),
        Quat::IDENTITY,
        wood,
        wood,
        0.8,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 1.0, 0.04),
        Vec3::new(0.09, 0.96, 0.09),
        Quat::IDENTITY,
        wood,
        wood,
        0.8,
    );
    // Iron-banded timber target shield (`alpha = 0.0`)
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 1.35, -0.02), Vec2::splat(0.54), iron_rim),
            (Vec3::new(0.0, 1.35, -0.08), Vec2::splat(0.52), shield),
            (Vec3::new(0.0, 1.35, -0.12), Vec2::splat(0.48), shield),
        ],
        14,
        0.9,
        true,
    );
    // Glowing cyan Kovir rune bullseye medallion (`alpha = 1.0`) on BOTH front & back faces!
    for &sz in &[-1.0f32, 1.0] {
        let z0 = if sz < 0.0 { -0.122 } else { -0.018 };
        let z1 = if sz < 0.0 { -0.155 } else { 0.015 };
        mb.add_lofted_spine(
            &[
                (Vec3::new(0.0, 1.35, z0), Vec2::splat(0.22), rune),
                (Vec3::new(0.0, 1.35, z1), Vec2::splat(0.14), rune),
            ],
            8,
            1.0,
            true,
        );
    }
    mb.normalize_bottom_center(Some(2.05));
    mb
}

fn build_humanoid_warrior(is_sentinel: bool, is_ranger_kova: bool) -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let tunic = if is_sentinel {
        [0.62, 0.16, 0.14, 1.0]
    } else if is_ranger_kova {
        [0.18, 0.29, 0.36, 1.0]
    } else {
        [0.18, 0.36, 0.22, 1.0]
    };
    let armor = if is_sentinel {
        [0.62, 0.65, 0.70, 1.0]
    } else {
        [0.36, 0.27, 0.19, 1.0]
    };
    let boots = [0.20, 0.16, 0.13, 1.0];
    let skin_helm = if is_sentinel {
        [0.68, 0.70, 0.74, 1.0]
    } else {
        [0.82, 0.68, 0.56, 1.0]
    };

    // Boots & legs
    for &lx in &[-0.14f32, 0.14] {
        mb.add_lofted_spine(
            &[
                (Vec3::new(lx, 0.0, 0.0), Vec2::new(0.09, 0.12), boots),
                (Vec3::new(lx, 0.46, 0.0), Vec2::splat(0.085), boots),
                (Vec3::new(lx, 0.92, 0.0), Vec2::splat(0.105), armor),
            ],
            8,
            1.0,
            true,
        );
    }
    // Torso & cloak
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.88, 0.0), Vec2::new(0.20, 0.14), tunic),
            (Vec3::new(0.0, 1.24, 0.0), Vec2::new(0.25, 0.16), armor),
            (Vec3::new(0.0, 1.48, 0.0), Vec2::new(0.23, 0.14), tunic),
        ],
        10,
        1.0,
        true,
    );
    // Flowing back cloak
    mb.add_beveled_box(
        Vec3::new(0.0, 1.02, 0.15),
        Vec3::new(0.24, 0.46, 0.04),
        Quat::from_rotation_x(0.10),
        tunic,
        [tunic[0] * 0.55, tunic[1] * 0.55, tunic[2] * 0.55, 1.0],
        1.0,
    );
    // Arms & pauldrons
    for &ax in &[-0.29f32, 0.29] {
        mb.add_lofted_spine(
            &[
                (Vec3::new(ax, 1.44, 0.0), Vec2::splat(0.095), armor),
                (Vec3::new(ax * 1.08, 1.02, -0.10), Vec2::splat(0.065), tunic),
            ],
            8,
            1.0,
            true,
        );
    }
    // Head / Nasal Helm / Hood
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 1.50, 0.0), Vec2::splat(0.09), skin_helm),
            (Vec3::new(0.0, 1.66, -0.01), Vec2::splat(0.125), skin_helm),
            (Vec3::new(0.0, 1.82, 0.0), Vec2::splat(0.06), armor),
        ],
        10,
        1.0,
        true,
    );
    if is_sentinel {
        // Steel halberd in right hand!
        mb.add_lofted_spine(
            &[
                (Vec3::new(0.34, 0.12, -0.14), Vec2::splat(0.025), [0.42, 0.30, 0.18, 1.0]),
                (Vec3::new(0.34, 1.96, -0.18), Vec2::splat(0.025), [0.42, 0.30, 0.18, 1.0]),
                (Vec3::new(0.34, 2.22, -0.18), Vec2::splat(0.008), [0.82, 0.85, 0.90, 1.0]),
            ],
            6,
            1.0,
            true,
        );
        mb.add_beveled_box(
            Vec3::new(0.34, 1.88, -0.28),
            Vec3::new(0.018, 0.16, 0.12),
            Quat::IDENTITY,
            [0.82, 0.85, 0.90, 1.0],
            [0.62, 0.65, 0.70, 1.0],
            1.0,
        );
    }
    mb.normalize_bottom_center(Some(if is_sentinel { 1.98 } else { 1.84 }));
    mb.add_socket("head_look", Vec3::new(0.0, 1.66, -0.10));
    mb.add_socket("hand_r", Vec3::new(0.30, 1.05, -0.16));
    mb.add_socket("muzzle", Vec3::new(0.24, 1.35, -0.45));
    mb
}

fn build_repeating_crossbow() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    // True linear-space PBR materials (vertex alpha `0.0` masks emissive glow; only `rune_tip` `alpha = 1.0` glows!):
    // Dark oiled walnut (`~0.26` sRGB -> `0.055` linear), blued steel (`0.05` linear), burnished brass (`0.42` linear)!
    let walnut_hi = [0.082, 0.036, 0.015, 0.0];
    let walnut_lo = [0.034, 0.015, 0.007, 0.0];
    let leather = [0.048, 0.022, 0.011, 0.0];
    let blued_steel = [0.052, 0.068, 0.096, 0.0];
    let bright_steel = [0.34, 0.38, 0.44, 0.0];
    let brass_hi = [0.46, 0.30, 0.08, 0.0];
    let brass_lo = [0.22, 0.14, 0.04, 0.0];
    let string_col = [0.44, 0.38, 0.26, 0.0];
    let fletch_red = [0.42, 0.032, 0.024, 0.0];
    let fletch_cream = [0.52, 0.46, 0.34, 0.0];
    let rune_tip = [0.24, 0.98, 1.0, 1.0];

    // 1. Contoured dark-walnut shoulder buttstock, cheek rest & tapered flight tiller (`z: +0.44 -> -0.38`)
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.085, 0.44), Vec2::new(0.024, 0.068), brass_lo),
            (Vec3::new(0.0, 0.098, 0.36), Vec2::new(0.028, 0.058), walnut_lo),
            (Vec3::new(0.0, 0.122, 0.24), Vec2::new(0.032, 0.044), walnut_hi),
            (Vec3::new(0.0, 0.135, 0.10), Vec2::new(0.036, 0.040), walnut_hi),
            (Vec3::new(0.0, 0.138, -0.18), Vec2::new(0.034, 0.036), walnut_lo),
            (Vec3::new(0.0, 0.136, -0.38), Vec2::new(0.030, 0.030), blued_steel),
        ],
        10,
        2.2,
        true,
    );
    // Polished steel bolt flight-track rail + side brass reinforcement plates
    mb.add_beveled_box(
        Vec3::new(0.0, 0.172, -0.10),
        Vec3::new(0.016, 0.006, 0.28),
        Quat::IDENTITY,
        bright_steel,
        blued_steel,
        2.0,
    );
    for &sx in &[-0.036f32, 0.036] {
        mb.add_beveled_box(
            Vec3::new(sx, 0.142, 0.02),
            Vec3::new(0.004, 0.022, 0.16),
            Quat::IDENTITY,
            brass_hi,
            brass_lo,
            2.0,
        );
    }

    // 2. Sculpted pistol grip, brass pommel cap, curved trigger guard & steel trigger
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.115, 0.16), Vec2::new(0.024, 0.034), walnut_hi),
            (Vec3::new(0.0, 0.055, 0.185), Vec2::new(0.021, 0.030), leather),
            (Vec3::new(0.0, 0.008, 0.215), Vec2::new(0.023, 0.032), brass_lo),
        ],
        8,
        2.0,
        true,
    );
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.102, 0.08), Vec2::splat(0.005), brass_hi),
            (Vec3::new(0.0, 0.062, 0.11), Vec2::splat(0.005), brass_lo),
            (Vec3::new(0.0, 0.064, 0.165), Vec2::splat(0.005), brass_hi),
        ],
        6,
        1.0,
        false,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 0.088, 0.125),
        Vec3::new(0.004, 0.018, 0.006),
        Quat::from_rotation_x(0.35),
        bright_steel,
        blued_steel,
        1.0,
    );

    // 3. Cut-away brass & walnut repeating top magazine (`4` visible feathered quarrels!) + cocking lever!
    // Lower magazine feed cradle & upper brass lid
    mb.add_beveled_box(
        Vec3::new(0.0, 0.262, -0.04),
        Vec3::new(0.030, 0.009, 0.195),
        Quat::IDENTITY,
        brass_hi,
        brass_lo,
        2.0,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 0.222, 0.135),
        Vec3::new(0.028, 0.038, 0.022),
        Quat::IDENTITY,
        walnut_hi,
        walnut_lo,
        2.0,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 0.222, -0.215),
        Vec3::new(0.028, 0.038, 0.018),
        Quat::IDENTITY,
        brass_hi,
        brass_lo,
        2.0,
    );
    // Open side brass stanchions exposing stacked bolts inside the magazine!
    for &sx in &[-0.026f32, 0.026] {
        for &sz in &[-0.14f32, -0.04, 0.06] {
            mb.add_beveled_box(
                Vec3::new(sx, 0.222, sz),
                Vec3::new(0.004, 0.036, 0.008),
                Quat::IDENTITY,
                brass_hi,
                brass_lo,
                1.0,
            );
        }
    }
    // 4 visible feathered bolts stacked inside the open brass hopper!
    for bi in 0..4 {
        let by = 0.190 + (bi as f32) * 0.017;
        let fletch = if bi % 2 == 0 { fletch_red } else { fletch_cream };
        mb.add_lofted_spine(
            &[
                (Vec3::new(0.0, by, 0.12), Vec2::splat(0.0048), walnut_hi),
                (Vec3::new(0.0, by, -0.20), Vec2::splat(0.0048), bright_steel),
                (Vec3::new(0.0, by, -0.245), Vec2::splat(0.0015), blued_steel),
            ],
            6,
            1.0,
            true,
        );
        // Twin angled goose-feather vanes at rear of each bolt
        mb.add_beveled_box(
            Vec3::new(0.0, by, 0.085),
            Vec3::new(0.016, 0.002, 0.028),
            Quat::from_rotation_z(0.35),
            fletch,
            fletch,
            1.0,
        );
    }

    // Mechanical side-mounted repeating cocking lever + turned walnut grip knob (visible on left & top!)
    for &side in &[-1.0f32, 1.0] {
        mb.add_beveled_box(
            Vec3::new(side * 0.040, 0.178, 0.03),
            Vec3::new(0.005, 0.012, 0.13),
            Quat::from_rotation_x(0.18),
            blued_steel,
            bright_steel,
            1.5,
        );
    }
    mb.add_lofted_spine(
        &[
            (Vec3::new(-0.042, 0.196, 0.14), Vec2::splat(0.008), brass_hi),
            (Vec3::new(-0.086, 0.204, 0.15), Vec2::splat(0.012), walnut_hi),
        ],
        8,
        1.0,
        true,
    );

    // Hooded iron rear aperture sight & front post sight
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.278, 0.12), Vec2::splat(0.016), blued_steel),
            (Vec3::new(0.0, 0.278, 0.155), Vec2::splat(0.016), blued_steel),
        ],
        8,
        1.0,
        false,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 0.278, -0.21),
        Vec3::new(0.004, 0.014, 0.006),
        Quat::IDENTITY,
        brass_hi,
        brass_lo,
        1.0,
    );

    // 4. Forged Blued-Steel Dual-Limb Recurve Prod (`z: -0.38`), Leather Bindings, Stirrup & Taut Bowstring
    mb.add_beveled_box(
        Vec3::new(0.0, 0.148, -0.365),
        Vec3::new(0.048, 0.028, 0.032),
        Quat::IDENTITY,
        brass_hi,
        brass_lo,
        1.5,
    );
    for &side in &[-1.0f32, 1.0] {
        mb.add_lofted_spine(
            &[
                (Vec3::new(side * 0.035, 0.152, -0.37), Vec2::new(0.016, 0.026), brass_lo),
                (Vec3::new(side * 0.12, 0.152, -0.35), Vec2::new(0.014, 0.024), blued_steel),
                (Vec3::new(side * 0.22, 0.154, -0.28), Vec2::new(0.011, 0.020), bright_steel),
                (Vec3::new(side * 0.30, 0.158, -0.21), Vec2::new(0.008, 0.015), blued_steel),
                (Vec3::new(side * 0.33, 0.162, -0.23), Vec2::new(0.006, 0.011), brass_hi),
            ],
            8,
            1.5,
            true,
        );
        // Leather cord prod lashing
        mb.add_beveled_box(
            Vec3::new(side * 0.068, 0.152, -0.362),
            Vec3::new(0.014, 0.028, 0.022),
            Quat::from_rotation_y(side * 0.18),
            leather,
            walnut_lo,
            1.0,
        );
    }
    // Forged steel front foot stirrup loop extending ahead of nose (`z: -0.38 -> -0.49`)
    mb.add_lofted_spine(
        &[
            (Vec3::new(-0.028, 0.132, -0.38), Vec2::splat(0.0055), blued_steel),
            (Vec3::new(-0.052, 0.118, -0.46), Vec2::splat(0.0055), bright_steel),
            (Vec3::new(0.0, 0.112, -0.49), Vec2::splat(0.0060), bright_steel),
            (Vec3::new(0.052, 0.118, -0.46), Vec2::splat(0.0055), bright_steel),
            (Vec3::new(0.028, 0.132, -0.38), Vec2::splat(0.0055), blued_steel),
        ],
        6,
        1.0,
        false,
    );
    // Taut waxed bowstring drawn back to the brass string-nut claws!
    mb.add_lofted_spine(
        &[
            (Vec3::new(-0.322, 0.162, -0.222), Vec2::splat(0.0038), string_col),
            (Vec3::new(0.0, 0.176, 0.095), Vec2::splat(0.0042), string_col),
            (Vec3::new(0.322, 0.162, -0.222), Vec2::splat(0.0038), string_col),
        ],
        6,
        1.0,
        false,
    );

    // 5. Chambered quarrel in flight groove with crimson fletching & glowing cyan Kovir rune bodkin tip!
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.178, 0.09), Vec2::splat(0.0055), walnut_hi),
            (Vec3::new(0.0, 0.178, -0.38), Vec2::splat(0.0055), bright_steel),
        ],
        6,
        1.0,
        true,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 0.182, 0.055),
        Vec3::new(0.018, 0.0025, 0.032),
        Quat::IDENTITY,
        fletch_red,
        fletch_red,
        1.0,
    );
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.178, -0.375), Vec2::splat(0.009), blued_steel),
            (Vec3::new(0.0, 0.178, -0.395), Vec2::new(0.016, 0.012), rune_tip),
            (Vec3::new(0.0, 0.178, -0.465), Vec2::splat(0.002), rune_tip),
        ],
        6,
        1.0,
        true,
    );

    mb.normalize_bottom_center(Some(0.31));
    mb.add_socket("muzzle", Vec3::new(0.0, 0.18, -0.47));
    mb
}

fn build_red_stag() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let coat_russet = [0.56, 0.31, 0.16, 1.0];
    let coat_belly = [0.76, 0.64, 0.48, 1.0];
    let neck_mane = [0.36, 0.21, 0.12, 1.0];
    let hoof = [0.16, 0.14, 0.13, 1.0];
    let antler = [0.84, 0.78, 0.64, 1.0];

    // Sculpted barrel torso & rounded rump (`+Z` rump -> `-Z` deep chest)
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 1.04, 0.80), Vec2::new(0.06, 0.08), coat_belly),
            (Vec3::new(0.0, 1.09, 0.68), Vec2::new(0.18, 0.21), coat_russet),
            (Vec3::new(0.0, 1.12, 0.38), Vec2::new(0.24, 0.26), coat_russet),
            (Vec3::new(0.0, 1.10, -0.05), Vec2::new(0.25, 0.28), coat_russet),
            (Vec3::new(0.0, 1.16, -0.44), Vec2::new(0.27, 0.31), coat_russet),
            (Vec3::new(0.0, 1.24, -0.64), Vec2::new(0.18, 0.22), neck_mane),
        ],
        12,
        1.0,
        true,
    );
    // Upright noble neck -> head -> dark muzzle (`facing -Z`, smoothly continuous from torso)
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 1.15, -0.42), Vec2::new(0.22, 0.26), coat_russet),
            (Vec3::new(0.0, 1.32, -0.58), Vec2::new(0.17, 0.21), neck_mane),
            (Vec3::new(0.0, 1.56, -0.70), Vec2::new(0.12, 0.14), coat_russet),
            (Vec3::new(0.0, 1.66, -0.78), Vec2::new(0.11, 0.12), coat_russet),
            (Vec3::new(0.0, 1.60, -1.02), Vec2::new(0.065, 0.07), hoof),
        ],
        10,
        1.0,
        true,
    );
    // 4 slender articulated legs + hooves
    for &(lx, lz) in &[(-0.16f32, -0.46f32), (0.16, -0.46), (-0.17, 0.52), (0.17, 0.52)] {
        mb.add_lofted_spine(
            &[
                (Vec3::new(lx, 0.0, lz), Vec2::splat(0.042), hoof),
                (Vec3::new(lx, 0.48, lz + 0.03), Vec2::splat(0.048), coat_russet),
                (Vec3::new(lx, 1.04, lz), Vec2::new(0.09, 0.12), coat_russet),
            ],
            8,
            1.0,
            true,
        );
    }
    // Ears & regal 10-point branched antlers!
    for &side in &[-1.0f32, 1.0] {
        mb.add_lofted_spine(
            &[
                (Vec3::new(side * 0.08, 1.68, -0.72), Vec2::splat(0.03), coat_russet),
                (Vec3::new(side * 0.22, 1.78, -0.68), Vec2::splat(0.015), coat_belly),
            ],
            6,
            1.0,
            true,
        );
        // Main antler beam sweeping back, out, and up
        mb.add_lofted_spine(
            &[
                (Vec3::new(side * 0.06, 1.72, -0.74), Vec2::splat(0.026), antler),
                (Vec3::new(side * 0.24, 1.92, -0.68), Vec2::splat(0.022), antler),
                (Vec3::new(side * 0.38, 2.12, -0.54), Vec2::splat(0.016), antler),
                (Vec3::new(side * 0.32, 2.28, -0.44), Vec2::splat(0.006), antler),
            ],
            7,
            1.0,
            true,
        );
        // Brow & trez tines
        for &(ty, tz, tx_m) in &[(1.88f32, -0.86f32, 0.22f32), (2.08, -0.74, 0.42)] {
            mb.add_lofted_spine(
                &[
                    (Vec3::new(side * (tx_m * 0.7), ty - 0.08, tz + 0.14), Vec2::splat(0.016), antler),
                    (Vec3::new(side * tx_m, ty + 0.14, tz), Vec2::splat(0.005), antler),
                ],
                6,
                1.0,
                true,
            );
        }
    }
    mb.normalize_bottom_center(Some(2.22));
    mb.add_socket("head_look", Vec3::new(0.0, 1.66, -0.88));
    mb
}

fn build_timber_wolf() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let pelt_back = [0.30, 0.29, 0.27, 1.0];
    let pelt_flank = [0.54, 0.51, 0.46, 1.0];
    let pelt_ruff = [0.68, 0.66, 0.62, 1.0];
    let paw = [0.22, 0.20, 0.18, 1.0];

    // Prowling lupine spine (`+Z` bushy tail -> `-Z` lowered shoulder ruff & snout)
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.42, 0.82), Vec2::splat(0.04), pelt_back),
            (Vec3::new(0.0, 0.56, 0.62), Vec2::splat(0.085), pelt_flank),
            (Vec3::new(0.0, 0.66, 0.36), Vec2::new(0.14, 0.16), pelt_flank),
            (Vec3::new(0.0, 0.68, -0.02), Vec2::new(0.16, 0.18), pelt_back),
            (Vec3::new(0.0, 0.74, -0.34), Vec2::new(0.19, 0.21), pelt_ruff),
            (Vec3::new(0.0, 0.78, -0.54), Vec2::new(0.13, 0.14), pelt_back),
            (Vec3::new(0.0, 0.72, -0.74), Vec2::new(0.055, 0.06), paw),
        ],
        10,
        1.0,
        true,
    );
    for &side in &[-1.0f32, 1.0] {
        mb.add_lofted_spine(
            &[
                (Vec3::new(side * 0.08, 0.84, -0.48), Vec2::splat(0.035), pelt_back),
                (Vec3::new(side * 0.11, 0.96, -0.46), Vec2::splat(0.008), paw),
            ],
            6,
            1.0,
            true,
        );
    }
    for &(lx, lz) in &[(-0.12f32, -0.32f32), (0.12, -0.32), (-0.12, 0.34), (0.12, 0.34)] {
        mb.add_lofted_spine(
            &[
                (Vec3::new(lx, 0.0, lz), Vec2::splat(0.042), paw),
                (Vec3::new(lx, 0.34, lz), Vec2::splat(0.045), pelt_flank),
                (Vec3::new(lx, 0.64, lz), Vec2::new(0.075, 0.095), pelt_back),
            ],
            8,
            1.0,
            true,
        );
    }
    mb.normalize_bottom_center(Some(0.95));
    mb.add_socket("head_look", Vec3::new(0.0, 0.76, -0.68));
    mb
}

fn build_forest_hawk() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let plumage_dark = [0.28, 0.19, 0.13, 1.0];
    let plumage_cream = [0.78, 0.70, 0.56, 1.0];
    let tail_russet = [0.62, 0.26, 0.14, 1.0];

    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 0.18, 0.42), Vec2::new(0.14, 0.02), tail_russet),
            (Vec3::new(0.0, 0.20, 0.14), Vec2::new(0.08, 0.06), plumage_dark),
            (Vec3::new(0.0, 0.22, -0.14), Vec2::new(0.10, 0.085), plumage_cream),
            (Vec3::new(0.0, 0.24, -0.34), Vec2::splat(0.055), plumage_dark),
            (Vec3::new(0.0, 0.21, -0.44), Vec2::splat(0.015), [0.86, 0.72, 0.20, 1.0]),
        ],
        10,
        1.0,
        true,
    );
    // Swept soaring wings (`1.75m` wingspan)
    for &side in &[-1.0f32, 1.0] {
        mb.add_lofted_spine(
            &[
                (Vec3::new(side * 0.06, 0.23, -0.06), Vec2::new(0.03, 0.16), plumage_dark),
                (Vec3::new(side * 0.42, 0.29, -0.12), Vec2::new(0.025, 0.18), plumage_dark),
                (Vec3::new(side * 0.86, 0.35, 0.04), Vec2::new(0.012, 0.09), plumage_cream),
            ],
            8,
            1.0,
            true,
        );
    }
    mb.normalize_bottom_center(Some(0.36));
    mb
}

fn build_waystone_shrine() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let stone_moss = [0.46, 0.58, 0.42, 0.0];
    let stone_ancient = [0.72, 0.74, 0.70, 0.0];
    let crystal = [0.22, 0.96, 0.84, 1.0];

    // 2 stepped octagonal/chamfered moss-grown plinth tiers + corner monolith blocks (`alpha = 0.0` -> non-emissive granite!)
    mb.add_beveled_box(
        Vec3::new(0.0, 0.26, 0.0),
        Vec3::new(1.92, 0.26, 1.92),
        Quat::IDENTITY,
        stone_ancient,
        stone_moss,
        0.4,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 0.70, 0.0),
        Vec3::new(1.42, 0.22, 1.42),
        Quat::IDENTITY,
        stone_ancient,
        stone_moss,
        0.45,
    );
    for &(cx, cz) in &[(-1.68f32, -1.68f32), (1.68, -1.68), (-1.68, 1.68), (1.68, 1.68)] {
        mb.add_beveled_box(
            Vec3::new(cx, 0.42, cz),
            Vec3::new(0.32, 0.42, 0.32),
            Quat::from_rotation_y(0.18),
            stone_moss,
            stone_moss,
            0.6,
        );
    }
    // Twin tapered monolith standing stones + carved capitals + stepped rune-inlaid arch lintel (`alpha = 0.0`)
    for &sx in &[-0.94f32, 0.94] {
        mb.add_beveled_box(
            Vec3::new(sx, 1.08, 0.0),
            Vec3::new(0.42, 0.18, 0.38),
            Quat::IDENTITY,
            stone_moss,
            stone_moss,
            0.6,
        );
        mb.add_lofted_spine(
            &[
                (Vec3::new(sx, 1.18, 0.0), Vec2::new(0.33, 0.27), stone_moss),
                (Vec3::new(sx * 0.94, 2.85, 0.0), Vec2::new(0.27, 0.23), stone_ancient),
                (Vec3::new(sx * 0.87, 4.22, 0.0), Vec2::new(0.21, 0.19), stone_ancient),
            ],
            8,
            0.5,
            true,
        );
        mb.add_beveled_box(
            Vec3::new(sx * 0.87, 4.30, 0.0),
            Vec3::new(0.30, 0.12, 0.28),
            Quat::IDENTITY,
            stone_ancient,
            stone_moss,
            0.6,
        );
        // Glowing carved vertical rune channel on front face of each standing pillar!
        mb.add_beveled_box(
            Vec3::new(sx * 0.93, 2.65, 0.24),
            Vec3::new(0.025, 0.72, 0.02),
            Quat::IDENTITY,
            crystal,
            crystal,
            1.0,
        );
    }
    mb.add_beveled_box(
        Vec3::new(0.0, 4.58, 0.0),
        Vec3::new(1.38, 0.26, 0.38),
        Quat::IDENTITY,
        stone_ancient,
        stone_moss,
        0.5,
    );
    mb.add_beveled_box(
        Vec3::new(0.0, 4.90, 0.0),
        Vec3::new(1.02, 0.14, 0.30),
        Quat::IDENTITY,
        stone_moss,
        stone_ancient,
        0.5,
    );
    // Floating bioluminescent emerald-cyan rune crystal suspended inside the arch (`alpha = 1.0`)!
    mb.add_lofted_spine(
        &[
            (Vec3::new(0.0, 1.85, 0.0), Vec2::splat(0.02), crystal),
            (Vec3::new(0.0, 2.55, 0.0), Vec2::splat(0.32), crystal),
            (Vec3::new(0.0, 3.25, 0.0), Vec2::splat(0.02), crystal),
        ],
        6,
        1.0,
        true,
    );
    mb.normalize_bottom_center(Some(5.1));
    mb.add_socket("rune_core", Vec3::new(0.0, 2.55, 0.0));
    mb
}

fn build_mossy_fallen_log() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let bark_dark = [0.16, 0.11, 0.075, 1.0];
    let bark_mid = [0.25, 0.17, 0.115, 1.0];
    let heartwood = [0.58, 0.42, 0.24, 1.0];
    let moss_deep = [0.09, 0.22, 0.06, 1.0];
    let moss_lush = [0.18, 0.38, 0.10, 1.0];

    // Fluted gnarled nurse-log trunk (`7` stations, `14` fluted circumferential bark ridges, flat heartwood ends!)
    let stations: [(Vec3, f32); 7] = [
        (Vec3::new(-0.04, 0.34, -2.28), 0.45),
        (Vec3::new(0.02, 0.35, -1.52), 0.41),
        (Vec3::new(0.07, 0.36, -0.62), 0.39),
        (Vec3::new(0.03, 0.35, 0.24), 0.37),
        (Vec3::new(-0.04, 0.33, 1.08), 0.35),
        (Vec3::new(-0.02, 0.31, 1.78), 0.32),
        (Vec3::new(0.02, 0.29, 2.28), 0.29),
    ];
    let sides = 14u32;
    let stride = sides + 1;
    let start_v = mb.verts.len() as u32;
    for (si, &(c, r)) in stations.iter().enumerate() {
        let zf = si as f32 / (stations.len() - 1) as f32;
        for s in 0..=sides {
            let u = s as f32 / sides as f32;
            let ang = u * std::f32::consts::TAU;
            let (sa, ca) = ang.sin_cos();
            let flute = 1.0 + 0.09 * (ang * 7.0 + zf * 4.2).cos() + 0.05 * (ang * 3.0 - zf * 2.5).sin();
            let rx = r * 1.06 * flute;
            let ry = r * 0.88 * flute;
            // Flatten underside slightly so the log beds naturally into forest humus (`0` floating torpedo!)
            let py = (c.y + sa * ry).max(0.02);
            let px = c.x + ca * rx;
            let n = Vec3::new(ca, sa * 1.12 + 0.12 * (ang * 7.0).sin(), 0.06 * (zf - 0.5)).normalize_or_zero();
            let dorsal_moss = ((sa - 0.32) / 0.58).clamp(0.0, 1.0)
                * (0.55 + 0.45 * (zf * 9.5 + ca * 2.0).sin().abs());
            let ridge_t = (0.5 + 0.5 * (ang * 7.0 + zf * 4.2).cos()) * (0.45 + 0.55 * (sa * 0.5 + 0.5));
            let bark_c = [
                bark_dark[0] + (bark_mid[0] - bark_dark[0]) * ridge_t,
                bark_dark[1] + (bark_mid[1] - bark_dark[1]) * ridge_t,
                bark_dark[2] + (bark_mid[2] - bark_dark[2]) * ridge_t,
                1.0,
            ];
            let moss_c = [
                moss_deep[0] + (moss_lush[0] - moss_deep[0]) * ridge_t,
                moss_deep[1] + (moss_lush[1] - moss_deep[1]) * ridge_t,
                moss_deep[2] + (moss_lush[2] - moss_deep[2]) * ridge_t,
                1.0,
            ];
            let col = [
                bark_c[0] + (moss_c[0] - bark_c[0]) * dorsal_moss,
                bark_c[1] + (moss_c[1] - bark_c[1]) * dorsal_moss,
                bark_c[2] + (moss_c[2] - bark_c[2]) * dorsal_moss,
                1.0,
            ];
            mb.verts.push(ProxyVertex {
                position: [px, py, c.z],
                normal: n.to_array(),
                uv: [u * 2.0, zf * 3.0],
                color: col,
            });
        }
    }
    for si in 0..(stations.len() as u32 - 1) {
        let r0 = start_v + si * stride;
        let r1 = r0 + stride;
        for s in 0..sides {
            // Checked outward normal: (p(r1) - p(r0)) x (p(s+1) - p(s)) = (+Z) x (-sin, cos, 0) = (-cos, -sin, 0) -> swap!
            mb.indices.extend_from_slice(&[
                r0 + s, r0 + s + 1, r1 + s,
                r0 + s + 1, r1 + s + 1, r1 + s,
            ]);
        }
    }
    // Warm amber heartwood cut/splintered end-faces (eliminates black sausage capsule caps!)
    for (end_si, nz) in [(0usize, -1.0f32), (stations.len() - 1, 1.0f32)] {
        let (c, _) = stations[end_si];
        let cv = mb.verts.len() as u32;
        mb.verts.push(ProxyVertex {
            position: [c.x, c.y * 0.95, c.z + nz * 0.02],
            normal: [0.0, 0.12, nz],
            uv: [0.5, 0.5],
            color: heartwood,
        });
        let ring = start_v + (end_si as u32) * stride;
        for s in 0..sides {
            if nz < 0.0 {
                mb.indices.extend_from_slice(&[cv, ring + s + 1, ring + s]);
            } else {
                mb.indices.extend_from_slice(&[cv, ring + s, ring + s + 1]);
            }
        }
    }

    // 3 broken weathered branch stubs & lush dorsal moss cushion tufts!
    for &(bz, dir_x, dir_y, r0) in &[
        (-1.15f32, -0.78f32, 0.62f32, 0.11f32),
        (0.35, 0.82, 0.56, 0.095),
        (1.42, -0.68, 0.72, 0.08),
    ] {
        let base = Vec3::new(0.0, 0.42, bz);
        let tip = base + Vec3::new(dir_x, dir_y, 0.14).normalize_or_zero() * 0.44;
        mb.add_lofted_spine(
            &[
                (base, Vec2::splat(r0), bark_dark),
                (base.lerp(tip, 0.7), Vec2::splat(r0 * 0.68), bark_mid),
                (tip, Vec2::splat(r0 * 0.45), heartwood),
            ],
            6,
            1.0,
            true,
        );
    }
    for &(mx, my, mz, sx, sz) in &[
        (0.05f32, 0.69f32, -1.05f32, 0.24f32, 0.42f32),
        (0.02, 0.68, -0.15, 0.26, 0.48),
        (-0.03, 0.64, 0.88, 0.22, 0.40),
    ] {
        mb.add_lofted_spine(
            &[
                (Vec3::new(mx, my - 0.04, mz - sz), Vec2::new(sx * 0.45, 0.03), moss_deep),
                (Vec3::new(mx, my, mz), Vec2::new(sx, 0.075), moss_lush),
                (Vec3::new(mx, my - 0.04, mz + sz), Vec2::new(sx * 0.45, 0.03), moss_deep),
            ],
            8,
            1.0,
            true,
        );
    }

    mb.normalize_bottom_center(Some(0.86));
    mb
}

fn build_forest_fern() -> MeshBuilder {
    let mut mb = MeshBuilder::default();
    let stem_col = [0.08, 0.19, 0.045, 1.0];
    let base_shadow = [0.06, 0.18, 0.035, 1.0];
    let frond_mid = [0.15, 0.38, 0.070, 1.0];
    let frond_tip = [0.26, 0.50, 0.105, 1.0];
    let under_col = [0.10, 0.25, 0.055, 1.0];

    // True pinnate botanical fern: `16` arching rachis stems (`10` outer + `6` inner), each bearing
    // `8` pairs of individual narrow lanceolate pinnae leaflets + apical tip (`0` origami tent sheets or black creases!)
    for tier in 0..2u32 {
        let count = if tier == 0 { 10u32 } else { 6u32 };
        let reach = if tier == 0 { 0.88f32 } else { 0.56f32 };
        let peak_y = if tier == 0 { 0.52f32 } else { 0.68f32 };
        let tip_y = if tier == 0 { 0.22f32 } else { 0.48f32 };
        let max_pinna_len = if tier == 0 { 0.22f32 } else { 0.15f32 };

        for f in 0..count {
            let yaw = (f as f32 / count as f32) * std::f32::consts::TAU
                + (tier as f32) * 0.44
                + ((f * 7 + tier * 3) as f32).sin() * 0.14;
            let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
            let side = Vec3::new(-dir.z, 0.0, dir.x);

            let spine_at = |t: f32| -> Vec3 {
                let r = reach * t;
                let y = 0.05 + peak_y * (t * std::f32::consts::PI * 0.76).sin() - (1.0 - tip_y) * t * t * 0.34;
                dir * r + Vec3::Y * y.max(0.04)
            };

            // 1. Slender curved dark-green rachis stem
            mb.add_lofted_spine(
                &[
                    (spine_at(0.0), Vec2::splat(0.011), stem_col),
                    (spine_at(0.35), Vec2::splat(0.008), stem_col),
                    (spine_at(0.70), Vec2::splat(0.005), frond_mid),
                    (spine_at(1.0), Vec2::splat(0.002), frond_tip),
                ],
                4,
                1.0,
                false,
            );

            // 2. Push a single double-sided lanceolate pinna leaflet with guaranteed upward CCW winding
            let mut push_pinna = |p_root: Vec3, p_dir: Vec3, plen: f32, pwid: f32, shade_t: f32| {
                let ortho = Vec3::new(-p_dir.z, 0.0, p_dir.x).normalize_or_zero();
                let p_mid_l = p_root + p_dir * (plen * 0.36) - ortho * pwid + Vec3::Y * (pwid * 0.22);
                let p_mid_r = p_root + p_dir * (plen * 0.36) + ortho * pwid + Vec3::Y * (pwid * 0.22);
                let p_tip = p_root + p_dir * plen - Vec3::Y * (plen * 0.08);

                let c_base = [
                    base_shadow[0] + (frond_mid[0] - base_shadow[0]) * shade_t,
                    base_shadow[1] + (frond_mid[1] - base_shadow[1]) * shade_t,
                    base_shadow[2] + (frond_mid[2] - base_shadow[2]) * shade_t,
                    1.0,
                ];
                let c_tip = [
                    frond_mid[0] + (frond_tip[0] - frond_mid[0]) * shade_t,
                    frond_mid[1] + (frond_tip[1] - frond_mid[1]) * shade_t,
                    frond_mid[2] + (frond_tip[2] - frond_mid[2]) * shade_t,
                    1.0,
                ];
                let n_top = (Vec3::Y * 0.88 + dir * 0.24 + p_dir * 0.22).normalize_or_zero();
                let n_bot = (Vec3::Y * 0.52 + p_dir * 0.36 - dir * 0.12).normalize_or_zero();

                let bv = mb.verts.len() as u32;
                for (pt, col, uv) in [
                    (p_root, c_base, [0.5f32, 0.0f32]),
                    (p_mid_l, c_base, [0.0, 0.4]),
                    (p_mid_r, c_base, [1.0, 0.4]),
                    (p_tip, c_tip, [0.5, 1.0]),
                ] {
                    mb.verts.push(ProxyVertex {
                        position: pt.to_array(),
                        normal: n_top.to_array(),
                        uv,
                        color: col,
                    });
                }
                for (pt, uv) in [
                    (p_root - Vec3::Y * 0.003, [0.5f32, 0.0f32]),
                    (p_mid_l - Vec3::Y * 0.003, [0.0, 0.4]),
                    (p_mid_r - Vec3::Y * 0.003, [1.0, 0.4]),
                    (p_tip - Vec3::Y * 0.003, [0.5, 1.0]),
                ] {
                    mb.verts.push(ProxyVertex {
                        position: pt.to_array(),
                        normal: n_bot.to_array(),
                        uv,
                        color: under_col,
                    });
                }
                let flip = (p_mid_l - p_root).cross(p_mid_r - p_root).y < 0.0;
                if !flip {
                    mb.indices.extend_from_slice(&[
                        bv, bv + 1, bv + 2, bv + 1, bv + 3, bv + 2,
                        bv + 4, bv + 6, bv + 5, bv + 5, bv + 6, bv + 7,
                    ]);
                } else {
                    mb.indices.extend_from_slice(&[
                        bv, bv + 2, bv + 1, bv + 2, bv + 3, bv + 1,
                        bv + 4, bv + 5, bv + 6, bv + 6, bv + 5, bv + 7,
                    ]);
                }
            };

            let pairs = 8u32;
            for pi in 0..pairs {
                let pf = (pi as f32 + 0.5) / (pairs as f32);
                let t = 0.14 + pf * 0.78;
                let root_p = spine_at(t);
                let tang = (spine_at((t + 0.05).min(1.0)) - spine_at((t - 0.05).max(0.0))).normalize_or_zero();
                let env = (pf * std::f32::consts::PI).sin().powf(0.58) * (1.08 - 0.35 * pf);
                let plen = (max_pinna_len * env).max(0.055);
                let pwid = plen * 0.21;
                for &sgn in &[-1.0f32, 1.0] {
                    let p_dir = (side * sgn * 0.84 + tang * 0.50 + Vec3::Y * 0.14).normalize_or_zero();
                    push_pinna(root_p, p_dir, plen, pwid, t.powf(0.75));
                }
            }
            // Terminal apical leaflet
            let tip_root = spine_at(0.92);
            let tip_tang = (spine_at(1.0) - tip_root).normalize_or_zero();
            push_pinna(tip_root, tip_tang, max_pinna_len * 0.48, max_pinna_len * 0.12, 1.0);
        }
    }

    // 4 curled central fiddlehead shoots
    for fh in 0..4 {
        let ang = (fh as f32) * std::f32::consts::FRAC_PI_2 + 0.3;
        let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
        mb.add_lofted_spine(
            &[
                (Vec3::new(0.0, 0.02, 0.0), Vec2::splat(0.016), base_shadow),
                (dir * 0.05 + Vec3::new(0.0, 0.28, 0.0), Vec2::splat(0.012), frond_mid),
                (dir * 0.09 + Vec3::new(0.0, 0.42, 0.0), Vec2::splat(0.022), frond_tip),
            ],
            6,
            1.0,
            true,
        );
    }
    mb.normalize_bottom_center(Some(0.86));
    mb
}

fn build_botanical_hero(preset: BotanicalTreePreset, height_m: f32, seed: u64) -> MeshBuilder {
    let dag = cook_botanical_tree_dag(preset, height_m, seed).expect("cook hero tree");
    let mut mb = MeshBuilder {
        verts: dag.hero_mesh.vertices,
        indices: dag.hero_mesh.indices,
        sockets: Vec::new(),
    };
    mb.normalize_bottom_center(Some(height_m));
    mb
}

fn copy_shared_cc0_textures(raw_root: &Path, sample_root: &Path) {
    let sets = [
        "pine_bark",
        "forrest_ground_01",
        "rock_face_03",
        "weathered_planks",
        "cobblestone_floor_01",
        "gravel_stones",
    ];
    for set in sets {
        let src_dir = raw_root.join("textures").join(set);
        let dst_dir = sample_root.join("assets").join("textures").join(set);
        fs::create_dir_all(&dst_dir).expect("create sample tex dir");
        for ext_name in [
            format!("{set}_diff_1k.jpg"),
            format!("{set}_nor_gl_1k.jpg"),
            format!("{set}_arm_1k.jpg"),
        ] {
            let s = src_dir.join(&ext_name);
            let d = dst_dir.join(&ext_name);
            if s.is_file() {
                fs::copy(&s, &d).expect("copy CC0 texture");
            }
        }
    }
}

fn main() {
    let ws_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();
    let raw_root = ws_root.join(".sag_cache").join("cc0_raw");
    let kovir_root = ws_root.join("samples").join("kovir_outpost_fps");
    let woods_root = ws_root.join("samples").join("whispering_woods");

    copy_shared_cc0_textures(&raw_root, &kovir_root);
    copy_shared_cc0_textures(&raw_root, &woods_root);

    // Import & normalize real CC0 3D models (`boulder_01`, `tree_stump_01`, `Fox.glb`, `Lantern.glb`)
    let (boulder_kovir, boulder_emb) = import_cc0_to_builder(
        &raw_root.join("models/boulder_01/boulder_01_1k.gltf"),
        2.35,
        false,
        &[],
    );
    let (boulder_woods, _) = import_cc0_to_builder(
        &raw_root.join("models/boulder_01/boulder_01_1k.gltf"),
        2.65,
        false,
        &[],
    );
    let (stump_mb, stump_emb) = import_cc0_to_builder(
        &raw_root.join("models/tree_stump_01/tree_stump_01_1k.gltf"),
        1.15,
        false,
        &[],
    );
    let (fox_mb, fox_emb) = import_cc0_to_builder(
        &raw_root.join("khronos/Fox.glb"),
        0.68,
        true,
        &[("head_look", Vec3::new(0.0, 0.56, -0.38))],
    );
    let (lantern_mb, lantern_emb) = import_cc0_to_builder(
        &raw_root.join("khronos/Lantern.glb"),
        2.45,
        false,
        &[("flame_tip", Vec3::new(0.0, 1.85, 0.0))],
    );

    // -----------------------------------------------------------------------
    // 1. Bake `samples/kovir_outpost_fps` Object Bundles
    // -----------------------------------------------------------------------
    emit_bundle(
        &kovir_root,
        "kovir_ranger",
        "Kovir Frontier Ranger",
        "slot://char/kovir_ranger",
        SemanticRole::Character,
        ColliderSpec::Capsule {
            radius: 0.4,
            half_height: 0.52,
        },
        vec!["movement", "dash", "combat"],
        &build_humanoid_warrior(false, true),
        0.12,
        0.68,
        [0.0; 3],
        None,
        None,
        Some(("footstep", AudioFallbackSynth::Footstep, -7.0, 20.0)),
    );
    emit_bundle(
        &kovir_root,
        "outpost_sentinel",
        "Outpost Halberdier Sentinel",
        "slot://enemy/outpost_sentinel",
        SemanticRole::Character,
        ColliderSpec::Capsule {
            radius: 0.45,
            half_height: 0.55,
        },
        vec!["combat"],
        &build_humanoid_warrior(true, false),
        0.48,
        0.42,
        [0.0; 3],
        None,
        None,
        Some(("clang", AudioFallbackSynth::MetalClang, -4.0, 28.0)),
    );
    emit_bundle(
        &kovir_root,
        "kovir_watchtower",
        "Kovir Timber Watchtower",
        "slot://env/kovir_watchtower",
        SemanticRole::Environment,
        ColliderSpec::Box {
            half_extents: [2.25, 6.4, 2.25],
        },
        vec![],
        &build_kovir_watchtower(),
        0.04,
        0.78,
        [0.0; 3],
        Some(("weathered_planks", 1.8)),
        None,
        None,
    );
    emit_bundle(
        &kovir_root,
        "fortified_gatehouse",
        "Fortified Pass Gatehouse",
        "slot://env/fortified_gatehouse",
        SemanticRole::Environment,
        ColliderSpec::None, // Pass archway stays open for traversal while flank bastions frame the road!
        vec![],
        &build_fortified_gatehouse(),
        0.05,
        0.76,
        [0.0; 3],
        Some(("rock_face_03", 1.6)),
        None,
        None,
    );
    emit_bundle(
        &kovir_root,
        "stone_bridge_wall",
        "Alpine Stone Parapet Wall",
        "slot://cover/stone_bridge_wall",
        SemanticRole::Cover,
        ColliderSpec::Box {
            half_extents: [3.0, 1.2, 0.65],
        },
        vec![],
        &build_stone_bridge_wall(),
        0.04,
        0.78,
        [0.0; 3],
        Some(("cobblestone_floor_01", 2.0)),
        None,
        None,
    );
    emit_bundle(
        &kovir_root,
        "torch_brazier",
        "Iron Torch Brazier",
        "slot://hazard/torch_brazier",
        SemanticRole::Hazard,
        ColliderSpec::Cylinder {
            radius: 0.42,
            half_height: 0.8,
        },
        vec![],
        &build_torch_brazier(),
        0.55,
        0.44,
        [3.2, 1.35, 0.28],
        None,
        None,
        Some(("fire_hum", AudioFallbackSynth::PortalHum, -10.0, 18.0)),
    );
    emit_bundle(
        &kovir_root,
        "iron_lantern",
        "Kovir Wrought-Iron Lantern",
        "slot://prop/iron_lantern",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.35,
            half_height: 1.2,
        },
        vec![],
        &lantern_mb,
        0.55,
        0.45,
        [0.06, 0.04, 0.01],
        None,
        Some(&lantern_emb),
        None,
    );
    emit_bundle(
        &kovir_root,
        "alpine_boulder",
        "Photogrammetry Alpine Boulder",
        "slot://cover/alpine_boulder",
        SemanticRole::Cover,
        ColliderSpec::ConvexHull,
        vec![],
        &boulder_kovir,
        0.02,
        0.84,
        [0.0; 3],
        None,
        Some(&boulder_emb),
        None,
    );
    emit_bundle(
        &kovir_root,
        "felled_stump",
        "Photogrammetry Felled Pine Stump",
        "slot://cover/felled_stump",
        SemanticRole::Cover,
        ColliderSpec::Cylinder {
            radius: 0.55,
            half_height: 0.58,
        },
        vec![],
        &stump_mb,
        0.02,
        0.86,
        [0.0; 3],
        None,
        Some(&stump_emb),
        None,
    );
    emit_bundle(
        &kovir_root,
        "supply_crate",
        "Quartermaster Supply Crate",
        "slot://cover/supply_crate",
        SemanticRole::Cover,
        ColliderSpec::Box {
            half_extents: [0.55, 0.52, 0.55],
        },
        vec![],
        &build_supply_crate(),
        0.08,
        0.74,
        [0.0; 3],
        Some(("weathered_planks", 1.5)),
        None,
        None,
    );
    emit_bundle(
        &kovir_root,
        "rune_target",
        "Destructible Kovir Rune Target",
        "slot://interactive/rune_target",
        SemanticRole::Interactive,
        ColliderSpec::Box {
            half_extents: [0.52, 1.02, 0.35],
        },
        vec!["combat"],
        &build_rune_target(),
        0.18,
        0.58,
        [0.35, 2.2, 2.6],
        Some(("weathered_planks", 1.2)),
        None,
        Some(("hit", AudioFallbackSynth::MetalClang, -3.0, 30.0)),
    );
    emit_bundle(
        &kovir_root,
        "repeating_crossbow",
        "Kovir Repeating Crossbow",
        "slot://weapon/repeating_crossbow",
        SemanticRole::Environment,
        ColliderSpec::None,
        vec!["combat"],
        &build_repeating_crossbow(),
        0.28,
        0.38,
        [0.35, 2.4, 2.8],
        None,
        None,
        Some(("bolt", AudioFallbackSynth::LaserZap, -3.0, 36.0)),
    );
    emit_bundle(
        &kovir_root,
        "forest_fern",
        "Alpine Woodland Fern Cluster",
        "slot://foliage/forest_fern",
        SemanticRole::Environment,
        ColliderSpec::None,
        vec![],
        &build_forest_fern(),
        0.02,
        0.78,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &kovir_root,
        "mossy_fallen_log",
        "Mossy Fallen Nurse Log",
        "slot://cover/mossy_fallen_log",
        SemanticRole::Cover,
        ColliderSpec::Box {
            half_extents: [0.48, 0.45, 2.3],
        },
        vec![],
        &build_mossy_fallen_log(),
        0.02,
        0.84,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &kovir_root,
        "hero_alpine_spruce",
        "Hero Kovir Alpine Spruce",
        "slot://foliage/hero_alpine_spruce",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.45,
            half_height: 4.0,
        },
        vec![],
        &build_botanical_hero(BotanicalTreePreset::AlpineSpruce, 19.5, 2026),
        0.02,
        0.84,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &kovir_root,
        "hero_mountain_pine",
        "Hero Kovir Mountain Pine",
        "slot://foliage/hero_mountain_pine",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.42,
            half_height: 3.8,
        },
        vec![],
        &build_botanical_hero(BotanicalTreePreset::HighlandPine, 18.5, 2027),
        0.02,
        0.84,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &kovir_root,
        "hero_silver_birch",
        "Hero Alpine Silver Birch",
        "slot://foliage/hero_silver_birch",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.32,
            half_height: 3.5,
        },
        vec![],
        &build_botanical_hero(BotanicalTreePreset::SilverBirch, 15.0, 2029),
        0.02,
        0.82,
        [0.0; 3],
        None,
        None,
        None,
    );

    // -----------------------------------------------------------------------
    // 2. Bake `samples/whispering_woods` Object Bundles
    // -----------------------------------------------------------------------
    emit_bundle(
        &woods_root,
        "forest_wanderer",
        "Woodland Explorer",
        "slot://char/forest_wanderer",
        SemanticRole::Character,
        ColliderSpec::Capsule {
            radius: 0.4,
            half_height: 0.52,
        },
        vec!["movement", "dash"],
        &build_humanoid_warrior(false, false),
        0.08,
        0.72,
        [0.0; 3],
        None,
        None,
        Some(("footstep", AudioFallbackSynth::Footstep, -8.0, 18.0)),
    );
    emit_bundle(
        &woods_root,
        "red_stag",
        "Old-Growth Red Stag",
        "slot://wildlife/red_stag",
        SemanticRole::Character,
        ColliderSpec::Capsule {
            radius: 0.48,
            half_height: 0.55,
        },
        vec!["wildlife"],
        &build_red_stag(),
        0.03,
        0.76,
        [0.0; 3],
        None,
        None,
        Some(("hoof", AudioFallbackSynth::Footstep, -9.0, 24.0)),
    );
    emit_bundle(
        &woods_root,
        "red_fox",
        "CC0 Woodland Red Fox",
        "slot://wildlife/red_fox",
        SemanticRole::Character,
        ColliderSpec::Capsule {
            radius: 0.25,
            half_height: 0.25,
        },
        vec!["wildlife"],
        &fox_mb,
        0.02,
        0.78,
        [0.0; 3],
        None,
        Some(&fox_emb),
        None,
    );
    emit_bundle(
        &woods_root,
        "timber_wolf",
        "Prowling Timber Wolf",
        "slot://wildlife/timber_wolf",
        SemanticRole::Character,
        ColliderSpec::Capsule {
            radius: 0.35,
            half_height: 0.35,
        },
        vec!["wildlife"],
        &build_timber_wolf(),
        0.03,
        0.80,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &woods_root,
        "forest_hawk",
        "Soaring Red-Tailed Forest Hawk",
        "slot://wildlife/forest_hawk",
        SemanticRole::Environment,
        ColliderSpec::None,
        vec!["wildlife"],
        &build_forest_hawk(),
        0.04,
        0.72,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &woods_root,
        "waystone_shrine",
        "Ancient Mossy Waystone Shrine",
        "slot://goal/waystone_shrine",
        SemanticRole::Interactive,
        ColliderSpec::Box {
            half_extents: [1.85, 2.55, 1.85],
        },
        vec![],
        &build_waystone_shrine(),
        0.08,
        0.68,
        [0.35, 2.4, 2.0],
        Some(("rock_face_03", 1.5)),
        None,
        Some(("hum", AudioFallbackSynth::PortalHum, -8.0, 32.0)),
    );
    emit_bundle(
        &woods_root,
        "mossy_boulder",
        "Photogrammetry Glade Boulder",
        "slot://cover/mossy_boulder",
        SemanticRole::Cover,
        ColliderSpec::ConvexHull,
        vec![],
        &boulder_woods,
        0.02,
        0.84,
        [0.0; 3],
        None,
        Some(&boulder_emb),
        None,
    );
    emit_bundle(
        &woods_root,
        "mossy_stump",
        "Photogrammetry Ancient Stump",
        "slot://prop/mossy_stump",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.58,
            half_height: 0.60,
        },
        vec![],
        &stump_mb,
        0.02,
        0.86,
        [0.0; 3],
        None,
        Some(&stump_emb),
        None,
    );
    emit_bundle(
        &woods_root,
        "trail_lantern",
        "CC0 Shrine Trail Lantern",
        "slot://prop/trail_lantern",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.35,
            half_height: 1.15,
        },
        vec![],
        &lantern_mb,
        0.55,
        0.45,
        [0.06, 0.04, 0.01],
        None,
        Some(&lantern_emb),
        None,
    );
    emit_bundle(
        &woods_root,
        "mossy_fallen_log",
        "Mossy Fallen Nurse Log",
        "slot://cover/mossy_fallen_log",
        SemanticRole::Cover,
        ColliderSpec::Box {
            half_extents: [0.48, 0.45, 2.3],
        },
        vec![],
        &build_mossy_fallen_log(),
        0.02,
        0.84,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &woods_root,
        "forest_fern",
        "Sunlit Woodland Fern Cluster",
        "slot://foliage/forest_fern",
        SemanticRole::Environment,
        ColliderSpec::None,
        vec![],
        &build_forest_fern(),
        0.02,
        0.78,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &woods_root,
        "ancient_mossy_oak",
        "Hero Ancient Broadleaf Oak",
        "slot://foliage/ancient_mossy_oak",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.65,
            half_height: 4.5,
        },
        vec![],
        &build_botanical_hero(BotanicalTreePreset::BroadleafOak, 18.5, 2028),
        0.02,
        0.84,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &woods_root,
        "alpine_spruce",
        "Hero Valley Spruce",
        "slot://foliage/alpine_spruce",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.45,
            half_height: 4.5,
        },
        vec![],
        &build_botanical_hero(BotanicalTreePreset::AlpineSpruce, 21.5, 2026),
        0.02,
        0.84,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &woods_root,
        "mountain_pine",
        "Hero Ridge Mountain Pine",
        "slot://foliage/mountain_pine",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.42,
            half_height: 4.0,
        },
        vec![],
        &build_botanical_hero(BotanicalTreePreset::HighlandPine, 19.5, 3104),
        0.02,
        0.84,
        [0.0; 3],
        None,
        None,
        None,
    );
    emit_bundle(
        &woods_root,
        "silver_birch",
        "Hero Sunlit Silver Birch",
        "slot://foliage/silver_birch",
        SemanticRole::Environment,
        ColliderSpec::Cylinder {
            radius: 0.30,
            half_height: 3.5,
        },
        vec![],
        &build_botanical_hero(BotanicalTreePreset::SilverBirch, 16.0, 2029),
        0.02,
        0.82,
        [0.0; 3],
        None,
        None,
        None,
    );

    println!("Successfully baked all 30 Wave 3 CC0 + procedural .glb object bundles!");
}
