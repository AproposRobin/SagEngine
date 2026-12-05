//! Asset Cooker: De-interleaved `28 B/vtx` `.sagmesh` (MikkTSpace tangents + 4 `meshopt` LODs),
//! `.sagtex` KTX2 / Mip-Chain cooker, glTF 2.0 PBR Material & `Quat` Socket importer, and
//! `100 ms`-debounced non-blocking `BackgroundAssetCooker` (`TDD-005` §1, §3, §6).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use crossbeam_channel::{Receiver, Sender};
use glam::{Mat3, Mat4, Vec2, Vec3};
use half::f16;
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::cas::{AssetHandle, AssetId, CasStore};
use crate::error::AssetError;
use crate::mesh::{MeshData, ProxyVertex};
use crate::object_bundle::{AlphaMode, MaterialSlot, PbrFactors, SocketTransform};
use crate::slots::{Aabb, AssetSource};

const SAGMESH_MAGIC: &[u8; 8] = b"SAGMSH02";
const SAGTEX_MAGIC: &[u8; 8] = b"SAGTEX02";

/// Stream 0 (`16` bytes/vertex): AABB-normalized `unorm16x4` position + `f16x2` UV (`TDD-005` §3).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct PositionUvVertex {
    pub pos_unorm16x4: [u16; 4],
    pub uv_f16x2: [u16; 2],
    pub uv2_f16x2: [u16; 2],
}

/// Stream 1 (`12` bytes/vertex): octahedral `snorm16x2` normal, octahedral `snorm16x2` MikkTSpace
/// tangent (with bit-0 encoding handedness sign), and `unorm8x4` vertex color (`TDD-005` §3).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ShadingAttrVertex {
    pub oct_normal_snorm16x2: [i16; 2],
    pub oct_tangent_snorm16x2: [i16; 2],
    pub color_unorm8x4: [u8; 4],
}

const _: () = assert!(std::mem::size_of::<PositionUvVertex>() == 16);
const _: () = assert!(std::mem::size_of::<ShadingAttrVertex>() == 12);
const _: () =
    assert!(std::mem::size_of::<PositionUvVertex>() + std::mem::size_of::<ShadingAttrVertex>() == 28);

/// Index buffer slice for a single `meshopt` Level-of-Detail (`LOD0..LOD3`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct LodSlice {
    pub index_offset: u32,
    pub index_count: u32,
    pub max_error: f32,
}

/// Cooked content-addressed `.sagmesh` asset (`28 B/vtx` + 4 `meshopt` LODs).
#[derive(Clone, Debug, PartialEq)]
pub struct CookedMesh {
    pub asset_id: AssetId,
    pub bounds: Aabb,
    pub pos_uv_stream: Vec<PositionUvVertex>,
    pub shading_stream: Vec<ShadingAttrVertex>,
    pub indices: Vec<u32>,
    pub lods: [LodSlice; 4],
    pub sockets: BTreeMap<String, SocketTransform>,
}

impl CookedMesh {
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.pos_uv_stream.len()
    }

    #[inline]
    pub fn lod0_triangle_count(&self) -> u32 {
        self.lods[0].index_count / 3
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        self.pos_uv_stream.len() * 16 + self.shading_stream.len() * 12 + self.indices.len() * 4
    }

    /// Encodes this cooked mesh into deterministic `.sagmesh` binary bytes.
    pub fn to_sagmesh_bytes(&self) -> Vec<u8> {
        let vtx_count = self.pos_uv_stream.len() as u32;
        let idx_count = self.indices.len() as u32;
        let mut out = Vec::with_capacity(128 + self.byte_size());
        out.extend_from_slice(SAGMESH_MAGIC);
        out.extend_from_slice(&self.asset_id.0.to_le_bytes());
        for f in self.bounds.min {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in self.bounds.max {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&vtx_count.to_le_bytes());
        out.extend_from_slice(&idx_count.to_le_bytes());
        for lod in &self.lods {
            out.extend_from_slice(&lod.index_offset.to_le_bytes());
            out.extend_from_slice(&lod.index_count.to_le_bytes());
            out.extend_from_slice(&lod.max_error.to_le_bytes());
        }
        out.extend_from_slice(&(self.sockets.len() as u32).to_le_bytes());
        for (name, xf) in &self.sockets {
            let nb = name.as_bytes();
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(nb);
            for f in xf.translation.to_array() {
                out.extend_from_slice(&f.to_le_bytes());
            }
            for f in xf.rotation.to_array() {
                out.extend_from_slice(&f.to_le_bytes());
            }
            for f in xf.scale.to_array() {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        out.extend_from_slice(bytemuck::cast_slice(&self.pos_uv_stream));
        out.extend_from_slice(bytemuck::cast_slice(&self.shading_stream));
        out.extend_from_slice(bytemuck::cast_slice(&self.indices));
        out
    }

    /// Decodes a `.sagmesh` binary payload back into a [`CookedMesh`].
    pub fn from_sagmesh_bytes(data: &[u8]) -> Result<Self, AssetError> {
        // Fixed header up to socket count: 8 + 16 + 24 + 8 + 48 + 4 = 108 bytes
        if data.len() < 108 || &data[..8] != SAGMESH_MAGIC {
            return Err(AssetError::UnsupportedFormat(
                "invalid .sagmesh header".to_string(),
            ));
        }
        let mut cursor = 8usize;
        let read_u32 = |buf: &[u8], off: &mut usize| -> Result<u32, AssetError> {
            if *off + 4 > buf.len() {
                return Err(AssetError::UnsupportedFormat("truncated .sagmesh".into()));
            }
            let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
            *off += 4;
            Ok(v)
        };
        let read_f32 = |buf: &[u8], off: &mut usize| -> Result<f32, AssetError> {
            Ok(f32::from_bits(read_u32(buf, off)?))
        };

        let mut id_raw = [0u8; 16];
        id_raw.copy_from_slice(&data[cursor..cursor + 16]);
        let asset_id = AssetId(u128::from_le_bytes(id_raw));
        cursor += 16;

        let min = [
            read_f32(data, &mut cursor)?,
            read_f32(data, &mut cursor)?,
            read_f32(data, &mut cursor)?,
        ];
        let max = [
            read_f32(data, &mut cursor)?,
            read_f32(data, &mut cursor)?,
            read_f32(data, &mut cursor)?,
        ];
        let vtx_count = read_u32(data, &mut cursor)? as usize;
        let idx_count = read_u32(data, &mut cursor)? as usize;

        let mut lods = [LodSlice::default(); 4];
        for lod in &mut lods {
            lod.index_offset = read_u32(data, &mut cursor)?;
            lod.index_count = read_u32(data, &mut cursor)?;
            lod.max_error = read_f32(data, &mut cursor)?;
        }

        let socket_count = read_u32(data, &mut cursor)? as usize;
        let mut sockets = BTreeMap::new();
        for _ in 0..socket_count {
            if cursor + 2 > data.len() {
                return Err(AssetError::UnsupportedFormat("truncated socket name".into()));
            }
            let nlen = u16::from_le_bytes([data[cursor], data[cursor + 1]]) as usize;
            cursor += 2;
            if cursor + nlen + 40 > data.len() {
                return Err(AssetError::UnsupportedFormat("truncated socket body".into()));
            }
            let name = String::from_utf8_lossy(&data[cursor..cursor + nlen]).into_owned();
            cursor += nlen;
            let translation = Vec3::new(
                read_f32(data, &mut cursor)?,
                read_f32(data, &mut cursor)?,
                read_f32(data, &mut cursor)?,
            );
            let rotation = glam::Quat::from_xyzw(
                read_f32(data, &mut cursor)?,
                read_f32(data, &mut cursor)?,
                read_f32(data, &mut cursor)?,
                read_f32(data, &mut cursor)?,
            );
            let scale = Vec3::new(
                read_f32(data, &mut cursor)?,
                read_f32(data, &mut cursor)?,
                read_f32(data, &mut cursor)?,
            );
            sockets.insert(
                name,
                SocketTransform {
                    translation,
                    rotation,
                    scale,
                },
            );
        }

        let pos_bytes = vtx_count.saturating_mul(16);
        let shd_bytes = vtx_count.saturating_mul(12);
        let idx_bytes = idx_count.saturating_mul(4);
        if cursor + pos_bytes + shd_bytes + idx_bytes > data.len() {
            return Err(AssetError::UnsupportedFormat(
                "truncated .sagmesh vertex/index streams".into(),
            ));
        }

        let mut pos_uv_stream = vec![PositionUvVertex::default(); vtx_count];
        bytemuck::cast_slice_mut(&mut pos_uv_stream)
            .copy_from_slice(&data[cursor..cursor + pos_bytes]);
        cursor += pos_bytes;

        let mut shading_stream = vec![ShadingAttrVertex::default(); vtx_count];
        bytemuck::cast_slice_mut(&mut shading_stream)
            .copy_from_slice(&data[cursor..cursor + shd_bytes]);
        cursor += shd_bytes;

        let mut indices = vec![0u32; idx_count];
        bytemuck::cast_slice_mut(&mut indices).copy_from_slice(&data[cursor..cursor + idx_bytes]);

        Ok(Self {
            asset_id,
            bounds: Aabb::new(min, max),
            pos_uv_stream,
            shading_stream,
            indices,
            lods,
            sockets,
        })
    }
}

/// Encodes a unit 3D vector into octahedral `snorm16x2` (`[-32767, 32767]`).
#[inline]
pub fn encode_oct_snorm16x2(v: Vec3) -> [i16; 2] {
    let n = v.normalize_or_zero();
    let inv_l1 = 1.0 / (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-8);
    let mut ox = n.x * inv_l1;
    let mut oy = n.y * inv_l1;
    if n.z < 0.0 {
        let tx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ty = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = tx;
        oy = ty;
    }
    let sx = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    let sy = (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    [sx, sy]
}

/// Decodes an octahedral `snorm16x2` pair back to a unit `Vec3`.
#[inline]
pub fn decode_oct_snorm16x2(oct: [i16; 2]) -> Vec3 {
    let mut x = (oct[0] as f32) / 32767.0;
    let mut y = (oct[1] as f32) / 32767.0;
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let tx = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        let ty = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        x = tx;
        y = ty;
    }
    Vec3::new(x, y, z).normalize_or_zero()
}

fn orthonormal_tangent_fallback(normal: Vec3) -> [f32; 4] {
    let n = normal.normalize_or_zero();
    let axis = if n.y.abs() < 0.999 { Vec3::Y } else { Vec3::X };
    let t = axis.cross(n).normalize_or_zero();
    [t.x, t.y, t.z, 1.0]
}

/// Cooks a CPU [`MeshData`] into a quantized `28 B/vtx` [`CookedMesh`] with MikkTSpace-compatible
/// tangents (`meshopt::TangentOptions::Compatible`), vertex cache optimization, and 4 `meshopt` LODs!
pub fn cook_mesh_data(mesh: &MeshData) -> Result<CookedMesh, AssetError> {
    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        return Err(AssetError::EmptyMesh("cannot cook empty MeshData".into()));
    }

    let vtx_count = mesh.vertices.len();
    let mut positions = Vec::with_capacity(vtx_count);
    let mut normals = Vec::with_capacity(vtx_count);
    let mut uvs = Vec::with_capacity(vtx_count);
    for v in &mesh.vertices {
        positions.push(v.position);
        let n = Vec3::from(v.normal).normalize_or_zero();
        normals.push(if n.length_squared() > 1e-8 {
            n.to_array()
        } else {
            [0.0, 1.0, 0.0]
        });
        uvs.push(v.uv);
    }

    // Optimize LOD0 index ordering for GPU post-transform vertex cache.
    let lod0_indices = meshopt::optimize_vertex_cache(&mesh.indices, vtx_count);

    // Compute MikkTSpace-compatible per-corner tangents via `meshopt` and accumulate per-vertex!
    let corner_tangents = meshopt::generate_tangents(
        Some(&lod0_indices),
        &positions,
        &normals,
        &uvs,
        meshopt::TangentOptions::Compatible,
    );
    let mut vtx_tan_accum = vec![[0.0f32; 4]; vtx_count];
    for (corner_idx, &v_idx) in lod0_indices.iter().enumerate() {
        let vi = v_idx as usize;
        if vi < vtx_count {
            let ct = corner_tangents[corner_idx];
            vtx_tan_accum[vi][0] += ct[0];
            vtx_tan_accum[vi][1] += ct[1];
            vtx_tan_accum[vi][2] += ct[2];
            vtx_tan_accum[vi][3] += ct[3];
        }
    }

    // Build 4 `meshopt` LOD slices (`100%`, `50%`, `25%`, `12.5%`).
    let pos_bytes: &[u8] = bytemuck::cast_slice(&positions);
    let adapter =
        meshopt::VertexDataAdapter::new(pos_bytes, std::mem::size_of::<[f32; 3]>(), 0)
            .map_err(|e| AssetError::UnsupportedFormat(format!("meshopt adapter error: {e}")))?;

    let mut combined_indices = Vec::with_capacity(lod0_indices.len() * 2);
    let mut lods = [LodSlice::default(); 4];
    lods[0] = LodSlice {
        index_offset: 0,
        index_count: lod0_indices.len() as u32,
        max_error: 0.0,
    };
    combined_indices.extend_from_slice(&lod0_indices);

    let ratios = [(0.50f32, 0.02f32), (0.25f32, 0.06f32), (0.125f32, 0.15f32)];
    for (lod_i, &(ratio, target_err)) in ratios.iter().enumerate() {
        let raw_target = ((lod0_indices.len() as f32) * ratio) as usize;
        let target_indices = ((raw_target / 3) * 3).max(3).min(lod0_indices.len());
        let mut res_err = 0.0f32;
        let simplified = meshopt::simplify(
            &lod0_indices,
            &adapter,
            target_indices,
            target_err,
            meshopt::SimplifyOptions::LockBorder,
            Some(&mut res_err),
        );
        let chosen = if simplified.len() >= 3 {
            meshopt::optimize_vertex_cache(&simplified, vtx_count)
        } else {
            lod0_indices.clone()
        };
        let offset = combined_indices.len() as u32;
        let count = chosen.len() as u32;
        combined_indices.extend_from_slice(&chosen);
        lods[lod_i + 1] = LodSlice {
            index_offset: offset,
            index_count: count,
            max_error: res_err,
        };
    }

    // Quantize into `PositionUvVertex` (16B) + `ShadingAttrVertex` (12B).
    let bounds = Aabb::from_points(positions.iter());
    let ext = bounds.extents();
    let inv_ext = [
        if ext[0].abs() > 1e-7 { 1.0 / ext[0] } else { 0.0 },
        if ext[1].abs() > 1e-7 { 1.0 / ext[1] } else { 0.0 },
        if ext[2].abs() > 1e-7 { 1.0 / ext[2] } else { 0.0 },
    ];

    let mut pos_uv_stream = Vec::with_capacity(vtx_count);
    let mut shading_stream = Vec::with_capacity(vtx_count);

    for i in 0..vtx_count {
        let p = positions[i];
        let nx = ((p[0] - bounds.min[0]) * inv_ext[0]).clamp(0.0, 1.0);
        let ny = ((p[1] - bounds.min[1]) * inv_ext[1]).clamp(0.0, 1.0);
        let nz = ((p[2] - bounds.min[2]) * inv_ext[2]).clamp(0.0, 1.0);

        let uv = uvs[i];
        pos_uv_stream.push(PositionUvVertex {
            pos_unorm16x4: [
                (nx * 65535.0).round() as u16,
                (ny * 65535.0).round() as u16,
                (nz * 65535.0).round() as u16,
                65535,
            ],
            uv_f16x2: [
                f16::from_f32(uv[0]).to_bits(),
                f16::from_f32(uv[1]).to_bits(),
            ],
            uv2_f16x2: [0, 0],
        });

        let n_vec = Vec3::from(normals[i]).normalize_or_zero();
        let oct_n = encode_oct_snorm16x2(n_vec);

        let acc = vtx_tan_accum[i];
        let t_raw = Vec3::new(acc[0], acc[1], acc[2]);
        let (t_unit, sign_pos) = if t_raw.length_squared() > 1e-8 {
            (t_raw.normalize(), acc[3] >= 0.0)
        } else {
            let fb = orthonormal_tangent_fallback(n_vec);
            (Vec3::new(fb[0], fb[1], fb[2]), fb[3] >= 0.0)
        };
        let mut oct_t = encode_oct_snorm16x2(t_unit);
        // Pack handedness sign cleanly into LSB of `oct_t[1]` (`1` = +1, `0` = -1).
        oct_t[1] = (oct_t[1] & !1i16) | i16::from(sign_pos);

        let c = mesh.vertices[i].color;
        let color_u8 = [
            (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ];

        shading_stream.push(ShadingAttrVertex {
            oct_normal_snorm16x2: oct_n,
            oct_tangent_snorm16x2: oct_t,
            color_unorm8x4: color_u8,
        });
    }

    let mut sockets = mesh.socket_transforms.clone();
    for (name, &pos) in &mesh.sockets {
        sockets
            .entry(name.clone())
            .or_insert_with(|| SocketTransform::from_translation(Vec3::from(pos)));
    }

    let mut hash_buf = blake3::Hasher::new();
    hash_buf.update(b"sagmesh_v2");
    for f in bounds.min {
        hash_buf.update(&f.to_le_bytes());
    }
    for f in bounds.max {
        hash_buf.update(&f.to_le_bytes());
    }
    hash_buf.update(bytemuck::cast_slice(&pos_uv_stream));
    hash_buf.update(bytemuck::cast_slice(&shading_stream));
    hash_buf.update(bytemuck::cast_slice(&combined_indices));
    let digest = hash_buf.finalize();
    let mut id_bytes = [0u8; 16];
    id_bytes.copy_from_slice(&digest.as_bytes()[..16]);
    let raw_id = u128::from_le_bytes(id_bytes);
    let asset_id = AssetId(if raw_id == 0 { 1 } else { raw_id });

    Ok(CookedMesh {
        asset_id,
        bounds,
        pos_uv_stream,
        shading_stream,
        indices: combined_indices,
        lods,
        sockets,
    })
}

/// Texture pixel / block compression format inside [`CookedTexture`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TexPixelFormat {
    Rgba8Srgb,
    Rgba8Linear,
    Bc7Srgb,
    Bc7Linear,
    Bc5RgUnorm,
    Astc4x4Srgb,
    Ktx2VkFormat(u32),
}

/// Single mip level inside a [`CookedTexture`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CookedMipLevel {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}

/// Content-addressed `.sagtex` texture with mip pyramid and pinned `<= 64x64` mip tail (`TDD-005` §1, §3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CookedTexture {
    pub asset_id: AssetId,
    pub format: TexPixelFormat,
    pub width: u32,
    pub height: u32,
    pub pinned_tail_start_mip: u8,
    pub mips: Vec<CookedMipLevel>,
}

impl CookedTexture {
    pub fn total_byte_len(&self) -> usize {
        self.mips.iter().map(|m| m.bytes.len()).sum()
    }

    /// Validates texture dimensions against a slot's `max_tex_dim` budget (`OQ-02` / `validator.rs` gap fix).
    pub fn exceeds_budget(&self, max_tex_dim: u32) -> bool {
        self.width > max_tex_dim || self.height > max_tex_dim
    }

    pub fn to_sagtex_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.total_byte_len());
        out.extend_from_slice(SAGTEX_MAGIC);
        out.extend_from_slice(&self.asset_id.0.to_le_bytes());
        let (fmt_tag, vk_fmt): (u8, u32) = match self.format {
            TexPixelFormat::Rgba8Srgb => (1, 0),
            TexPixelFormat::Rgba8Linear => (2, 0),
            TexPixelFormat::Bc7Srgb => (3, 0),
            TexPixelFormat::Bc7Linear => (4, 0),
            TexPixelFormat::Bc5RgUnorm => (5, 0),
            TexPixelFormat::Astc4x4Srgb => (6, 0),
            TexPixelFormat::Ktx2VkFormat(vk) => (7, vk),
        };
        out.push(fmt_tag);
        out.push(self.pinned_tail_start_mip);
        out.extend_from_slice(&(self.mips.len() as u16).to_le_bytes());
        out.extend_from_slice(&vk_fmt.to_le_bytes());
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        for mip in &self.mips {
            out.extend_from_slice(&mip.width.to_le_bytes());
            out.extend_from_slice(&mip.height.to_le_bytes());
            out.extend_from_slice(&(mip.bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&mip.bytes);
        }
        out
    }

    pub fn from_sagtex_bytes(data: &[u8]) -> Result<Self, AssetError> {
        if data.len() < 40 || &data[..8] != SAGTEX_MAGIC {
            return Err(AssetError::UnsupportedFormat(
                "invalid .sagtex header".into(),
            ));
        }
        let mut id_raw = [0u8; 16];
        id_raw.copy_from_slice(&data[8..24]);
        let asset_id = AssetId(u128::from_le_bytes(id_raw));
        let fmt_tag = data[24];
        let pinned_tail_start_mip = data[25];
        let mip_count = u16::from_le_bytes([data[26], data[27]]) as usize;
        let vk_fmt = u32::from_le_bytes(data[28..32].try_into().unwrap());
        let width = u32::from_le_bytes(data[32..36].try_into().unwrap());
        let height = u32::from_le_bytes(data[36..40].try_into().unwrap());
        let format = match fmt_tag {
            1 => TexPixelFormat::Rgba8Srgb,
            2 => TexPixelFormat::Rgba8Linear,
            3 => TexPixelFormat::Bc7Srgb,
            4 => TexPixelFormat::Bc7Linear,
            5 => TexPixelFormat::Bc5RgUnorm,
            6 => TexPixelFormat::Astc4x4Srgb,
            7 => TexPixelFormat::Ktx2VkFormat(vk_fmt),
            _ => {
                return Err(AssetError::UnsupportedFormat(
                    "unknown .sagtex pixel format".into(),
                ))
            }
        };
        let mut cursor = 40usize;
        let mut mips = Vec::with_capacity(mip_count);
        for _ in 0..mip_count {
            if cursor + 12 > data.len() {
                return Err(AssetError::UnsupportedFormat("truncated .sagtex mip".into()));
            }
            let mw = u32::from_le_bytes(data[cursor..cursor + 4].try_into().unwrap());
            let mh = u32::from_le_bytes(data[cursor + 4..cursor + 8].try_into().unwrap());
            let mlen = u32::from_le_bytes(data[cursor + 8..cursor + 12].try_into().unwrap()) as usize;
            cursor += 12;
            if cursor + mlen > data.len() {
                return Err(AssetError::UnsupportedFormat(
                    "truncated .sagtex mip bytes".into(),
                ));
            }
            mips.push(CookedMipLevel {
                width: mw,
                height: mh,
                bytes: data[cursor..cursor + mlen].to_vec(),
            });
            cursor += mlen;
        }
        Ok(Self {
            asset_id,
            format,
            width,
            height,
            pinned_tail_start_mip,
            mips,
        })
    }
}

/// Parses a `.ktx2` container (`BC7` / `BC5` / `ASTC` / `RGBA8`) directly into a [`CookedTexture`].
pub fn cook_ktx2_bytes(raw_ktx2: &[u8]) -> Result<CookedTexture, AssetError> {
    let reader = ktx2::Reader::new(raw_ktx2)
        .map_err(|e| AssetError::UnsupportedFormat(format!("KTX2 parse error: {e:?}")))?;
    let header = reader.header();
    let width = header.pixel_width.max(1);
    let height = header.pixel_height.max(1);
    // Map common Vulkan BC7/BC5/ASTC/RGBA8 format IDs cleanly.
    let vk_code = header.format.map(|f| f.value()).unwrap_or(0);
    let format = match vk_code {
        146 => TexPixelFormat::Bc7Srgb,
        145 => TexPixelFormat::Bc7Linear,
        141 => TexPixelFormat::Bc5RgUnorm,
        158 => TexPixelFormat::Astc4x4Srgb,
        43 => TexPixelFormat::Rgba8Srgb,
        37 => TexPixelFormat::Rgba8Linear,
        other => TexPixelFormat::Ktx2VkFormat(other),
    };

    let mut mips = Vec::new();
    let mut pinned_tail = 0u8;
    for (mip_idx, level) in reader.levels().enumerate() {
        let mw = (width >> mip_idx).max(1);
        let mh = (height >> mip_idx).max(1);
        if mw <= 64 && mh <= 64 && mips.is_empty() {
            pinned_tail = 0;
        } else if mw > 64 || mh > 64 {
            pinned_tail = (mip_idx + 1) as u8;
        }
        mips.push(CookedMipLevel {
            width: mw,
            height: mh,
            bytes: level.data.to_vec(),
        });
    }
    if mips.is_empty() {
        return Err(AssetError::UnsupportedFormat(
            "KTX2 container has 0 mip levels".into(),
        ));
    }
    pinned_tail = pinned_tail.min((mips.len() - 1) as u8);

    let asset_id = AssetId::from_tagged_bytes(b"sagtex_ktx2_v2", raw_ktx2);
    Ok(CookedTexture {
        asset_id,
        format,
        width,
        height,
        pinned_tail_start_mip: pinned_tail,
        mips,
    })
}

/// Builds a box-filtered RGBA8 mip pyramid from raw RGBA8 pixels (`srgb = true` for albedo/emissive, `false` for normal/ORM).
pub fn cook_rgba8_to_mips(
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    srgb: bool,
) -> Result<CookedTexture, AssetError> {
    if width == 0 || height == 0 || rgba.len() != (width as usize) * (height as usize) * 4 {
        return Err(AssetError::UnsupportedFormat(
            "invalid RGBA8 dimensions".into(),
        ));
    }
    let mut mips = Vec::new();
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur_bytes = rgba;
    let mut pinned_tail = 0u8;

    loop {
        if cur_w > 64 || cur_h > 64 {
            pinned_tail = (mips.len() + 1) as u8;
        }
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let done = cur_w == 1 && cur_h == 1;

        let next_bytes = if !done {
            let mut down = vec![0u8; (next_w as usize) * (next_h as usize) * 4];
            for y in 0..next_h {
                for x in 0..next_w {
                    let sx0 = (x * 2).min(cur_w - 1) as usize;
                    let sx1 = (x * 2 + 1).min(cur_w - 1) as usize;
                    let sy0 = (y * 2).min(cur_h - 1) as usize;
                    let sy1 = (y * 2 + 1).min(cur_h - 1) as usize;
                    let cw = cur_w as usize;
                    let p00 = (sy0 * cw + sx0) * 4;
                    let p10 = (sy0 * cw + sx1) * 4;
                    let p01 = (sy1 * cw + sx0) * 4;
                    let p11 = (sy1 * cw + sx1) * 4;
                    let dst = ((y * next_w + x) as usize) * 4;
                    for c in 0..4 {
                        let sum = (cur_bytes[p00 + c] as u32)
                            + (cur_bytes[p10 + c] as u32)
                            + (cur_bytes[p01 + c] as u32)
                            + (cur_bytes[p11 + c] as u32);
                        down[dst + c] = ((sum + 2) / 4) as u8;
                    }
                }
            }
            down
        } else {
            Vec::new()
        };

        mips.push(CookedMipLevel {
            width: cur_w,
            height: cur_h,
            bytes: cur_bytes,
        });
        if done {
            break;
        }
        cur_w = next_w;
        cur_h = next_h;
        cur_bytes = next_bytes;
    }

    pinned_tail = pinned_tail.min((mips.len() - 1) as u8);

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"sagtex_rgba8_v2");
    hasher.update(&[u8::from(srgb)]);
    hasher.update(&width.to_le_bytes());
    hasher.update(&height.to_le_bytes());
    hasher.update(&mips[0].bytes);
    let digest = hasher.finalize();
    let mut id_raw = [0u8; 16];
    id_raw.copy_from_slice(&digest.as_bytes()[..16]);
    let id_val = u128::from_le_bytes(id_raw);

    Ok(CookedTexture {
        asset_id: AssetId(if id_val == 0 { 1 } else { id_val }),
        format: if srgb {
            TexPixelFormat::Rgba8Srgb
        } else {
            TexPixelFormat::Rgba8Linear
        },
        width,
        height,
        pinned_tail_start_mip: pinned_tail,
        mips,
    })
}

/// Cooks a `.ktx2`, `.png`, or `.jpg` file on disk into a [`CookedTexture`].
pub fn cook_texture_file(path: &Path, srgb: bool) -> Result<CookedTexture, AssetError> {
    let raw = fs::read(path).map_err(|source| AssetError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let is_ktx2 = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ktx2"));
    if is_ktx2 {
        cook_ktx2_bytes(&raw)
    } else {
        let img = image::load_from_memory(&raw)?.to_rgba8();
        let (w, h) = img.dimensions();
        cook_rgba8_to_mips(w, h, img.into_raw(), srgb)
    }
}

/// Content-addressed audio asset (`.wav` / `.ogg`) stored in `CasStore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CookedAudio {
    pub asset_id: AssetId,
    pub format_ext: String,
    pub raw_bytes: Vec<u8>,
}

pub fn cook_audio_file(path: &Path) -> Result<CookedAudio, AssetError> {
    let raw_bytes = fs::read(path).map_err(|source| AssetError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("wav")
        .to_ascii_lowercase();
    let asset_id = AssetId::from_tagged_bytes(b"sagaud_v2", &raw_bytes);
    Ok(CookedAudio {
        asset_id,
        format_ext: ext,
        raw_bytes,
    })
}

/// Full glTF 2.0 import result preserving PBR materials, embedded textures, and `Quat` socket orientations!
#[derive(Clone, Debug)]
pub struct ImportedGltfBundle {
    pub mesh: MeshData,
    pub cooked_mesh: CookedMesh,
    pub materials: BTreeMap<String, MaterialSlot>,
    pub embedded_textures: BTreeMap<String, CookedTexture>,
}

/// Imports a `.glb`/`.gltf` file, extracting geometry, full `Quat` `SocketTransform`s, PBR materials,
/// and embedded images (`gltf::import` `images` no longer discarded!).
pub fn import_glb_bundle(
    path: &Path,
    role_fallback_color: [f32; 4],
) -> Result<ImportedGltfBundle, AssetError> {
    let (document, buffers, images) = gltf::import(path)?;

    let mut linear_image_indices = std::collections::BTreeSet::new();
    for mat in document.materials() {
        if let Some(t) = mat.normal_texture() {
            linear_image_indices.insert(t.texture().source().index());
        }
        if let Some(t) = mat.pbr_metallic_roughness().metallic_roughness_texture() {
            linear_image_indices.insert(t.texture().source().index());
        }
        if let Some(t) = mat.occlusion_texture() {
            linear_image_indices.insert(t.texture().source().index());
        }
    }

    let mut embedded_textures = BTreeMap::new();
    for (img_idx, img_data) in images.iter().enumerate() {
        let rgba = gltf_image_to_rgba8(img_data);
        let is_srgb = !linear_image_indices.contains(&img_idx);
        if let Ok(cooked) = cook_rgba8_to_mips(img_data.width, img_data.height, rgba, is_srgb) {
            embedded_textures.insert(format!("embedded_tex_{img_idx}"), cooked);
        }
    }

    let mut materials = BTreeMap::new();
    for (mat_idx, mat) in document.materials().enumerate() {
        let name = mat
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("material_{mat_idx}"));
        let pbr = mat.pbr_metallic_roughness();
        let base_tex = pbr
            .base_color_texture()
            .map(|t| format!("embedded_tex_{}", t.texture().source().index()));
        let orm_tex = pbr
            .metallic_roughness_texture()
            .map(|t| format!("embedded_tex_{}", t.texture().source().index()));
        let normal_tex = mat
            .normal_texture()
            .map(|t| format!("embedded_tex_{}", t.texture().source().index()));
        let emissive_tex = mat
            .emissive_texture()
            .map(|t| format!("embedded_tex_{}", t.texture().source().index()));
        let em = mat.emissive_factor();
        let emissive_lum = em[0].max(em[1]).max(em[2]);
        let alpha_mode = match mat.alpha_mode() {
            gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => {
                AlphaMode::Mask(mat.alpha_cutoff().unwrap_or(0.5))
            }
            gltf::material::AlphaMode::Blend => AlphaMode::Blend,
        };
        materials.insert(
            name,
            MaterialSlot {
                base_color_tex: base_tex,
                normal_tex,
                orm_tex,
                emissive_tex,
                factors: PbrFactors {
                    base_color: pbr.base_color_factor(),
                    metallic: pbr.metallic_factor(),
                    roughness: pbr.roughness_factor(),
                    emissive: emissive_lum,
                },
                uv_scale_offset: [1.0, 1.0, 0.0, 0.0],
                alpha_mode,
                double_sided: mat.double_sided(),
            },
        );
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut sockets = BTreeMap::new();
    let mut socket_transforms = BTreeMap::new();

    for scene in document.scenes() {
        for node in scene.nodes() {
            visit_node_v2(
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

    if vertices.is_empty() {
        for mesh in document.meshes() {
            extract_mesh_v2(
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
    let mesh = MeshData::with_socket_transforms(
        vertices,
        indices,
        bounds,
        sockets,
        socket_transforms,
        AssetSource::HumanOverride(path.to_path_buf()),
    );
    let cooked_mesh = cook_mesh_data(&mesh)?;

    Ok(ImportedGltfBundle {
        mesh,
        cooked_mesh,
        materials,
        embedded_textures,
    })
}

fn gltf_image_to_rgba8(img: &gltf::image::Data) -> Vec<u8> {
    let pixel_count = (img.width as usize) * (img.height as usize);
    match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.as_chunks::<3>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &r in &img.pixels {
                out.extend_from_slice(&[r, r, r, 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.as_chunks::<2>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], 0, 255]);
            }
            out
        }
        _ => vec![255u8; pixel_count * 4],
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_node_v2(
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
        extract_mesh_v2(
            &mesh,
            world_xf,
            buffers,
            fallback_color,
            vertices,
            indices,
        );
    }

    for child in node.children() {
        visit_node_v2(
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

fn extract_mesh_v2(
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

        let pbr = primitive.material().pbr_metallic_roughness();
        let mat_color = pbr.base_color_factor();
        let has_base_tex = pbr.base_color_texture().is_some();
        let tint_color = if has_base_tex || mat_color != [1.0, 1.0, 1.0, 1.0] {
            mat_color
        } else {
            fallback_color
        };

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
            let uv = raw_uvs.get(i).copied().unwrap_or_else(|| {
                let planar = Vec2::new(world_pos.x, world_pos.z);
                planar.to_array()
            });
            let color = raw_colors.get(i).copied().unwrap_or(tint_color);

            vertices.push(ProxyVertex {
                position: world_pos.to_array(),
                normal: world_norm.to_array(),
                uv,
                color,
            });
        }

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

/// Ready-to-bind asset ticket produced asynchronously by [`BackgroundAssetCooker`].
#[derive(Clone, Debug)]
pub enum CookedAssetReady {
    Mesh {
        source_path: PathBuf,
        bundle: Box<ImportedGltfBundle>,
        handle: AssetHandle<CookedMesh>,
    },
    Texture {
        source_path: PathBuf,
        handle: AssetHandle<CookedTexture>,
    },
    Audio {
        source_path: PathBuf,
        handle: AssetHandle<CookedAudio>,
    },
    ManifestChanged {
        source_path: PathBuf,
    },
}

/// Non-blocking `100 ms`-debounced background asset cooker (`TDD-005` §1, §5, §6 & `OQ-13`).
///
/// File events from `notify` settle for `debounce` (`100 ms` default) before a dedicated worker
/// thread imports, validates, cooks to `.sagmesh`/`.sagtex`/`.sagaud` in `CasStore`, and delivers
/// [`CookedAssetReady`] tickets drained lock-free (`< 0.05 ms`) at Stage 1 `BusIngest`.
pub struct BackgroundAssetCooker {
    _watcher: Option<RecommendedWatcher>,
    pending_events: Arc<Mutex<BTreeMap<PathBuf, Instant>>>,
    ready_rx: Receiver<CookedAssetReady>,
    shutdown: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl BackgroundAssetCooker {
    pub const DEFAULT_DEBOUNCE: Duration = Duration::from_millis(100);

    pub fn start(
        watch_dirs: &[PathBuf],
        cas: Arc<CasStore>,
        debounce: Duration,
    ) -> Result<Self, AssetError> {
        let pending_events: Arc<Mutex<BTreeMap<PathBuf, Instant>>> =
            Arc::new(Mutex::new(BTreeMap::new()));
        let queue_ref = Arc::clone(&pending_events);

        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            if let Ok(event) = res {
                if matches!(
                    event.kind,
                    EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_)
                ) {
                    let now = Instant::now();
                    let mut guard = queue_ref.lock();
                    for path in event.paths {
                        // Ignore our own atomic `.tmp` files!
                        if path
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("tmp"))
                        {
                            continue;
                        }
                        guard.insert(path, now);
                    }
                }
            }
        })?;

        for dir in watch_dirs {
            if dir.exists() {
                watcher.watch(dir, RecursiveMode::Recursive)?;
            }
        }

        let (ready_tx, ready_rx) = crossbeam_channel::bounded(256);
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_worker = Arc::clone(&shutdown);
        let pending_worker = Arc::clone(&pending_events);

        let worker = thread::Builder::new()
            .name("sag-asset-cooker".into())
            .spawn(move || {
                Self::worker_loop(pending_worker, cas, ready_tx, shutdown_worker, debounce);
            })
            .map_err(|source| AssetError::Io {
                path: PathBuf::from("sag-asset-cooker"),
                source,
            })?;

        Ok(Self {
            _watcher: Some(watcher),
            pending_events,
            ready_rx,
            shutdown,
            worker: Some(worker),
        })
    }

    /// Manually enqueues a file path (useful for drag-and-drop in Object Editor or deterministic tests).
    pub fn enqueue_path(&self, path: impl Into<PathBuf>) {
        self.pending_events.lock().insert(path.into(), Instant::now());
    }

    /// Drains all finished [`CookedAssetReady`] tickets non-blockingly (`< 0.05 ms`, `0` I/O on main thread!).
    pub fn drain_ready(&self) -> Vec<CookedAssetReady> {
        self.ready_rx.try_iter().collect()
    }

    fn worker_loop(
        pending: Arc<Mutex<BTreeMap<PathBuf, Instant>>>,
        cas: Arc<CasStore>,
        ready_tx: Sender<CookedAssetReady>,
        shutdown: Arc<AtomicBool>,
        debounce: Duration,
    ) {
        while !shutdown.load(Ordering::Relaxed) {
            let settled: Vec<PathBuf> = {
                let now = Instant::now();
                let mut guard = pending.lock();
                let ready_keys: Vec<PathBuf> = guard
                    .iter()
                    .filter(|&(_, &ts)| now.saturating_duration_since(ts) >= debounce)
                    .map(|(path, _)| path.clone())
                    .collect();
                for k in &ready_keys {
                    guard.remove(k);
                }
                ready_keys
            };

            if settled.is_empty() {
                thread::sleep(Duration::from_millis(12));
                continue;
            }

            for path in settled {
                let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
                    continue;
                };
                if ext.eq_ignore_ascii_case("ron") {
                    let _ = ready_tx.try_send(CookedAssetReady::ManifestChanged {
                        source_path: path,
                    });
                } else if ext.eq_ignore_ascii_case("glb") || ext.eq_ignore_ascii_case("gltf") {
                    if let Ok(bundle) = import_glb_bundle(&path, [0.58, 0.56, 0.53, 1.0]) {
                        for tex in bundle.embedded_textures.values() {
                            let _ = cas.put_texture(tex.clone(), true);
                        }
                        if let Ok(handle) = cas.put_mesh(bundle.cooked_mesh.clone(), true) {
                            let _ = ready_tx.try_send(CookedAssetReady::Mesh {
                                source_path: path,
                                bundle: Box::new(bundle),
                                handle,
                            });
                        }
                    }
                } else if ext.eq_ignore_ascii_case("ktx2")
                    || ext.eq_ignore_ascii_case("png")
                    || ext.eq_ignore_ascii_case("jpg")
                    || ext.eq_ignore_ascii_case("jpeg")
                {
                    let stem_lower = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let is_linear = stem_lower.contains("normal")
                        || stem_lower.contains("orm")
                        || stem_lower.contains("rough")
                        || stem_lower.contains("metal");
                    if let Ok(cooked) = cook_texture_file(&path, !is_linear) {
                        if let Ok(handle) = cas.put_texture(cooked, true) {
                            let _ = ready_tx.try_send(CookedAssetReady::Texture {
                                source_path: path,
                                handle,
                            });
                        }
                    }
                } else if ext.eq_ignore_ascii_case("wav") || ext.eq_ignore_ascii_case("ogg") {
                    if let Ok(cooked) = cook_audio_file(&path) {
                        if let Ok(handle) = cas.put_audio(cooked, true) {
                            let _ = ready_tx.try_send(CookedAssetReady::Audio {
                                source_path: path,
                                handle,
                            });
                        }
                    }
                }
            }
        }
    }
}

impl Drop for BackgroundAssetCooker {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}
