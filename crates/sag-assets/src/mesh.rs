use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::slots::{Aabb, AssetSource};

/// Interleaved vertex layout shared by procedural proxies and loaded glTF overrides.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize)]
pub struct ProxyVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// CPU-side triangle mesh representation ready for contract validation and GPU upload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshData {
    pub vertices: Vec<ProxyVertex>,
    pub indices: Vec<u32>,
    pub bounds: Aabb,
    pub sockets: BTreeMap<String, [f32; 3]>,
    pub source: AssetSource,
}

impl MeshData {
    /// Returns the number of triangles in this mesh (`indices.len() / 3`).
    pub fn triangle_count(&self) -> u32 {
        (self.indices.len() / 3) as u32
    }

    /// Recomputes `self.bounds` tightly from all vertex positions.
    pub fn recompute_bounds(&mut self) {
        self.bounds = Aabb::from_points(self.vertices.iter().map(|v| v.position));
    }

    /// Computes a deterministic BLAKE3 digest over vertex and index buffers.
    pub fn content_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(bytemuck::cast_slice(&self.vertices));
        hasher.update(bytemuck::cast_slice(&self.indices));
        *hasher.finalize().as_bytes()
    }
}
