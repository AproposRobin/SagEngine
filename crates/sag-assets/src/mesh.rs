use std::collections::BTreeMap;
use std::sync::Arc;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::object_bundle::SocketTransform;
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

/// CPU-side triangle mesh representation ready for contract validation, CAS cooking, and GPU upload.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshData {
    pub vertices: Vec<ProxyVertex>,
    pub indices: Vec<u32>,
    pub bounds: Aabb,
    pub sockets: BTreeMap<String, [f32; 3]>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub socket_transforms: BTreeMap<String, SocketTransform>,
    pub source: AssetSource,
    #[serde(skip, default = "empty_hash_cache")]
    cached_hash: Arc<Mutex<Option<[u8; 32]>>>,
}

fn empty_hash_cache() -> Arc<Mutex<Option<[u8; 32]>>> {
    Arc::new(Mutex::new(None))
}

impl PartialEq for MeshData {
    fn eq(&self, other: &Self) -> bool {
        self.vertices == other.vertices
            && self.indices == other.indices
            && self.bounds == other.bounds
            && self.sockets == other.sockets
            && self.socket_transforms == other.socket_transforms
            && self.source == other.source
    }
}

impl MeshData {
    pub fn new(
        vertices: Vec<ProxyVertex>,
        indices: Vec<u32>,
        bounds: Aabb,
        sockets: BTreeMap<String, [f32; 3]>,
        source: AssetSource,
    ) -> Self {
        let socket_transforms = sockets
            .iter()
            .map(|(k, &p)| (k.clone(), SocketTransform::from_translation(glam::Vec3::from(p))))
            .collect();
        Self {
            vertices,
            indices,
            bounds,
            sockets,
            socket_transforms,
            source,
            cached_hash: empty_hash_cache(),
        }
    }

    pub fn with_socket_transforms(
        vertices: Vec<ProxyVertex>,
        indices: Vec<u32>,
        bounds: Aabb,
        sockets: BTreeMap<String, [f32; 3]>,
        socket_transforms: BTreeMap<String, SocketTransform>,
        source: AssetSource,
    ) -> Self {
        Self {
            vertices,
            indices,
            bounds,
            sockets,
            socket_transforms,
            source,
            cached_hash: empty_hash_cache(),
        }
    }

    /// Returns the number of triangles in this mesh (`indices.len() / 3`).
    pub fn triangle_count(&self) -> u32 {
        (self.indices.len() / 3) as u32
    }

    /// Invalidates the memoized content hash after mutating vertices/indices in-place.
    #[inline]
    pub fn invalidate_hash_cache(&mut self) {
        self.cached_hash = empty_hash_cache();
    }

    /// Recomputes `self.bounds` tightly from all vertex positions and invalidates the memoized hash.
    pub fn recompute_bounds(&mut self) {
        self.bounds = Aabb::from_points(self.vertices.iter().map(|v| v.position));
        self.invalidate_hash_cache();
    }

    /// Computes (and memoizes!) a deterministic BLAKE3 digest over vertex and index buffers
    /// so per-frame `sync_meshes_from_registry` checks execute in O(1) (`0` per-frame BLAKE3!).
    pub fn content_hash(&self) -> [u8; 32] {
        if let Some(cached) = *self.cached_hash.lock() {
            return cached;
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(bytemuck::cast_slice(&self.vertices));
        hasher.update(bytemuck::cast_slice(&self.indices));
        let digest = *hasher.finalize().as_bytes();
        *self.cached_hash.lock() = Some(digest);
        digest
    }
}
