use std::path::PathBuf;
use thiserror::Error;

/// Errors produced during asset slot manifest loading, override importing,
/// validation, or live file watching.
#[derive(Debug, Error)]
pub enum AssetError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to decode RON manifest: {0}")]
    RonDecode(#[from] ron::error::SpannedError),

    #[error("failed to encode RON manifest: {0}")]
    RonEncode(#[from] ron::Error),

    #[error("failed to import glTF/GLB asset: {0}")]
    Gltf(#[from] gltf::Error),

    #[error("failed to decode image asset: {0}")]
    Image(#[from] image::ImageError),

    #[error("file watcher error: {0}")]
    Watcher(#[from] notify::Error),

    #[error("asset slot not found: {0}")]
    SlotNotFound(String),

    #[error("mesh contains no renderable triangles: {0}")]
    EmptyMesh(String),

    #[error("unsupported asset format: {0}")]
    UnsupportedFormat(String),

    #[error("invalid archetype_id '{0}': expected safe ASCII slug without path separators or '..'")]
    InvalidArchetypeId(String),
}
