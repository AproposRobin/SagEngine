use crate::entity::EntityId;
use thiserror::Error;

/// Error type for all `sag-world` ECS, hierarchy, snapshot, schema, and manifest operations.
#[derive(Debug, Error)]
pub enum WorldError {
    #[error("entity not found or stale generation: {0}")]
    EntityNotFound(EntityId),

    #[error("entity is HumanLocked and cannot be mutated without override: {0}")]
    EntityHumanLocked(EntityId),

    #[error("SAG_E031_HIERARCHY_CYCLE: setting parent {parent} on child {child} would create a cycle")]
    HierarchyCycle { child: EntityId, parent: EntityId },

    #[error("snapshot not found for tick {0}")]
    SnapshotNotFound(u64),

    #[error("component size {size} exceeds chunk capacity {capacity}")]
    ComponentSizeExceeded { size: usize, capacity: usize },

    #[error("component schema not found: {0}")]
    SchemaNotFound(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("RON serialization error: {0}")]
    RonSerialize(#[from] ron::Error),

    #[error("RON deserialization error: {0}")]
    RonDeserialize(#[from] ron::error::SpannedError),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid world operation: {0}")]
    InvalidOperation(String),
}

/// Convenience result alias for `sag-world` operations.
pub type WorldResult<T> = Result<T, WorldError>;
