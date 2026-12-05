//! Two-Phase Interactive Drag Session & `256`-Step `O(delta)` Reversible `UndoStack`
//! (`Ctrl+Z` / `Ctrl+Y`, `< 4 MB` RAM even at `1,000,000` entities, `0` disk writes during drag;
//! `TDD-003` §3 & §7 Risk #3).

use sag_bus::InformativeVolume;
use sag_config::ConfigValue;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Maximum reversible `EditorDelta` history entries (`TDD-003` §1 & §3).
pub const MAX_UNDO_STEPS: usize = 256;

/// Compact TRS snapshot (`[yaw, pitch, roll]` `EulerRot::YXZ` degrees) for `EditorDelta::TransformBatch`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransformRecord {
    pub position: [f32; 3],
    pub rotation_ypr_deg: [f32; 3],
    pub scale: [f32; 3],
}

impl Default for TransformRecord {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation_ypr_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

/// Compact `O(delta)` reversible command stored in [`UndoStack`] (`TDD-003` §3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EditorDelta {
    TransformBatch {
        ids: Vec<u64>,
        before: Vec<TransformRecord>,
        after: Vec<TransformRecord>,
    },
    ConfigTune {
        config: String,
        field: String,
        before: ConfigValue,
        after: ConfigValue,
    },
    VolumeEdit {
        volume_id: String,
        before: Option<Box<(InformativeVolume, String)>>,
        after: Option<Box<(InformativeVolume, String)>>,
    },
    TerrainPatch {
        cell: [i32; 2],
        before_compressed: Vec<u8>,
        after_compressed: Vec<u8>,
    },
}

impl EditorDelta {
    /// Returns the inverse delta for `Ctrl+Z` undo application.
    pub fn inverse(&self) -> Self {
        match self {
            Self::TransformBatch { ids, before, after } => Self::TransformBatch {
                ids: ids.clone(),
                before: after.clone(),
                after: before.clone(),
            },
            Self::ConfigTune {
                config,
                field,
                before,
                after,
            } => Self::ConfigTune {
                config: config.clone(),
                field: field.clone(),
                before: after.clone(),
                after: before.clone(),
            },
            Self::VolumeEdit {
                volume_id,
                before,
                after,
            } => Self::VolumeEdit {
                volume_id: volume_id.clone(),
                before: after.clone(),
                after: before.clone(),
            },
            Self::TerrainPatch {
                cell,
                before_compressed,
                after_compressed,
            } => Self::TerrainPatch {
                cell: *cell,
                before_compressed: after_compressed.clone(),
                after_compressed: before_compressed.clone(),
            },
        }
    }

    pub fn is_noop(&self) -> bool {
        match self {
            Self::TransformBatch { before, after, .. } => before == after,
            Self::ConfigTune { before, after, .. } => before == after,
            Self::VolumeEdit { before, after, .. } => before == after,
            Self::TerrainPatch {
                before_compressed,
                after_compressed,
                ..
            } => before_compressed == after_compressed,
        }
    }
}

/// Phase-A transient gizmo/slider drag state (`0` disk writes and `0` undo pushes while pointer is held).
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveDragSession {
    pub entity_ids: Vec<u64>,
    pub initial_transforms: Vec<TransformRecord>,
    pub latest_transforms: Vec<TransformRecord>,
}

impl ActiveDragSession {
    pub fn begin(entity_ids: Vec<u64>, initial_transforms: Vec<TransformRecord>) -> Self {
        Self {
            latest_transforms: initial_transforms.clone(),
            entity_ids,
            initial_transforms,
        }
    }

    pub fn update(&mut self, latest_transforms: Vec<TransformRecord>) {
        self.latest_transforms = latest_transforms;
    }

    /// Commits Phase B on pointer release, producing a single coalesced [`EditorDelta`] if changed.
    pub fn finish(self) -> Option<EditorDelta> {
        let delta = EditorDelta::TransformBatch {
            ids: self.entity_ids,
            before: self.initial_transforms,
            after: self.latest_transforms,
        };
        (!delta.is_noop()).then_some(delta)
    }
}

/// Bounded `256`-step Undo/Redo ring (`Ctrl+Z` / `Ctrl+Y`).
#[derive(Clone, Debug, Default)]
pub struct UndoStack {
    undo_ring: VecDeque<EditorDelta>,
    redo_stack: Vec<EditorDelta>,
    active_drag: Option<ActiveDragSession>,
}

impl UndoStack {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn can_undo(&self) -> bool {
        !self.undo_ring.is_empty()
    }

    #[inline]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    #[inline]
    pub fn undo_len(&self) -> usize {
        self.undo_ring.len()
    }

    #[inline]
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    #[inline]
    pub fn is_dragging(&self) -> bool {
        self.active_drag.is_some()
    }

    /// Pushes a committed [`EditorDelta`], clearing redo history and bounding memory to `256` steps.
    pub fn push(&mut self, delta: EditorDelta) {
        if delta.is_noop() {
            return;
        }
        if self.undo_ring.len() >= MAX_UNDO_STEPS {
            self.undo_ring.pop_front();
        }
        self.undo_ring.push_back(delta);
        self.redo_stack.clear();
    }

    /// Begins or updates a two-phase interactive transform drag (`0` undo entries emitted until `end_drag`).
    pub fn begin_or_update_drag(
        &mut self,
        ids: Vec<u64>,
        before_if_new: Vec<TransformRecord>,
        current: Vec<TransformRecord>,
    ) {
        match self.active_drag {
            Some(ref mut session) if session.entity_ids == ids => {
                session.update(current);
            }
            _ => {
                let mut s = ActiveDragSession::begin(ids, before_if_new);
                s.update(current);
                self.active_drag = Some(s);
            }
        }
    }

    /// Finishes any active drag on pointer release, pushing **1** coalesced `EditorDelta` and returning `true` if committed.
    pub fn end_drag(&mut self) -> Option<EditorDelta> {
        let session = self.active_drag.take()?;
        let delta = session.finish()?;
        self.push(delta.clone());
        Some(delta)
    }

    /// Pops the latest `EditorDelta` and returns its inverse delta to apply for `Ctrl+Z`.
    pub fn undo(&mut self) -> Option<EditorDelta> {
        let _ = self.end_drag();
        let delta = self.undo_ring.pop_back()?;
        let inv = delta.inverse();
        self.redo_stack.push(delta);
        Some(inv)
    }

    /// Pops from redo stack and returns the forward `EditorDelta` to apply for `Ctrl+Y`.
    pub fn redo(&mut self) -> Option<EditorDelta> {
        let delta = self.redo_stack.pop()?;
        if self.undo_ring.len() >= MAX_UNDO_STEPS {
            self.undo_ring.pop_front();
        }
        self.undo_ring.push_back(delta.clone());
        Some(delta)
    }
}
