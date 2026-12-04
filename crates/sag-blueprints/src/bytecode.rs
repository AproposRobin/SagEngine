//! Flat `Vec<BpInstruction>` bytecode compiler for Tier-1 `BlueprintDoc` FSMs (`TDD-004` §4).
//!
//! Eliminates per-tick AST `BlueprintDoc::clone()` allocations and string-keyed state lookups
//! by flattening nested conditional blocks into contiguous `(body_start, body_len)` instruction
//! slices and pre-interning `state_idx: u16`.

use std::collections::BTreeMap;

use crate::schema::{BlueprintDoc, BpAction, BpValue};

/// Pre-compiled state jump descriptor indexing into [`CompiledBlueprint::instructions`].
#[derive(Clone, Debug)]
pub struct CompiledState {
    pub name: String,
    pub on_enter: (u32, u32),
    pub on_tick: (u32, u32),
    pub on_exit: (u32, u32),
}

/// Flat bytecode instruction executed by [`crate::BlueprintVm`].
#[derive(Clone, Debug)]
pub enum BpInstruction {
    SenseRadius {
        tag: String,
        radius: BpValue,
        out: String,
    },
    SetBlackboardFloat {
        key: String,
        value: BpValue,
    },
    IfHas {
        var: String,
        body_start: u32,
        body_len: u32,
    },
    IfLineOfSight {
        target: String,
        body_start: u32,
        body_len: u32,
    },
    IfLostTarget {
        target: String,
        timeout: BpValue,
        body_start: u32,
        body_len: u32,
    },
    CooldownGate {
        key: String,
        seconds: BpValue,
        body_start: u32,
        body_len: u32,
    },
    RotateToward {
        target: String,
        speed_deg: BpValue,
    },
    MoveToward {
        target: String,
        speed: BpValue,
    },
    SpawnProjectile {
        slot: String,
        speed: BpValue,
    },
    SpawnArchetype {
        slug: String,
        socket: Option<String>,
        impulse_speed: Option<BpValue>,
    },
    ApplyDamage {
        target: String,
        amount: BpValue,
    },
    PlayAudio {
        slot: String,
    },
    PlayOwnedAudio {
        slot: String,
    },
    SpawnVfx {
        slot: String,
        socket: Option<String>,
    },
    EmitEvent {
        name: String,
        payload: String,
    },
    Transition {
        target_state_idx: Option<u16>,
        target_name: String,
    },
}

/// Immutable `Arc`-shared flat bytecode representation of a [`BlueprintDoc`].
#[derive(Clone, Debug)]
pub struct CompiledBlueprint {
    pub id: String,
    pub schema_version: u32,
    pub initial_state_idx: Option<u16>,
    pub initial_state_name: String,
    pub states: Vec<CompiledState>,
    pub state_by_name: BTreeMap<String, u16>,
    pub instructions: Vec<BpInstruction>,
}

impl CompiledBlueprint {
    /// Compiles a validated (or raw) [`BlueprintDoc`] into flat `Vec<BpInstruction>` bytecode.
    pub fn compile(doc: &BlueprintDoc) -> Self {
        let mut state_by_name = BTreeMap::new();
        for (idx, name) in doc.state_machine.states.keys().enumerate() {
            state_by_name.insert(name.clone(), idx as u16);
        }
        let initial_state_idx = state_by_name.get(&doc.state_machine.initial).copied();

        let mut instructions = Vec::new();
        let mut states = Vec::with_capacity(doc.state_machine.states.len());

        for (name, def) in &doc.state_machine.states {
            let on_enter = emit_block(&def.on_enter, &state_by_name, &mut instructions);
            let on_tick = emit_block(&def.on_tick, &state_by_name, &mut instructions);
            let on_exit = emit_block(&def.on_exit, &state_by_name, &mut instructions);
            states.push(CompiledState {
                name: name.clone(),
                on_enter,
                on_tick,
                on_exit,
            });
        }

        Self {
            id: doc.id.clone(),
            schema_version: doc.schema_version,
            initial_state_idx,
            initial_state_name: doc.state_machine.initial.clone(),
            states,
            state_by_name,
            instructions,
        }
    }

    #[inline]
    pub fn slice(&self, range: (u32, u32)) -> &[BpInstruction] {
        let start = range.0 as usize;
        let end = start + (range.1 as usize);
        &self.instructions[start..end]
    }
}

fn emit_block(
    actions: &[BpAction],
    state_by_name: &BTreeMap<String, u16>,
    out: &mut Vec<BpInstruction>,
) -> (u32, u32) {
    if actions.is_empty() {
        return (out.len() as u32, 0);
    }

    // Reserve contiguous top-level instruction slots for `actions`, then recursively append sub-blocks!
    let block_start = out.len();
    for _ in 0..actions.len() {
        out.push(BpInstruction::Transition {
            target_state_idx: None,
            target_name: String::new(),
        });
    }

    for (offset, action) in actions.iter().enumerate() {
        let instr = match action {
            BpAction::SenseRadius { tag, radius, out: dst } => BpInstruction::SenseRadius {
                tag: tag.clone(),
                radius: radius.clone(),
                out: dst.clone(),
            },
            BpAction::SetBlackboardFloat { key, value } => BpInstruction::SetBlackboardFloat {
                key: key.clone(),
                value: value.clone(),
            },
            BpAction::IfHas { var, then } => {
                let (body_start, body_len) = emit_block(then, state_by_name, out);
                BpInstruction::IfHas {
                    var: var.clone(),
                    body_start,
                    body_len,
                }
            }
            BpAction::IfLineOfSight { target, then } => {
                let (body_start, body_len) = emit_block(then, state_by_name, out);
                BpInstruction::IfLineOfSight {
                    target: target.clone(),
                    body_start,
                    body_len,
                }
            }
            BpAction::IfLostTarget {
                target,
                timeout,
                then,
            } => {
                let (body_start, body_len) = emit_block(then, state_by_name, out);
                BpInstruction::IfLostTarget {
                    target: target.clone(),
                    timeout: timeout.clone(),
                    body_start,
                    body_len,
                }
            }
            BpAction::CooldownGate {
                key,
                seconds,
                actions: sub,
            } => {
                let (body_start, body_len) = emit_block(sub, state_by_name, out);
                BpInstruction::CooldownGate {
                    key: key.clone(),
                    seconds: seconds.clone(),
                    body_start,
                    body_len,
                }
            }
            BpAction::RotateToward { target, speed_deg } => BpInstruction::RotateToward {
                target: target.clone(),
                speed_deg: speed_deg.clone(),
            },
            BpAction::MoveToward { target, speed } => BpInstruction::MoveToward {
                target: target.clone(),
                speed: speed.clone(),
            },
            BpAction::SpawnProjectile { slot, speed } => BpInstruction::SpawnProjectile {
                slot: slot.clone(),
                speed: speed.clone(),
            },
            BpAction::SpawnArchetype {
                slug,
                socket,
                impulse_speed,
            } => BpInstruction::SpawnArchetype {
                slug: slug.clone(),
                socket: socket.clone(),
                impulse_speed: impulse_speed.clone(),
            },
            BpAction::ApplyDamage { target, amount } => BpInstruction::ApplyDamage {
                target: target.clone(),
                amount: amount.clone(),
            },
            BpAction::PlayAudio { slot } => BpInstruction::PlayAudio { slot: slot.clone() },
            BpAction::PlayOwnedAudio { slot } => {
                BpInstruction::PlayOwnedAudio { slot: slot.clone() }
            }
            BpAction::SpawnVfx { slot, socket } => BpInstruction::SpawnVfx {
                slot: slot.clone(),
                socket: socket.clone(),
            },
            BpAction::EmitEvent { name, payload } => BpInstruction::EmitEvent {
                name: name.clone(),
                payload: payload.clone(),
            },
            BpAction::Transition(target) => BpInstruction::Transition {
                target_state_idx: state_by_name.get(target).copied(),
                target_name: target.clone(),
            },
        };
        out[block_start + offset] = instr;
    }

    (block_start as u32, actions.len() as u32)
}
