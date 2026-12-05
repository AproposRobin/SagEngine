# Sagittarius Engine v2.0 — External CLI Agent Quickstart

Operate this project from any external CLI coding agent (Claude Code, Codex CLI, Gemini CLI, Cursor, OpenCode) via the `sag` binary and append-only `.sag/board.jsonl` Message Board. Never overwrite `TransformLock` / `InstanceLock` / `HumanLocked` entities or `human_tuned: true` config fields unless resolving an authorized Reviser ticket.

## Core CLI Loop (v2.0 Open-for-Connect Protocol)

1. **Attach & Discover** (when `Open Engine for Connect` is active in Studio, or offline via `--project`):
   `sag connect --agent <agent_id> [--token <session_token>]`
   `sag discover`
   `sag board list --unacked` *(alias: `sag board read --unacked`)*
2. **Fetch Schemas & Object Archetypes** on demand:
   `sag schema <archetype|component|blueprint|config|gamemode> <name>`
   `sag archetype list` / `sag archetype inspect <slug>`
3. **Inspect World & Geometry** (supports `--instance editor|pie-standalone|pie-server|pie-client-0`):
   `sag world query --volume vol/sunken_courtyard --budget 1500tok [--cursor <cursor>]`
   `sag probe <reachability|sightline|clearance|clipping|slice> [args]`
4. **Capture Vision** (multimodal RGB, Depth, SemanticId + legend, Navmesh wireframe):
   `sag capture --passes rgb,depth,semantic_id,navmesh`
5. **Validate Logic & Plugins** (`blueprints/*.bp.ron`, `plugins/*`):
   `sag blueprint check blueprints/turret_guard.bp.ron`
   `sag plugin build player_dash`
6. **Commit Atomically & Verify PIE / Net**:
   `sag world tx --file <patch.ron> --verify 120`
   `sag pie verify --ticks 120`
   `sag board ack <seq> --note "Implemented & verified"` *(or `--seq <seq>`)*

## Conventions
- Author reusable objects in `objects/<slug>/archetype.ron` (`ObjectArchetypeManifest` v2).
- All Euler rotations use intrinsic **`EulerRot::YXZ` (`[yaw_deg, pitch_deg, roll_deg]`)**.
- Bind tunable numbers via `@cfg.<field>` (`configs/*.ron`).
- Read `volumes/<id>/volume.ron` + `brief.md` before placing or moving level geometry.
