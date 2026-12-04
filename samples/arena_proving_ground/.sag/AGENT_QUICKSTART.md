# Sagittarius Engine — Agent Quickstart

Operate this project through `sag` CLI commands (no GUI needed). Never overwrite `HumanLocked` entities or `human_tuned: true` config fields unless resolving an authorized Reviser ticket.

## Core CLI Loop (6 Steps)

1. **Discover** project capabilities, volumes, plugins, and open work:
   `sag discover`
   `sag reviser list --open`
2. **Fetch Schemas** on demand (progressive discovery, minimal context):
   `sag schema <component|blueprint|config> <name>`
3. **Inspect World & Geometry** via token-budgeted queries and spatial probes:
   `sag world query --volume <vol_id> --budget 1500tok`
   `sag probe <reachability|sightline|clearance|clipping|slice> [args]`
4. **Capture Vision** (optional, for multimodal agents):
   `sag capture --camera <spec> --passes rgb,depth,semantic_id,navmesh`
5. **Validate Tier-1 Logic** (`blueprints/*.bp.ron`) before applying:
   `sag blueprint check <path>`
6. **Commit Atomically** with 300-tick headless verification (auto-rolls back on failure):
   `sag world tx --file <patch.ron> --verify 300`

## Conventions
- Reference assets strictly via `slot://...` (`assets/slots.ron`), never raw mesh paths.
- Bind tunable numbers via `@cfg.<field>` (`configs/*.ron`).
- Read `volumes/<id>/volume.ron` + `brief.md` before placing or moving level geometry.
