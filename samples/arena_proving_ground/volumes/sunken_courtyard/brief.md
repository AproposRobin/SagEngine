# Sunken Courtyard Arena (`vol/sunken_courtyard`)

## Spatial Bounds & Connections
- **Bounds:** `X in [-16.0, 16.0]`, `Y in [-2.0, 10.0]`, `Z in [-32.0, -4.0]` (main floor at `y = 0.0`, rising to `y = 2.0` at the north exit terrace).
- **Portals:**
  - `south_entry` at `(0.0, 0.0, -4.0)` facing `180.0 deg` (`+Z`, connects to `vol/south_entry`).
  - `north_exit` at `(0.0, 2.0, -32.0)` facing `0.0 deg` (`-Z`, connects to `vol/north_exit`).

## Design Intent
Primary 3D combat and dash-traversal proving ground:
- **Central Hazard & Dash Gap:** Place `slot://hazard/lava_pit` segments along the center lane (`Z ~ -18.0`, gap width `<= 3.5m`) so the player can either `player_dash` cleanly across (`dash_distance = 5.5m` in `configs/dash.ron`) or flank along the outer corridors.
- **Cover Rhythm:** Place four `slot://env/courtyard_pillar` columns and staggered `slot://env/low_cover` blocks to break turret sightlines every `6m–9m` of movement.
- **Turret Crossfire:** Place two `slot://char/turret_guard` units in the northern half running `blueprints/turret_guard.bp.ron` (`configs/turret.ron`), creating readable plasma-bolt lanes without spawn-camping `south_entry`.
- **North Ascent:** Include a navigable ramp or stepped rise reaching `(0.0, 2.0, -32.0)` at `north_exit`.

## Traversal & Verification Constraints
- Minimum corridor/cover clearance: `1.2m` (player capsule diameter is `0.8m`).
- Maximum required jump/dash gap: `3.5m`.
- Verify via `sag probe reachability` from `south_entry` to `north_exit` and `sag probe sightline` from `south_entry` to ensure spawn safety.
