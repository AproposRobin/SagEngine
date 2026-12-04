# South Entry Vestibule (`vol/south_entry`)

## Spatial Bounds & Connections
- **Bounds:** `X in [-7.0, 7.0]`, `Y in [-1.0, 7.0]`, `Z in [-4.0, 10.0]` (floor top surface at `y = 0.0`).
- **Portal:** `courtyard_threshold` at `(0.0, 0.0, -4.0)` facing North (`-Z`, `0.0 deg`) into `vol/sunken_courtyard`.

## Design Intent
Safe player staging vestibule at the southern edge of the arena:
- Place `slot://spawn/entry_pad` centered at `(0.0, 0.0, 5.0)` and spawn `slot://char/player_avatar` on its `spawn_point` socket facing North (`-Z`).
- Frame a clear sightline north through `courtyard_threshold` so the player immediately reads the sunken courtyard, central `slot://hazard/lava_pit`, cover pillars, and distant `slot://interactive/exit_gate`.
- Provide an unobstructed `8m` run-up before the threshold so players can test movement (`configs/movement.ron`) and `player_dash` (`configs/dash.ron`) before entering combat.

## Placement Rules
- Enclose South, East, and West edges with `slot://env/arena_wall`.
- Zero enemies or hazards inside this volume; keep `>= 1.5m` clearance around the entry pad.
