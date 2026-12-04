# North Exit Sanctuary (`vol/north_exit`)

## Spatial Bounds & Connections
- **Bounds:** `X in [-8.0, 8.0]`, `Y in [1.0, 9.0]`, `Z in [-44.0, -32.0]` (elevated terrace floor at `y = 2.0`).
- **Portal:** `courtyard_return` at `(0.0, 2.0, -32.0)` facing `180.0 deg` (`+Z`, connects back to `vol/sunken_courtyard`).

## Design Intent
Elevated objective sanctuary crowning the north end of the proving ground:
- Place `slot://interactive/exit_gate` centered at `(0.0, 2.0, -40.0)` facing South (`+Z`) so its `portal_center` and `status_beacon` sockets act as the clear visual landmark across the entire arena.
- Surround North, East, and West perimeters with `slot://env/arena_wall` seated at `y = 2.0`.
- Keep the sanctuary free of hazards and hostile spawns so reaching `exit_gate` concludes the run cleanly.

## Placement Rules
- Maintain `>= 1.5m` clear walkable approach around `slot://interactive/exit_gate`.
- Ensure `courtyard_return` threshold framing prevents stray turret bolts from hitting players standing beside the gate.
