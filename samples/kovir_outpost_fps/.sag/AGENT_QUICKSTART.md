# Sagittarius Engine v2.0 — Kovir Outpost FPS Quickstart

1. **Launch in Studio Bridge:** `Sagittarius.exe --project samples/kovir_outpost_fps`
2. **Verify Determinism & PIE:**
   - `sag --project samples/kovir_outpost_fps check --determinism`
   - `sag --project samples/kovir_outpost_fps pie verify --ticks 120`
3. **Capture Phase 3 Vista:**
   - `sag --project samples/kovir_outpost_fps capture --camera "-6,14,24->2,9,-34" --passes rgb,semantic_id`
