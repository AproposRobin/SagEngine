# Sagittarius Engine v2.0 — Whispering Woods Quickstart

1. **Launch in Studio Bridge:** `Sagittarius.exe --project samples/whispering_woods`
2. **Verify Determinism & PIE:**
   - `sag --project samples/whispering_woods check --determinism`
   - `sag --project samples/whispering_woods pie verify --ticks 120`
3. **Capture Phase 3 Wildlife Glade & Canopy Vista:**
   - `sag --project samples/whispering_woods capture --camera "0,6.5,14->0,4.2,-20" --passes rgb,semantic_id`
