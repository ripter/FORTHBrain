# R003.D.3 — Numerical Contract

## Model & Tier

- Model: `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (24 layers, 320 tensors, 93 Q8_0 projections/token,
  vocab = `248,320`, complete logits = `993,280` bytes FP32).
- Experimental Metal tier: `TIER-METAL-FUSED2-EXP` (7), opt-in binary32 Q8_0
  fused2-order kernel (`q8_0_projection_fused2`), default kernel `b1`.
- Qualified effective prefill batch sizes: `B = 1..16` (`B > 16` falls back cleanly
  to `B = 1` with `ARCH-BATCH-FB-OVER-MAX-B`).
- CPU remains the default backend; no CPU numerical contracts are weakened.

## Acceptance Criteria

1. **Incremental Metal vs. Fresh Metal (matching config):**
   - **Byte-identical complete logits:** `exact_bytes_equal == true`,
     `max_abs_diff == 0.0`, `mismatched_elements == 0 / 248,320`,
     `nonfinite_elements == 0`, matching SHA-256.
   - Exact match of generated token IDs and committed `context_used`.
2. **Invalidated Transitions & Post-Recovery Runs:**
   - Must NOT silently reuse incompatible or corrupted state.
   - Replay reason must match the contract (`state-invalidated`, `backend-unqualified`,
     `prefix-mismatch`, `reuse-disabled`, etc.).
   - Replayed complete logits must be byte-identical to independently launched fresh
     execution under the final configuration.
3. **Cross-backend reference (Metal vs. Native R002 CPU):**
   - Reported alongside fresh Metal parity; even-M fused2-order `Qwen3.5-0.8B` logits
     also checked against native R002 CPU (`nonfinite == 0`, `max_abs <= 0.25`,
     `max_scaled_rel <= 0.05`, expected `0.0` for matching fused2 order).
4. **No text-only gating:** Every numerical case dumps and compares all `248,320` FP32
   logits (`993,280` bytes).
