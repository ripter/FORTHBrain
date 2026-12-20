# R003.D.2 Experimental Numerical Contract (fixed before whole-model capture)

Batched Metal prefill is an opt-in **binary32 experimental** backend using the
narrowly scoped `TIER-METAL-FUSED2-EXP` kernel-contract tier. It is **not** a
strict-parity or binary64 implementation, and does not claim universal CPU/GPU
equivalence. Existing CPU contracts and defaults remain unchanged.

## Contract Tier & Eligibility Rules

- `TIER-EXPERIMENTAL` (6) remains permanently un-qualifiable, ineligible for
  batching, and rejected by `contract-profile!`.
- `TIER-METAL-FUSED2-EXP` (7) is a separate opt-in experimental tier for Metal's
  Q8_0 `q8_0_projection_fused2` projection arithmetic:
  - Requires explicit `TIER-METAL-FUSED2-EXP contract-profile!` (cleared
    automatically on `mt-release-runtime`, `q35m-use-portable`,
    `(forthbrain-bind-native-single)`, and `fb-apply-backend` when leaving Metal).
  - Preconditions enforced at dispatch time via `contract-check-dispatch`:
    - `m-parity = 1` (even `M` only; odd-M rowloop tail equivalence not claimed),
    - `min-k = 32` (`K >= 32`),
    - `k-blk = 1` (`K` is a positive multiple of 32),
    - `max-b = 16` (qualified batch ceiling).
  - Requesting `batch_size > max-b` (e.g., `B = 32`) falls back cleanly at the
    model batch gate (`ARCH-BATCH-FB-OVER-MAX-B`, `"batch-over-max"`) to
    sequential `B = 1` execution with zero GPU GEMM calls.
- All other projection types (F16, BF16, F32), norms, attention, Gated DeltaNet
  recurrence, convolution, sampling, and Q8_0 activation quantization remain on
  CPU under their existing contracts.
- Incremental Metal state reuse remains disabled (`fb-set-state-reuse` rejects
  enabling reuse while Metal is active).

## Arithmetic & Kernel Selection

- Default kernel (`b1`): `q8_0_projection_fused2` dispatched with 2D grid
  `(M, B, 1)` and threadgroup `(64, 1, 1)`. Every `(row, token)` executes the
  exact four-lane SDOT integer sum, even/odd binary32 FMA accumulators, and
  pairwise reduction order used by R003.B/C and R003.D.1.
- Diagnostic archived kernel (`b4`): `q8_0_projection_fused2_b4` (selectable via
  `FORTHBRAIN_METAL_KERNEL=b4`) loads each 34-byte weight block once per 4-token
  tile with identical per-token arithmetic. It is bit-identical to `b1` on every
  tested shape/batch but consistently slower on Apple M3 Max due to register
  pressure and reduced thread occupancy; it is retained for reproducibility only.
- Fast math remains disabled during MSL compilation.

## Fixed Correctness Gates

### Projection (identical Q8_0 bytes, incl. adversarial inputs)

Against the independent portable binary64 reference (`matmul-q8_0-q8_0-scalar`)
for `B = 1, 2, 3, 4, 7, 8, 16`:

- zero nonfinite outputs;
- max scaled-relative difference `abs / max(1, abs(ref))` <= **1e-4**;
- max absolute difference <= **max(1e-4, K * 1e-5)**;
- exact repeatability across repeated calls;
- untouched 16-byte prefix and suffix output canaries;
- exact bit identity between `b4` and `b1`, and between batched `B >= 2` and
  sequential `B = 1`.

### Complete model (Qwen3.5-0.8B-UD-Q8_K_XL)

Across exact batches (`16` tokens), partial final batches (`17`, `55` tokens),
and prefill + 4 committed decode steps (`step_0..step_4`), full 248,320-element
float32 logit vectors (`993,280` bytes/step):

- zero nonfinite values in every logit vector;
- preferred: **byte-identical** (`max_abs_diff = 0.0`, 0/248,320 mismatches)
  between batched Metal (`B = 1, 2, 4, 8, 16`), grouped sequential Metal, and
  synchronous Metal;
- against fresh native R002 CPU (`B = 8`): max absolute logit difference <= **0.25**
  and max scaled-relative logit difference <= **0.05** (report exact bit
  identity when achieved);
- matching 8-token greedy and 8-token seeded token streams.

If any difference arises against sequential Metal, the earliest divergent
operation must be identified before accepting results. Gates are never relaxed.
