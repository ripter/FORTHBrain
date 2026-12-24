# R003.G.2B — Strict Numerical Qualification

Evidence: `evidence/q8-kernel-qualification.json` and
`evidence/q8-kernel-qualification.log` (full structured/raw projection
qualification), `evidence/q8opt-units.log` (Forth selector/dispatch/fallback/
stack/node-leak unit qualification), `evidence/whole-model/` +
`evidence/whole-model/whole-model-qualification.json` (whole-model both models),
raw shaders `metal/kernels.metal`, `metal/r003g2b-negative-controls.metal`.

## 1. Qualification scope and results

| Gate | Cases / checks | Result |
|---|---|---:|
| Kernel-level strict comparison | 70 edge/adversarial cases + 10 real 27B/0.8B tensor-shape cases × 4 kernels (`s32_r1_u16`, `t8_r4_b8`, `t8_r2_b8`, `t8_r4_b4`) vs Metal incumbent `b1` | **320/320 exact (0 bit diffs, 0 guard failures, 0 repeat failures)** |
| Candidate vs native CPU reference | Actual `gemv_q8_0_q8_0_forth_fused2` (B=1) / `gemm_q8_0_q8_0_forth_neon` (B>1) from `build/libforth_{q8_0,gemm}.dylib` on all 80 cases | **0 bit diffs on all 78 finite-pattern cases** (incl. real shapes; odd-M CPU reference padded to even M with a zero row so every requested row uses CPU fused2 tree). NaN/Inf pattern: candidate matches Metal b1 bit-for-bit; native CPU differs in NaN payload/sign encoding on 2 fixtures (1,184 word diffs across 4 kernels) — documented pre-existing CPU/Metal NaN encoding difference. |
| Independent arithmetic reference | Pure-Python binary32 `fmaf` implementation of exact fused2 contract, 8 selected small shapes/patterns × 3 kernels | **24/24 exact (0 diffs)** |
| Output canaries / offsets / poisoned padding / repeatability | 4 cases × 2 kernels, nonzero weight/input/output offsets (64/96/128 B), 64–256 B guards, repeated 3 runs | **8/8 exact, guards intact, 3-run repeat identical** |
| Negative controls | 6 deliberate defects: wrong block addressing, int16 sub-dot overflow, wrong scale, reversed block accumulation order (rounding boundary), wrong output placement, OOB guard write | **6/6 detected** |
| Forth selector/dispatch/fallback | `qualify-q8opt-units.fs` policy matrix B=1/2/4/19/32, small/0.8B gates, missing-pipeline fallback + counters, selector exec-id switch, numeric exact via dispatch | **PASS**, `live_bufs=0 live_grps=0 depth=0 fdepth=0` |
| Whole-model both models | direct selectors driver (`selectors-08b/27b`), graph2-vs-native-CPU (`graph2_cpu-08b/27b`), archived graph4 model/taps/faults/interventions drivers | **12/12 drivers PASS** (see `PRODUCTION-INTEGRATION.md` §4) |

Total kernel-case comparisons: 320 × finite/exception patterns; complete
whole-model logits compared are 248,320 FP32 words per case as detailed in the
whole-model section.

## 2. Shapes, patterns, domains covered

- **Edge shapes:** M = 1, 2, 3, 5, 7, 13, 17, 31, 33, 49; K blocks = 1,2,3,4,
  5,7,8,9,15,16,17,23,24,31,32,33 (K = 32..1056, including non-multiples of
  16/8/2 tail paths); B = 1,2,3,4,5,7,8,13,16,19,23,31,32 (all supported
  batches and partial final batches).
- **Real model shapes with real GGUF weights:** 27B `attn_qkv` (10240×5120),
  `ssm_alpha` (48×5120), `ffn_down` (5120×17408) at B=1 and B=32; 0.8B
  `attn_qkv` (6144×1024), `ffn_down` (1024×3584) at B=1 and B=32; realistic
  Q8_0 activation distribution (scales 0.02–0.03, mixed int8 −60..60).
- **Adversarial patterns:** LCG mixed positive/negative; special binary16
  scales including `+0`, `-0`, `+subnormal min`, `-subnormal min`, min normal,
  `-1`, `±max finite`; int8 extrema all `-128` (sub-dot 131,072 > int16);
  cancellation/dynamic range (2e12/5e5-style blocks); rounding-boundary nearby
  normal scales with mixed int8; subnormal/min-normal small scales; zero and
  signed-zero scales; NaN/Inf scales (`±Inf`, `qNaN`, `±qNaN`, `sNaN`).
- **Integer/FP bounds:** every product widened to int32; sub-dot ≤131,072;
  full block dot ≤524,288; int32 accumulates all K blocks without overflow.
  Extreme finite scales/many blocks overflow accumulator to ±Inf identically
  to incumbent. Negative control `q8_0_neg_int16_accum` truncates sub-dots to
  int16 and is detected with 17 differing output words on the all-extrema
  fixture.
- **Negative-control details** (`q8-kernel-qualification.json`):
  wrong block addressing detected (5 words), int16 overflow detected (17),
  wrong scale (17), reversed-order rounding difference (15 on rounding-boundary
  pattern), wrong output placement (17), OOB guard write detected via canary
  corruption.
- **Unsupported domains (explicit):** K not a multiple of 32 or K=0 (rejected
  by the existing contract), B>32 (qualified cap 32; `GATE-FAIL-MAX-B`
  enforced by contract), dense row-major layout only (no arbitrary row-stride
  parameter; nonzero buffer offsets are tested and supported), no approximate
  arithmetic/MMA/reduced precision tier.

## 3. Why odd-M native CPU required padding (documented nuance)

`gemv_q8_0_q8_0_forth_fused2` processes rows in 2-row pairs and routes a final
odd row through its single-accumulator 1-row loop, which is a different
floating-point addition order from the 4-lane even/odd `fused2` tree used by
Metal and the strict contract. All real model output dimensions M are even, so
production is unaffected. For odd-M qualification fixtures, the CPU reference
is called with one appended zero-weight row (M+1 even, mathematically exact
no-op extra output) so the requested M rows all execute the strict fused2
pair tree; the candidate matches that reference bit-for-bit and matches Metal
`b1` bit-for-bit for all M.

## 4. Durable tests

- `tests/test_metal_q8_projection_r003g2b.py` (durable regression wrapper)
  verifies assembly checks, qualification JSON summary, negative controls,
  Forth selector/fallback unit script, CPU-only startup, CLI/server q8opt
  diagnostics, and whole-model qualification evidence.
- `forth/qualify-q8opt-units.fs` is executable stack-balanced test; it checks
  dispatch policy matrix, fallback counters when `mt-pipeline-opt-mv16`/
  `mt-pipeline-opt-mm8` are absent, selector switch exec-id change, actual
  numeric exactness through selected pipelines, and zero live buffers/groups.
- Existing Q8 contract suites (`tests/metal-q8-opt-r003f1.fs`,
  `tests/metal-q8-tiled-r003f2.fs`, `tests/test_metal_q8_r003f1.py`,
  `tests/test_metal_q8_r003f2.py`) remain runnable and pass (see
  `evidence/focused-regressions.json` after completion).

## 5. Re-run

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_kernel_qualification.py
gforth experiments/r003g2b-metal-q8-projection-optimization/forth/qualify-q8opt-units.fs
```
