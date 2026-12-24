# R003.G.2D — Strict Kernel Qualification (Milestone 4)

Harness: `tools/run_kernel_qualification.py` (full and `--tiny` reduced form);
raw structured result: `evidence/kernel-qualification.json`; log:
`evidence/kernel-qualification.log`; fixtures/reference outputs under
`evidence/fixtures/`. Every comparison is exact bit equality (u32 for f32,
u64 for f64) against the actual native CPU incumbent exercised by Gforth
(`forth/gating_ref.fs`, `forth/decay_ref.fs`, `forth/sigmoid_ref.fs`).

## 1. Summary (full run)

| Metric | Result |
|---|---:|
| Gate/decay elements compared (opt and exact each) | **59,822** |
| Gate/decay words compared (g + decay, each variant) | **119,644** |
| Gate/decay bytes compared (each variant) | **717,864** |
| Gate opt bit diffs (g / decay) | **0 / 0** |
| Gate exact bit diffs (g / decay) | **0 / 0** |
| Sigmoid elements/bytes compared (opt and exact each) | **6,296 / 25,184** |
| Sigmoid opt / exact bit diffs | **0 / 0** |
| `ssm_decay_from_g_exact` elements/bytes | **5,022 / 40,176** |
| `ssm_decay_from_g_exact` bit diffs | **0** |
| Negative controls detected | **7 / 7** |
| Canary violations | **0** |
| Repeatability failures | **0** |

Gate/decay total includes captured real model activations (27B 41,472, 0.8B
5,184), wide/boundary/special values (7,434), 36 targeted near-FP32-midpoint
cases, and model-shape/batch/partial-batch cases (5,696 across B=1,2,4,7,8,
16,19,32 and n_v=48/16).

## 2. Device-observed cascade and acceptance rates

Counters are written by the kernel itself into the device stats buffer,
read after quiescent dispatch (not offline-modeled):

| Fixture | Elements | Fast accepted | Exact fallback | Guard fallback | Cert fallback |
|---|---:|---:|---:|---:|---:|
| real 27B activations | 41,472 | 41,472 (100 %) | 0 | 0 | 0 |
| real 0.8B activations | 5,184 | 5,184 (100 %) | 0 | 0 | 0 |
| model shapes/batches | 5,696 | 5,696 (100 %) | 0 | 0 | 0 |
| wide/boundary/special | 7,434 | 6,932 (93.2 %) | 502 | 461 | 41 |
| near-FP32-midpoint | 36 | 2 (5.6 %) | 34 | 0 | 34 |
| sigmoid wide/special | 6,296 | 6,198 (98.4 %) | 98 | — | — |

The wide/boundary fixture deliberately contains zeros/subnormals/Inf/NaN,
extreme exponents, saturation/underflow ranges and branch boundaries, which
are guard fallbacks by contract. Real activations and ordinary model shapes
use 100 % certified fast path; no refinement (L2) stage exists in this
candidate (see CERTIFICATION-ANALYSIS.md §3); fallback goes directly to the
bit-exact corrected kernel. Whole-model selector runs (13 cases/model)
confirm zero gate fallback on all 0.8B cases and 1 gate fallback of 382,464
request elements on the 27B `q8_long_g4_p166` case (all other 27B cases 0).
Whole-engine requests have tiny nonzero on-device fallbacks (4/6/24 gate and
11/19/44 sigmoid fallbacks per 55/166/547-token request; no host round trips).

## 3. Fixture coverage

* **Real model activations**: captured from `dump_gate_triples.fs` on both
  supported models (17-token prompt + 2 generated tokens through the portable
  CPU path; 46,656 triples). 0/46,656 g and 0/46,656 decay bit differences.
* **Wide finite/extreme/special**: random realistic values, `|alpha|,|dtb|`
  up to 1e6, `|a|` up to 1e20, x in cancellation range [-40,-20], near-zero x,
  x near 20 (`19.999..20.001`), small-z threshold (`-9.2/-9.21`), shortcut
  boundary `-38`, subnormal/zero operand bit patterns, all Inf/NaN payload
  classes, signed-zero products via x<-38, f64 subnormal/overflow decay
  ranges (`g≈-745..-700`, `700..746`).
* **Targeted near-FP32-midpoint**: 36 samples selected by exact binary64
  product scan (`evidence/fixtures/near-mid-f32.bin`, including exact tie
  `rel=0` and sub-2e-15-relative cases); 34/36 correctly rejected to exact
  fallback and 0 diffs.
* **Model shapes/batches**: B=1,2,4,7,8,16,19,32 for both n_v=48 (27B) and
  n_v=16 (0.8B), including partial final batch sizes and shared per-head
  dtb/a indexing; 0 diffs (opt and exact).
* **Decay/g**: 5,022 targeted/random f32 g values (including known
  non-correctly-rounded libm exp inputs `-228.1379336486798`, real-model hit
  `-4.772955417633057`, subnormal and overflow boundaries, NaN/Inf) compared
  to Gforth `fexp`: 0/5,022 diffs.
* **Sigmoid**: 6,296 inputs including ±0, subnormals, ±Inf, NaN payloads,
  near-zero, near ±17.3 f32 saturation, ±36/±37 fast-range boundaries, and
  -87/-103.5/-104/-745 subnormal/underflow cases: 0/6,296 diffs for opt and
  exact.
* **Offsets/canaries**: gate opt/exact and sigmoid opt/exact run with 64-byte
  input/output offsets inside buffers padded with 0x5A canaries on both sides;
  all outputs equal references and 0 canary violations. Output canaries
  detect the out-of-bounds negative control.
* **Repeatability**: two independent dispatches of gate opt on the same
  offset-canary fixture produced bit-identical g and decay outputs.

## 4. Negative controls (harness detection proof)

Each kernel is in `metal/r003g2d-neg-controls.metal` (qualification-only,
never production), compiled into the temporary harness shader with the
production shader:

| Control | Violation | Elements | Detected as |
|---|---|---:|---|
| `nc1_unsound_certification` | leading TS component without rounding/certificate | 2,048 | 914 g + 914 decay word diffs |
| `nc2_wrong_exp_rounding` | flip 1 ULP in decay exp result | 1,024 | 1,024 decay diffs |
| `nc3_lost_subnormal` | flush subnormal decay and its g contribution | 7,434 | 296 g + 10 decay diffs |
| `nc4_wrong_saturation` | clamp x>20 branch to sp=20 | 7,434 | 694 g + 150 decay diffs |
| `nc5_signed_zero` | drop sign of zero g | 262 | 3 g diffs |
| `nc6_wrong_indexing` | read next head's dtb/a | 144 | 288 word diffs (144 g + 144 decay) |
| `nc7_oob_write` | write one g word past count | 256 | canary violation |

All seven are detected. The archived incumbent kernels also fail against
Gforth on the wide fixture (142 g + 12 decay diffs) and real 0.8B (13 decay
diffs), confirming the harness detects the historical defect class without
altering the archived source.

## 5. Fault/exception behavior, stack and cleanup

* Exceptional NaN/Inf operand combinations match the previously qualified
  R003.F.4C.3 exceptional fixtures through the legacy Sd path; finite paths
  use bit-exact libm ports.
* Forth whole-model drivers report `REC_SEL_CLOSED_BUFS=0 LIVE_GRPS=0
  DEPTH=0 FDEPTH=0` and all resource/PID checks close cleanly
  (`evidence/whole-model/`, `evidence/focused-regressions-g2d.json`).
* CPU-only startup without Metal verified by
  `tests/test_metal_recurrent_gating_r003g2d.py` (dylib unavailable, Forth
  loads and reports CPU-only diagnostics).

## 6. Reproduce

```sh
python3 experiments/r003g2d-metal-recurrent-gating-optimization/tools/run_kernel_qualification.py \
  --out experiments/r003g2d-metal-recurrent-gating-optimization/evidence/kernel-qualification.json
# reduced durable-test form:
python3 experiments/r003g2d-metal-recurrent-gating-optimization/tools/run_kernel_qualification.py --tiny
```
