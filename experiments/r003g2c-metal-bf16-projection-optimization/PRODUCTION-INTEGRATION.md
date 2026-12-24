# R003.G.2C — Production Integration

## 1. What is integrated

One production Metal kernel and one selector:

* `bf16_a7_strict_dd_cert_s8_v4` (`metal/r003g2c-bf16-kernels.metal`, merged
  into `metal/kernels.metal` by `tools/assemble_kernels.py --check`): the
  three-level strict cascade (L1 double-single → L2 triple-single → L3 exact
  integer) with device-side L2/L3 row counters.
* Selector `FORTHBRAIN_METAL_BF16_KERNEL` (`inc` | `a7` | `a7all`, default
  `a7`), implemented in the generated backend module
  `forth/metal-backend-bf16opt.fs` and the generated graph=4 module
  `forth/metal-full-attention-bf16opt.fs` (`tools/assemble_production.py
  --check`). Both are generated from the archived R003.G.2B modules, which are
  never modified. `forthbrain.fs` loads the generated pair for
  `FORTHBRAIN_CONFIG=metal`; `tools/cli/cli.fs`, `tools/server/api.fs` and the
  root `Makefile` (`METAL_BF16_KERNEL`, exported as
  `FORTHBRAIN_METAL_BF16_KERNEL`) expose the selector and counters.

Graph modes, the Q8 selector (`q8opt`), the optimized exact vsum, the BF16
mode (`auto`/`output`/`strict`/`qkv`/`off`) and every CPU default are
unchanged. The incumbent kernels remain the default for every shape outside the
selector domain.

## 2. Eligibility policy (`mt-bf16-a7-wanted?`)

A BF16 projection with batch `B`, rows `M` uses `a7` when the selector is `a7`
or `a7all`, the `a7` pipeline exists, and

| selector | domain |
|---|---|
| `a7` (default) | `M < 65536` (Q/K/V) for every batch `B = 1…32` |
| `a7all` | alias of `a7` (same domain) |
| `inc` | never (incumbent everywhere) |

`M ≥ 65536` (`output.weight`) always uses the incumbent. An initial carve-out
kept Q decode (`B = 1`, `M = 12288`) on the incumbent because the isolated
synthetic-activation comparison is level (0.97–1.07×). The same-process paired
whole-engine comparison on real activations then showed a7 on Q decode faster
in every repetition (decode time ratio 0.905–0.915 versus 0.934–0.940 with the
carve-out, 5/5 reps at 55 and 166 tokens), so the carve-out was removed and all
whole-model drivers were rerun on the final policy (12/12 PASS).
Missing `a7` pipelines fall back to the incumbent dispatch and increment
`mt-bf16-a7-fallbacks` (0 in every run of this assignment).

## 3. Dispatch shape

`a7` uses the incumbent grid `((M+15)/16·128, B, 1)` with threads `(128,1,1)`
(8 lanes/row, 4 rows per SIMD group) and four bound buffers: weights (zero-copy
mmap, offset), input bits, output bits and a 2-word counter buffer; parameters
at index 4. graph=2 sync/grouped words and graph=4 (`g4-rec-bf16-proj-a7`)
share the same arrays and `mt-bf16-nbuf` (3 for incumbent, 4 for `a7`).

## 4. Ownership, residency, state and failure behaviour

* Forth still owns architecture, operation selection, graph construction,
  scheduling and state: the only production edits are the selector/pipe/counter
  words in the generated modules, the diagnostics plumbing and the Makefile
  pass-through. `bridge.m` is byte-identical to the archived bridge.
* Weights stay zero-copy mapped; activations, KV cache and recurrent/conv
  state stay GPU-resident in graph=4. No new host round trip is introduced:
  L2, L3 and the counters execute in the same dispatch as L1; the counter
  buffer is read on the host only at request boundaries (after the last wait).
* `mt-exec-id` includes `mt-bf16-kernel-id` and the `a7` pipeline handle, so a
  selector change invalidates cached incremental state (verified:
  `SWITCH_KERNEL valid_after=0 reason=state-invalidated`).
* Replacing `op-matvec-bf16` / `op-matmul-bf16` by custom bindings is still
  respected (`mt-bf16-bindings-ok?`, taps/custom driver); `bf16-act-reference`
  is still refused for Metal execution.
* Failure recovery: kernels throw/abort groups as before; the graph=4 fault
  driver passes with `a7`/`inc` both.

## 5. Diagnostics

`/stats` (CLI), the server log, `/health` and `x_fb` print
`bf16_kernel=<inc|a7|a7all>`, `bf16_a7_calls`, `bf16_a7_fallbacks`,
per-request `bf16_req_l2_rows` / `bf16_req_l3_rows` (device-measured rows that
entered the triple-single or the exact-integer level) and cumulative
`bf16_l2_rows` / `bf16_l3_rows`. Effective execution is never inferred from the
requested selector: `bf16_a7_calls` counts actual `a7` dispatches.

## 6. Validation status (see the whole-model evidence)

* Whole-model qualification on the final policy: **12/12 drivers PASS on both models**
  (`evidence/whole-model/whole-model-qualification.json`; 27B selectors
  15 cases / 13 selector-counter rows (21 complete 248,320-logit vectors),
  persistent conv 5,898,240 B / recurrent 150,994,944 B / KV layer 2,097,152 B
  with 0 differences, selector-switch invalidation
  `valid_after=0 reason=state-invalidated`, incremental `reused=19`,
  edited-history `prefix-mismatch`; graph=2 vs native CPU 6 cases; archived
  graph=4 model 17 cases, taps/custom 6, faults 15, interventions 6; 0.8B
  15 selector cases).
* The first 27B run failed in graph=2 batched prefill (see
  `CERTIFICATION-ANALYSIS.md` §4, defect 4); the shared 4-buffer encoder fixed
  it and all drivers were rerun on the final integration.
* CPU defaults, graph=2 default, one blocking wait per graph=4 forward, zero
  KV upload/download and zero fallbacks are reported in
  `evidence/whole-engine-bench.json`.

## 7. Files

| file | change |
|---|---|
| `forthbrain.fs` | loads the generated R003.G.2C backend/graph=4 modules; `fb-gpu-bf16-kernel$`, `fb-gpu-bf16-a7-calls`, `fb-gpu-bf16-a7-fallbacks`, `fb-gpu-bf16-l2-rows`, `fb-gpu-bf16-l3-rows`, `fb-last-gpu-bf16-l2-rows`, `fb-last-gpu-bf16-l3-rows` |
| `tools/cli/cli.fs` | `/stats` lines `bf16_kernel=`, `bf16_a7_calls=`, `bf16_a7_fallbacks=`, `bf16_req_l2_rows=`, `bf16_req_l3_rows=` |
| `tools/server/api.fs` | banner/log-stats and `x_fb` fields |
| `Makefile` | `METAL_BF16_KERNEL ?= a7` exported as `FORTHBRAIN_METAL_BF16_KERNEL` |
| `tests/test_metal_bf16_projection_r003g2c.py` | durable focused regressions |
