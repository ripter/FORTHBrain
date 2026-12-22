# R003.F.4C.3 — Recurrent Numerical Qualification (Milestone 1)

Scope: the production strict Metal kernels used by the graph=3 recurrent path:
`rmsnorm_head_f32_exact` (head-wise `ssm_norm`), the corrected
`rmsnorm_f32_exact` (full-row RMSNorm, R003.F.4B lineage), the corrected
`ssm_delta_f32_exact` (R003.F.4C.2 guard), and the supporting linear-attention
kernels (`ssm_sigmoid_f32_exact`, `ssm_gate_decay_f32_exact`,
`ssm_decay_from_g_exact`, `ssm_conv1d_silu_f32_exact`,
`ssm_conv1d_commit_hist`, `ssm_l2_norm_f32_exact`).

## 1. Incumbent contracts fixed by actual source

| Operation | Incumbent CPU reference | Contract |
|---|---|---|
| Full-row RMSNorm | `rms-norm-f32-forth-neon` (native ARM64) / `rms-norm-f32` (portable) | binary64 left-to-right sum of squares, `/n`, `+ eps` widened from the f32 model constant, `sqrt`, `1/sqrt`, then `(float)((x*inv)*w)` rounded once |
| Head-wise `ssm_norm` | `q35r-gate-out` calls `op-rmsnorm` per value head: rows = `B * n_v`, cols = `s_k`, shared learned weight `[s_k]`, no cross-head accumulation, `eps = q35r-eps` (f32 `1e-6` widened to binary64) | same per-row binary64 L→R RMSNorm, one f32 rounding |
| DeltaNet | `ssm-delta-f32-native` (`ssm_delta_f32_forth_neon`), 4-lane binary64 FMA reduction, transposed `[n_v, s_k, s_k]` state, decay binary64 | bit-exact f32 outputs/state; exact fallback transcribes NEON arithmetic and NaN behaviour |
| Sigmoid / gate+decay / L2 | portable `ssm-sigmoid-f32`, `ssm-gate-f32` + `fexp`, `ssm-l2-f32` | binary64 portable Forth arithmetic, NaN propagation order included |
| Conv1D+SiLU | native NEON incumbent `ssm-conv-f32-forth-neon` (portable `ssm-conv-f32` recorded separately) | binary64 L→R tap sum, SiLU from f64, single f32 rounding |

## 2. Production RMSNorm FTZ defect and repair

A deterministic device counterexample was constructed for **both** production
RMSNorm Stage-1 guards (full-row R003.F.4B `rmsnorm_f32_exact` and the
R003.F.4C `rmsnorm_head_f32_exact`). Both certified a value 1 ulp away from the
incumbent because Apple M3 Max Metal f32 arithmetic is DAZ/FTZ:
the `dd_mul_f32` residual and the `t.lo * w` term both fell below `2^-126` and
were flushed, and the relative-only error budget was itself subnormal. See
[`RMSNORM-FTZ-INVESTIGATION.md`](RMSNORM-FTZ-INVESTIGATION.md).

Repair applied to both kernels (in this experiment's assembled shader):

- Stage-1 Pass-1 x exponent gate narrowed from biased `[80, 174]` to
  `[88, 174]` so every `x^2` `two_prod` residue stays on the normal f32 grid
  (smallest residual `≥ 2^-124`).
- `ve` exponent gate narrowed to `≥ 48` (keeps `dd_inv_sqrt_fast` Newton
  residuals normal).
- Result exponent gate `he ≥ 27` (`half_ulp ≥ 2^-124`).
- Absolute floor `R4C3_RMS_FTZ_FLOOR = 2^-112` added to every Stage-1 error
  budget (bounds < 32 flushable ops × 2^-126 with >1000× margin).
- Everything outside the narrowed domain falls through to the existing exact
  Stage-2 (parallel exact positive-only integer `Sd`) / Stage-3 (exact
  left-to-right binary64 `Sd`) paths.

## 3. Head normalization (`rmsnorm_head_f32_exact`) qualification

Harness: `forth/qualify-rmsnorm-fixture.fs` +
`tools/rmsnorm_fixture_tool.py` + `tools/run_rmsnorm_qualification.py`
(independent Python model cross-check included). All runs under
`MTL_DEBUG_LAYER=1` except where noted; exact u32 bit comparison against both
the native NEON incumbent and portable Forth reference; canaries/leak/stack
counters checked per run.

Coverage (head pipeline, `cols = 128 = s_k`):

| Case group | Cases |
|---|---|
| Real model dims | 27B `rows=48` (B=1), 0.8B `rows=16` (B=1), 27B `rows=1536` (B=32), 0.8B `rows=512` (B=32) |
| Irregular tails | `rows = 1, 3, 17, 127` |
| Edge values | ±0, subnormals, FLT_MAX, ±Inf, NaN payload, mixed rows (`rows=48, 1536`) |
| Wide dynamic range | adversarial 2^[-47..46] rows (`rows=48, 1536`) |
| Rounding boundaries | structured mantissa/exponent grid (`rows=48, 512`) |
| FTZ boundary | `rows=256` target-he=25 grid; archived 1-row counterexample |
| NaN payload cycles | 7 payloads + sNaN + Inf/zero mixes (`rows=48, 16`) |
| Epsilon variants | 0, f32-min-subnormal widened, f32 2^97 widened, f64 qNaN (`rows=48` each) |
| Subnormal-square residual | 256 rows near old lower gate `2^-47` |
| Repeatability | bit-identical repeated results |

Result: **22/22 head cases passed, 0 differing elements vs native NEON
incumbent (strict bits), 0 leaks, depth/fdepth = 0**; all non-NaN cases also
0 differing elements vs portable `rms-norm-f32`. NaN-payload cases match the
native NEON incumbent bit-for-bit; the portable Gforth word differs from NEON
only in NaN payload/sign selection (recorded in
`evidence/rmsnorm-qualification.json`: e.g. `head_nan_48 gpu_neon=0,
gpu_cpu=4678`). This is an incumbent-side divergence between portable and
native CPU, not relaxed GPU matching.

Full-row `rmsnorm_f32_exact` was re-qualified on 17 corresponding cases
(`cols=5120/1024`, `rows=1..32`, edge/wide/round/FTZ/NaN/eps/repeat):
**17/17 passed, 0 diffs vs native NEON.**

Before/after production-defect evidence (archived shader vs fixed shader):
`ftz-counterexample-full-{before,after}.log` (diffs 1 → 0) and
`ftz-counterexample-head-{before,after}.log` (diffs 1 → 0), with binary
fixtures `ftz-counterexample-full-row0.bin` and
`ftz-counterexample-head-row279.bin`.

## 4. Exact fallback / exceptional-value fidelity

Harness: `forth/qualify-exceptional-fidelity.fs`
(`evidence/exceptional-fidelity.log`), 8 checks, all **PASS**:

- `ssm_sigmoid_f32_exact`: NaN payload/sign fidelity fixed to match portable
  contract (`fnegate` flips sign, quiet bit forced); Inf/subnormal/±0 edges.
- `ssm_gate_decay_f32_exact`: alpha/dtb/a NaN combinations, second-operand
  propagation order matching Forth `f+`/`f*`; binary64 decay bits for NaN/Inf
  (`exp(g)` preserved as widened f32 NaN payload/sign); 0 diffs.
- `ssm_decay_from_g_exact`: 0 diffs incl. NaN/Inf.
- `ssm_conv1d_silu_f32_exact`: 17 exceptional channels (NaN payloads in
  hist/qkv/weights, both-NaN taps, Inf/±Inf, Inf×0, sNaN, subnormal, ±0).
  Strict bits match **native NEON incumbent** (`0 diffs`), logical staged
  newhist and committed persistent history both 0 diffs. The portable
  `ssm-conv-f32` selects the second NaN operand in its float sum whereas NEON
  selects the first (`INFO conv_portable_vs_neon_diffs=3`); the native NEON
  incumbent is the qualified contract, recorded as incumbent divergence.
- `ssm_l2_norm_f32_exact`: multi-NaN heads (second-operand accumulation order +
  inv priority), Inf/canonical NaN/zeros: 0 diffs vs portable `ssm-l2-f32`.
- DeltaNet exact fallback NaN/Inf fidelity: dedicated fixtures in
  `evidence/delta-nan/` (11 cases) covering binary64 NaN decay sign/payload,
  low-bit-only payloads, sNaN decay, decay+state/q/k/v/beta NaNs together,
  multi-NaN ordering and Inf/zero. The f64 decay NaN is converted with the
  AArch64 `FCVT` mapping (sign preserved, top 23 significand bits, quiet bit
  forced) before Sd arithmetic: **11/11 passed, 0 output/state diffs, exact
  repeatability, stack balanced**.

Re-run of the full R003.F.4C.2 28-case bounded DeltaNet campaign against the
new assembled shader (`evidence/delta-campaign-new-kernel.json`):
`52 288` output elements + `2 851 028` state elements = `2 903 316` FP32
elements. **Additive accounting clarification (without modifying the
historical R003.F.4C.2 archive)**: `2 903 316` FP32 elements occupy
`11 613 264` **bytes** (4 bytes each), not bits; the historical campaign JSON
field `bits_compared` stores this byte count under a misleading name.
Campaign result: **0 differences, 0 repeat diffs, 0 stack/leak/rc failures**.

## 5. Device arithmetic assumptions and capability gate

Kernel source includes `probe_ftz.metal` (`probe_ftz_f32`) covering DAZ/FTZ,
contraction, reassociation, NaN canonicalization, Inf/zero and signed zero.
The archived device result (`experiments/r003f4c2-metal-deltanet-qualification/
evidence/probe-ftz-results.bin`, 640 bytes = 160 u32 words) has FNV-1a hash
`0x25de2457` (same `mt-hash-step` used by the backend).

The integration backend compiles the probe, runs it at Metal open, hashes the
16×10 output words, and sets `mt-device-arith-ok`; graph=2/3 connected fast
paths require this flag (`mt-layer-graph-eligible?`,
`mt-rec-core-eligible?`). A mismatch disables the certified layer/recurrent
fast paths (CPU fallback) with a clear diagnostic. The capability probe was
verified on the M3 Max (`ok`) and is not claimed for untested Apple GPU
generations. (Implementation of the startup check is in the production
integration commit.)

## 6. Whole-model graph=3 qualification (Milestone 4)

Harness: `forth/qualify-graph3-model.fs`; raw logs
`evidence/numerical-graph3-08b.log` and `numerical-graph3-27b.log`; structured
recalculation `evidence/graph3-model-summary.json` (generated by
`tools/summarize_evidence.py` from the raw `CASE`/`STATE` lines).

Each model ran **14 whole-model cases**; every case compared the final
248,320-vocabulary logits bit-for-bit (`diffs=0`, `max_abs=0`,
`max_scaled_rel=0`, `nonfin=0`) plus the generated token sequence
(`tok_diffs=0`, `ngen_eq=1`). Cases per model:

- graph=3 vs graph=2 on B=1, 17-token B=8, 55-token B=32 (and 0.8B 32-token
  B=32), 27B strict BF16 mode;
- graph=3 vs graph=0 (`p17_b8`) and graph=3 vs native CPU R002 (`p17_b8`);
- seeded probabilistic sampling (`seeded_p17_g5`, seed 123456789);
- incremental continuation after graph=3 generation (`reused=20`,
  `tok_diffs=0` vs fresh graph=0) and edited history forcing full replay
  (`edited_history_g3`, `replayed` exact, `tok_diffs=0`);
- graph-switch roundtrip (g3→g2→g1→g0→g3) and backend roundtrip
  (Metal→native CPU→Metal) with exact outputs;
- incremental g3→g2 and g2→g3 transitions without reset: both reported
  `full_replay=-1` and matched fresh runs (`tok_diffs=0`);
- context-overflow recovery: overflow caught (`caught=1`), then reset/reload
  run matched graph=0 with `diffs=0`.

Persistent recurrent state comparison (17-token prefill, B=8, 4 decode tokens,
graph=2 vs graph=3):

| Model | Conv-history bytes | `conv_diffs` | DeltaNet-state bytes | `rec_diffs` |
|---|---:|---:|---:|---:|
| 0.8B | 1,327,104 | 0 | 18,874,368 | 0 |
| 27B | 5,898,240 | 0 | 150,994,944 | 0 |

Both model runs ended with `NQ_LIVE_BUFS_CLOSED=0 NQ_LIVE_GRPS_CLOSED=0
NQ_DEPTH=0 NQ_FDEPTH=0` and `NQ_DONE` (30 open buffers before `fb-close`,
all closed by `fb-close`). `tools/summarize_evidence.py` also recalculates
the Milestone 1 totals into `evidence/numerical-summary.json` (39 RMSNorm
cases with 39 archived raw `rmsnorm-logs/*.run.log`, 8/8 exceptional, 11/11
DeltaNet NaN/Inf, 28-case campaign 0 differences).

## 7. Reproduction

```sh
# RMSNorm head + full qualification (rebuilds all fixtures, 39 cases)
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_rmsnorm_qualification.py

# Exceptional-value fidelity
MTL_DEBUG_LAYER=1 FORTHBRAIN_LIBDIR=build XDG_CACHE_HOME=build/cache \
  ~/local/gforth-1.0.2/bin/gforth-fast \
  experiments/r003f4c3-metal-deltanet-integration/forth/qualify-exceptional-fidelity.fs

# DeltaNet NaN/Inf exact-fallback fidelity
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_delta_nan_fidelity.py

# Whole-model graph=3 qualification (set G3_MODEL per model)
MTL_DEBUG_LAYER=1 G3_MODEL="$HOME/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" G3_WORKERS=8 \
  TMPDIR=build/tmp/r003f4c3 XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
  ~/local/gforth-1.0.2/bin/gforth-fast \
  experiments/r003f4c3-metal-deltanet-integration/forth/qualify-graph3-model.fs
MTL_DEBUG_LAYER=1 G3_MODEL="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" G3_WORKERS=10 \
  TMPDIR=build/tmp/r003f4c3 XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
  ~/local/gforth-1.0.2/bin/gforth-fast \
  experiments/r003f4c3-metal-deltanet-integration/forth/qualify-graph3-model.fs

# Recalculate structured summaries from archived raw logs
python3 experiments/r003f4c3-metal-deltanet-integration/tools/summarize_evidence.py

# Assembled shader reproducibility
python3 experiments/r003f4c3-metal-deltanet-integration/tools/assemble_kernels.py --check
```

## 8. Remaining limitations

- RMSNorm Stage-1 acceptance rate on real model activations was not measured
  in Milestone 1 (benchmark milestone instrumentation covers it); the narrowed
  domain still admits ordinary O(1) activations, tiny outputs fall to exact
  Stage 2/3.
- Portable-vs-native CPU NaN payload divergence is documented (RMSNorm/conv);
  the dense contract is exact agreement with the native NEON incumbent over
  the qualified domain; finite inputs agree with both CPU references.
- Device self-test is exact-signature based (FNV hash of the 16-case probe);
  future Apple GPUs must be re-probed and re-qualified explicitly rather than
  assumed compatible.
- Unqualified head/delta domain exclusions remain conservative exact fallback:
  `s_k ≠ 128` uses the exact DeltaNet path; graph=3 eligibility requires
  `s_k = 128` (both supported models).
