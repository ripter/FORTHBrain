# R003.F.4C.2 — Strict Metal DeltaNet Numerical Qualification: Report

Date: 2026-12-22. Branch: `feature/metal-deltanet-conv1d` (continued; no new
branch or worktree). Starting commit `80575f2`; local `main` unchanged at
`4d9b354`. Agent: MiniMax-M4 (`minimax/minimax-m4`, provider `openrouter`,
variant `max` — read from the running OpenCode session database), no Claude or
Anthropic models, no subagents, no local advisors.

---

## 1. Plain-language summary

The recovered DeltaNet fast path was **not** mathematically justified. Two
independent defects were found, both reproduced on the real GPU against the
real CPU reference:

1. Apple's GPU silently discards very small (subnormal) intermediate float
   values in *strict* mode too, and the guard's error budget assumed only
   relative error. A fixture built from two operand pairs makes the guard
   **certify** a result that is wrong by 22 ulps on **every** output row.
2. Exact zeros cannot be certified by a magnitude-only guard, because the fast
   path reduces in a different order and the *sign* of an exact zero is order
   dependent; an all-signed-zero fixture produces 8 192 wrong state elements.

Both defects are fixed in this assignment's corrected kernel, which is
bit-exact against the CPU on a 28-case adversarial campaign
(11.6 M bits compared, zero differences, zero leaks, balanced stacks, exact
repeatability) and still takes the fast path on ordinary data. The head-wise
normalisation (`ssm_norm`) was **not** qualified — the session budget went into
the guard work — and is documented with its contract, its open questions and a
plan. No production code changed; `main` is untouched.

## 2. Answers to the completion questions

**1. Was the existing guard mathematically justified?** No. Its structure
(compare the double-single residual against the half-ulp distance minus an
error budget, with correct power-of-two tie handling, finiteness and exponent
bounds, and an explicit allowance for the incumbent's own binary64 error) is
sound, and its relative constants are conservative in the ordinary domain — but
it models **only relative error**. The device's DAZ/FTZ behaviour introduces an
*absolute* error that the budget does not contain, and it admits exact zeros
whose sign is order dependent.

**2. Was an actual numerical counterexample found?** Yes, two:

| # | Defect | Reproducer | Measured effect |
|---|---|---|---|
| F1 | subnormal residue flushed, guard certifies anyway | `evidence/counterexample-fixture.bin` (`B=1, n_v=2, n_k=1, s_k=128`, two operand pairs, `v=0`, `β=2⁵⁶`) | recovered kernel: **256/256 outputs wrong** (`0x99326b9e` vs `0x99326bb4`, 22 ulps) and **32 512/32 768 state elements wrong**, with every row on the *fast* path |
| F2 | order-dependent signed zero | `signed_zero` campaign fixture | recovered kernel: **8 192/32 768 state elements wrong** (`evidence/signed-zero-recovered-kernel.log`) |

**3. What changed and why.** `metal/r003f4c2-kernels.metal` is a copy of the
recovered kernel with four guard changes: an absolute FTZ floor of 2⁻¹¹² added
to every budget (dot/delta/correction/output, scaled with `|β|` and `|scale|`
where appropriate), a minimum result exponent `he ≥ 27` (so `half_ulp ≥ 2⁻¹²⁴`
and the compared residual can never be flushed into a different decision), a
minimum budget (`err ≥ 2⁻¹²⁰`, so the margin itself is never deleted by DAZ),
and exclusion of exact zeros from the fast domain plus a non-zero-accumulation
requirement. Everything else — the kernel structure, the exact software-binary64
fallbacks and the general path — is unchanged. New tooling: a device
arithmetic probe, a bit-exact Python model of both sides (validated against
hardware), a fixture-driven harness with chunked execution, GPU-owned state and
repeatability, and a deterministic Counterexample builder.

**4. Is strict GPU DeltaNet ready for production integration?** Not yet, but the
numerical blocker is removed. The corrected kernel is a *qualified reference
component*: exact on its domain with exact fallback elsewhere. Remaining work is
integration engineering plus the verification list in
`R003F4C3-HANDOFF.md` (two-context/two-layer state tests, fault injection,
NaN-payload behaviour, acceptance statistics on real activations, whole-model
gates).

**5. Is recurrent head normalisation qualified?** No — see
`HEAD-NORMALIZATION.md`. No defect was found; no device qualification was
completed. The same FTZ exposure class applies to its double-single stage and
must be checked before it, or the already-integrated R003.F.4B RMSNorm fast
path, is relied upon.

**6. Exact numerical test coverage and results.**

* Corrected kernel, bounded campaign of **28 cases** (`evidence/delta-campaign.json`):
  `52 288` output elements and `2 851 028` state elements
  (**11 613 264 bits**), **0 differing elements**, **0 repeat differences**
  (21 cases repeat after a state re-upload), **0 stack-balance failures**,
  **0 leaked buffers/command groups**, **0 nonzero exit codes**. Coverage:
  real 27B (`n_v=48, n_k=16`) and 0.8B (`n_v=16, n_k=16`) shapes; `s_k ∈
  {6,7,127,128,129}` (general path and tails); `B` up to 5 with irregular chunk
  splits (`1 2 2`, `2 1`, `1 1`, `1 2`); zero/identity/sparse/dense states;
  wide dynamic range; near-cancellation and catastrophic cancellation;
  rounding-boundary values; `±0`; subnormal and extreme finite values;
  Inf/NaN combinations; decay `1.0`, `2⁻⁶⁰` and `exp(−70)`; `β ∈ {0, subnormal,
  1, 2⁵⁶, 0.3}`; state-update cancellation; guard-boundary magnitudes
  (products at `2⁻¹⁰¹`, `2⁻⁹⁹`); and the archived F1 counterexample.
* R003.F.4C.1 24-check DeltaNet suite re-run against the corrected shader:
  **24/24 PASS** (`evidence/r4c1-suite-corrected-kernel.log`).
* Recovered-kernel baseline in this session: 24/24 PASS
  (`evidence/baseline-recovered-kernel-r4c1-suite.log`) — i.e. the R003.F.4C.1
  evidence reproduced here, and it did *not* detect either defect.
* Independent model agreement: the Python model matches the native CPU and the
  GPU bit-for-bit, and predicts the device's fast/fallback decisions.

**7. Actual measured component performance versus native CPU.** GPU
microbenchmark (27B shape, `B=1`, 20 warm iterations, **debug layer on**):
corrected kernel **609.2 µs**, recovered kernel **677.8 µs** per client
round-trip — the difference is inside run-to-run noise and is *not* a speed-up.
The native CPU per-step time was **not** measured in this assignment; prior
evidence (R003.F.4B) puts the 48-layer CPU DeltaNet island at ≈ 9.6–10 ms/step.
GPU-execution time was not separated from submission/synchronisation overhead.
See `PERFORMANCE-ANALYSIS.md`.

**8. Fast-path acceptance and fallback rates** (model-derived; the model
reproduces the device's decisions bit-for-bit). Ordinary random data: delta
100 % fast, output ≥ 99.6 % fast. Across the adversarial campaign the mix is
about 50/50 for the delta step (zero-containing, subnormal, small-magnitude and
out-of-guard-decay rows fall back) and 85 %/15 % for the output step. The
corrected floor adds rejections only in small-magnitude rows.

**9. Persistent-state and independent-context validation.** Single-context,
single-layer GPU-owned state is validated: chunked execution with irregular
boundaries, multi-token sequences, reset-by-upload and exact repeatability, all
with zero differences and no leaks (`PERSISTENT-STATE-VALIDATION.md`).
**Interleaved independent contexts, multi-layer offsets, failure recovery and
dirty-state transitions were not exercised.**

**10. Remaining uncertainties / blockers.** NaN-payload fidelity of the exact
fallback versus the NEON reference; the absolute-root constant's dependence on
the measured device behaviour (mitigated by the proposed start-up probe
self-test); unmeasured acceptance rate on real activations; head-normalisation
qualification; and the R003.F.4B RMSNorm fast path's exposure to the same FTZ
class.

**11. Recommended next assignment.** R003.F.4C.3 as specified in
`R003F4C3-HANDOFF.md`, but with head-normalisation qualification as its first
milestone and a re-examination of the integrated R003.F.4B RMSNorm fast path
under the F1 argument.

**12. Commits.** Starting `80575f2`; milestone `77fd9e1` (probe, model,
counterexample, corrected guard); final commit recorded at the end of this
report. Working tree clean, single worktree, `main` untouched.

**13. Model identity, duration, expenditure.** MiniMax-M4 / OpenRouter
(`max` variant), read from the runtime session database. Wall-clock duration of
this session ≈ 1 h. **Expenditure: not available in this environment and
therefore not reported.**

## 3. Deliverables

| File | Content |
|---|---|
| `DELTANET-NUMERICAL-CONTRACT.md` | exact incumbent arithmetic vs Metal candidate, device facts, equivalence analysis |
| `GUARD-ANALYSIS.md` | guard obligations, findings F1–F5, correction, claim separation |
| `CANDIDATE-DISPOSITIONS.md` | per-candidate integration dispositions |
| `HEAD-NORMALIZATION.md` | head-norm contract, inherited vs new justification, plan |
| `PERSISTENT-STATE-VALIDATION.md` | what was and was not validated |
| `PERFORMANCE-ANALYSIS.md` | bounded timing, memory, acceptance rates, caveats |
| `R003F4C3-HANDOFF.md` | integration handoff |
| `evidence/` | probe raw bits, counterexample fixture + device results + record, signed-zero logs, R4C1 regression, 28-case campaign JSON + per-case logs, archive integrity |
| `metal/` | `probe_ftz.metal`, corrected `r003f4c2-kernels.metal`, tables, assembled `kernels.metal` |
| `forth/` | `probe-ftz.fs`, `qualify-delta-fixture.fs`, `qualify-delta-r4c1-regression.fs` |
| `tools/` | `delta_model.py`, `fixture_tool.py`, `campaign.py`, `make_counterexample.py`, `assemble_kernels.py`, `run_qual.py` |

## 4. Reproduction

```sh
# 1. device arithmetic behaviour (DAZ/FTZ, contraction, NaN payloads)
python3 experiments/r003f4c2-metal-deltanet-qualification/tools/run_qual.py \
    probe-ftz 300 \
    experiments/r003f4c2-metal-deltanet-qualification/forth/probe-ftz.fs

# 2. single fixture, GPU vs incumbent CPU (corrected kernel)
python3 experiments/r003f4c2-metal-deltanet-qualification/tools/fixture_tool.py \
    gen --kind random --seed 1 --B 2 --out build/tmp/r003f4c2/fx.bin
python3 experiments/r003f4c2-metal-deltanet-qualification/tools/fixture_tool.py \
    run --fixture build/tmp/r003f4c2/fx.bin

# 3. the F1 counterexample (rebuild, then run against either kernel)
python3 experiments/r003f4c2-metal-deltanet-qualification/tools/make_counterexample.py \
    --out-fixture build/tmp/r003f4c2/ce.bin --out-json build/tmp/r003f4c2/ce.json
python3 experiments/r003f4c2-metal-deltanet-qualification/tools/fixture_tool.py \
    run --fixture build/tmp/r003f4c2/ce.bin --guard recovered \
    --shader experiments/r003f4c-metal-deltanet-conv1d/metal/kernels.metal

# 4. the full bounded qualification campaign
python3 experiments/r003f4c2-metal-deltanet-qualification/tools/campaign.py \
    --json experiments/r003f4c2-metal-deltanet-qualification/evidence/delta-campaign.json

# 5. R003.F.4C.1 suite against the corrected shader
python3 experiments/r003f4c2-metal-deltanet-qualification/tools/run_qual.py \
    r4c1-regression 900 \
    experiments/r003f4c2-metal-deltanet-qualification/forth/qualify-delta-r4c1-regression.fs
```

(`build/tmp/r003f4c2/lib/libforthbrain_metal.dylib` is this assignment's
locally built bridge, isolated from the shared `build/` library; it is rebuilt
from `experiments/r003f4c-metal-deltanet-conv1d/metal/bridge.m` with the
recipe in that experiment's `Makefile`.)

## 5. Repository and workspace status

* Branch `feature/metal-deltanet-conv1d`, not merged; `main` at `4d9b354`
  untouched; single worktree; no external directories created.
* Archive integrity: `19` paths changed under `experiments/` since `80575f2`,
  all inside this assignment's directory (`evidence/archive-integrity.json`,
  `ok = true`).
* No assignment-owned processes remain (`build/tmp/r003f4c2/pids` empty and
  verified).
* Disposable artifacts live only under `build/tmp/r003f4c2/`; the evidence
  promoted into `experiments/` includes the counterexample fixture, the raw
  probe bits, the campaign JSON and per-case logs.
* `tool` note: `build/tmp/r003f4c2/lib` (the locally built bridge) is disposable
  and was not committed.
