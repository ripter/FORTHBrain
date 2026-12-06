# R002.E — Research errata and benchmark reproducibility corrections

**FORTHBrain — the programmable neural computer.**

A bounded correction round applying the defects independently identified by
`R002.V` (claims verification) and `R002.B` (benchmark round), and preparing a
reliable research environment for the imminent Gemini Neon `R002` hardware
optimization assignment. No new verification campaign and no new benchmark round
was performed; no production neural computation, worker scheduler, kernel
default, or numerical contract was modified.

- **Starting commit (expected and actual):**
  `bca6d3c81ebf34e6d8a231ddf1fc5a586d7f7459`
- **Final commit:** reported in the completion message.
- **Model used:** MiniMax-M4 (`openrouter`, `minimax/minimax-m4`) through the
  OpenCode harness. No Claude or Anthropic model was used and no subagent was
  delegated (`AGENTS.md` model authorization respected).
- **Duration:** session started `2026-12-06T01:11:00Z`; approximately 30 minutes
  of wall time to report completion.
- **Hardware:** Apple M3 Max (`12` P + `4` E cores, `128 GiB`), macOS `27.2.1`,
  Gforth `1.0.2` arm64, Python `3.14.8`, NumPy `2.5.3`. See
  [`environment.json`](environment.json).
- **Validated baseline:** `273/273` broad regression suite from `R002.V`
  (not re-run here, per scope).

## 1. Deliverables

| File | Contents |
|---|---|
| [`numerical-accuracy-erratum.md`](numerical-accuracy-erratum.md) | Erratum for the R001 local-accuracy claim; corrected wording |
| [`bandwidth-corrections.md`](bandwidth-corrections.md) | Unit defect, corrected tools, deterministic unit test, R002.S reconciliation, headroom |
| [`corrected-measurements.json`](corrected-measurements.json) | Machine-readable reconciliation built from evidence files |
| [`harness-reproduction-corrections.md`](harness-reproduction-corrections.md) | Crash cause, fill defect, corrected harness, replacement usage, results |
| [`oracle-repeatability-assessment.md`](oracle-repeatability-assessment.md) | Bounded repeatability investigation and attribution |
| [`neon-quickstart-addendum.md`](neon-quickstart-addendum.md) | Authoritative supersession list, corrected baseline, acceptance criteria |
| `tools/` | Corrected harness and core, corrected demonstration kernels, corrected kernel bench, diagnostics, artifact builders, archive verification |
| `tests/` | `20` focused tests (bandwidth units, harness reproduction, documentation and archive integrity) |
| `evidence/` | Raw captures for every claim in this report |

## 2. Corrected numerical claims (R001 accuracy)

`README.md` and `docs/research.md` no longer claim "lower local numerical error
on every evaluated operation family, by factors from about `1.96x` to `43,300x`".
The corrected statement, drawn from the `R002.V` recomputation of the archived
R001.1 raw results:

| Measure | Value |
|---|---:|
| Evaluated comparisons | `43` |
| FORTHBrain lower error | `31` |
| Ties within 1% | `10` |
| Marginal losses | `2` |
| Observed winning range | approximately `1.04x`–`54,988x` |

The corrected text distinguishes individual comparisons from operation-family
conclusions, distinguishes portable binary64 execution from production native
execution, states that the native `fused2` Q8_0 GEMV is **not established** as
more accurate than pinned GGML unrepacked, and states that isolated numerical
error measurements do not imply improved model intelligence, behavioural
quality, or complete-model accuracy. `docs/vision.md` roadmap rows were also
refreshed.

## 3. Corrected bandwidth measurements

Two archived tools (`r002s/tools/bench-kernels-small.fs` and
`r002p/tools/r002p-harness.fs`) printed `bytes / median_us * 1000` under the
label `GB/s` — `10⁶` times decimal GB/s. Historical files are preserved
byte-for-byte; corrected tools are in `tools/`.

| Quantity | Corrected formula |
|---|---|
| Decimal GB/s | `bytes / (µs × 1000)` |
| Binary GiB/s | `bytes / (µs × 1073.741824)` |

Reconciliation of `R002.S`'s JSON summary against its own archived raw log:

| Entry | JSON | Archived raw → corrected | Status |
|---|---:|---:|---|
| `q8_0_ffn_gate_nw1` | 62.89 | 60.928 | **unverified** |
| `q8_0_ffn_gate_nw8` | 99.98 | 99.984 | consistent |
| `f16_attn_q_nw1` | 21.29 | 23.302 | **unverified** |
| `f16_attn_q_nw8` | 108.94 | 110.376 | **unverified** |
| `bf16_attn_q_nw1` | 21.56 | 21.130 | **unverified** |
| `bf16_attn_q_nw8` | 104.86 | 104.858 | consistent |

The four inconsistent JSON values cannot be reconstructed from any archived raw
capture and are marked unverified rather than corrected. A targeted three-run
measurement with the corrected tool gives medians of `69.63` (Q8_0), `23.30`
(FP16) and `21.56` (BF16) GB/s at one worker, with wide spread on the pooled
cases. The interpretation and candidate ranking are unchanged; the quoted
`21.3–21.6 GB/s` band should read approximately `21–23 GB/s`, and the
FP16-versus-BF16 ordering is not established.

Weight traffic was independently recomputed from the GGUF tensor directory:
`29,526,849,536` bytes per token against `R002.S`'s `29,526,829,056`
(`+0.0001%`), confirming `R002.S`. The DRAM ceiling was re-measured in `R002.B`
at `123.35–126.00 GB/s` (4–16 threads), so the realistic arithmetic decode
ceiling is approximately `4.25 tok/s`, not `4.31 tok/s`.

## 4. Harness reproduction corrections

The documented `R002.P` wrong-candidate commands crashed with SIGSEGV. The
demonstrated cause is that the archived demonstration kernels index `W` and `x`
with swapped loop indices; at `nw>1` each worker receives a chunk-sized `W`
pointer, so the last worker's over-read runs past the allocation
(`2,096,126` bytes read from a `1,048,576`-byte chunk).

The same transposed-index defect is present in the historical core's weight
fills, which means **all archived `R002.P` case evidence was measured against
partially uninitialized weights** (25.07% coverage on `real-attn-q`; `3,069` of
`4,096` output rows exactly zero) and that `M < K` cases wrote out of bounds
(`tail-M128` shows `nan=9` in the archived self-check).

The corrected harness (`tools/r002e-harness.fs` + `tools/r002e-common.fs`) adds a
fail-closed pool-safety registry, a pre-dispatch gate, a serial reference for
every verdict, corrected fills, and corrected bandwidth units. All seven
documented replacement commands exit `0`:

| Scenario | Exit | PASS | FAIL | SKIP |
|---|---:|---:|---:|---:|
| self-check (byte gate) | 0 | 19 | 0 | 0 |
| oracle gate (portable vs incumbent) | 0 | 19 | 0 | 0 |
| archived `wrong.bf16.offset` | 0 | 6 | 8 | 5 |
| archived `wrong.bf16.f32acc` | 0 | 6 | 8 | 5 |
| archived oracle wrong | 0 | 7 | 7 | 5 |
| corrected `wrong.bf16.offset` | 0 | 8 | 11 | 0 |
| corrected `wrong.bf16.f32acc` | 0 | 8 | 11 | 0 |
| corrected `good.bf16.reentrant` (oracle) | 0 | 19 | 0 | 0 |

Rejection is numerical, not a crash: the memory-safe offset kernel is rejected
with `maxabs = 1.00000005960464` at `nw=1` **and** `nw=8`, and the memory-safe
binary32-accumulation kernel with `maxabs = 1.79e-7` at both worker counts.
Valid multi-worker experimental kernels remain supported.

**Acceptance-criteria consequence:** the `1e-5` oracle gate passes a
memory-safe binary32-accumulating kernel in `19/19` cases, so it cannot detect
accumulation-contract violations. Contract-preserving kernels must be gated by
byte identity at `nw=1`.

## 5. Oracle repeatability findings

`60` repetitions per input regime (`3` processes × `20`), identical case
(`real-attn-q`, `M=4096`, `K=1024`, `nw=8`), deterministic fill, pool
re-created per repetition:

| Input regime | Pooled portable reference varies | Pooled native candidate varies |
|---|---:|---:|
| Historical (defective) fill | `6/60` | `0/60` |
| Corrected fill | `1/60` | `0/60` |

Attribution: input initialization is a demonstrated contributing cause (the
defective fill explains most of the variation); worker partitioning, accumulation
order, and native execution instability are **ruled out** (the native candidate's
pooled output equals its serial output in `120/120` repetitions, and the
partition is a static, deterministic function of `nw` and `M`); harness behavior
is a demonstrated contributing cause (the archived harness computed its
reference through the pool). A residual `1/60` variation of the pooled portable
reference remains **unresolved**; the shared `bf16-tmp` scratch in
`src/bf16.fs` `bf16>f32` is the leading hypothesis but a direct probe observed
`0` mismatches, so it is not established. No correctness criterion was relaxed.

## 6. Does the overnight research target remain justified?

**Yes, with corrected numbers and tighter acceptance rules.** BF16/FP16
binary64-preserving projection acceleration remains the primary target: at one
worker the BF16/FP16 path is roughly `2.6–3.2x` slower than the Q8_0 path in
every capture, and it accounts for `4.89 GB` of the `29.53 GB` per-token weight
traffic plus the LM head. The decode headroom is small — the measured best `27B`
decode sits at roughly `84–86%` of the corrected `4.25 tok/s` ceiling — so Neon
should expect single-digit percentage decode gains. The Q8_0/SMMLA fallback
remains the largest decode lever but must declare its accumulation contract
explicitly and be gated by byte identity at `nw=1`.

## 7. Remaining limitations

1. The pooled portable reference still varies in `1/60` repetitions with fully
   initialized inputs; cause unresolved.
2. `src/bf16.fs` `bf16>f32` uses a shared scratch cell and is not re-entrant;
   documented, not modified (production code out of scope).
3. `R002.B` timings remain qualified by the external-load observation recorded
   in that experiment; no timing reruns were performed here.
4. Small-tensor microbenchmarks vary by up to ~2× between runs on this host.
5. The DRAM ceiling (`125.4–126.0` measured versus `127.15` archived) should be
   re-measured under controlled conditions before use as an acceptance bound.
6. The four unverified `R002.S` JSON bandwidth values cannot be reconstructed
   from archived evidence.

## 8. Validation performed

`python3 -m unittest discover -s experiments/r002e-research-errata/tests -v` —
**`20` tests, `0` failures** (`evidence/focused-tests.log`): bandwidth unit
conversions and dimensional consistency of every corrected tool row, the
reconciliation flags, all harness reproduction scenarios (no crashes; numerical
rejection; pre-dispatch skips; multi-worker support preserved), the fill-defect
measurements, the corrected documentation, and historical archive integrity.

## 9. Historical archive integrity

`tools/verify_archives.py` compares the Git tree blobs of every tracked file
under `experiments/` at the starting commit against the working tree:

| Item | Result |
|---|---|
| Historical archive files at `bca6d3c` | `1,286` |
| Missing | `0` |
| Changed | `0` |
| Recovery drafts | both untracked and byte-identical |

Recorded in [`archive-integrity.json`](archive-integrity.json).

## 10. Reproduction

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export OPENBLAS_NUM_THREADS=1 TERM=dumb
E=experiments/r002e-research-errata

python3 -m unittest discover -s $E/tests -p 'test_*.py' -v
python3 $E/tools/verify_archives.py
python3 $E/tools/build_corrected_measurements.py
python3 $E/tools/verify_weight_traffic.py
gforth-fast $E/tools/r002e-harness.fs
gforth-fast $E/tools/r002e-kernel-bench.fs
gforth-fast $E/tools/r002e-oracle-repeatability.fs
```

See [`neon-quickstart-addendum.md`](neon-quickstart-addendum.md) for the
authoritative tool, value, and command supersession list.
