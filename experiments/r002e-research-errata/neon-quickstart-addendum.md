# R002.E — Neon quick-start addendum

**Authoritative addendum for the imminent Gemini Neon `R002` hardware
optimization assignment.** Where this document and the `R002.S` / `R002.P`
preparation documents disagree, **this document wins**. The historical documents
are preserved unchanged as the record of what was prepared.

- **Starting commit:** `bca6d3c81ebf34e6d8a231ddf1fc5a586d7f7459`
- **Corrections from:** `R002.V` (claims verification) and `R002.B` (benchmark
  round), applied in `R002.E`.

## 1. Tools: what to use

| Historical preparation tool | Status | Use instead |
|---|---|---|
| `r002s/tools/bench-kernels-small.fs` | bandwidth mislabelled by 10⁶; **do not use for values** | `r002e/tools/r002e-kernel-bench.fs` |
| `r002p/tools/r002p-harness.fs` + `r002p-common.fs` | crashes on the documented wrong-candidate commands; defective input fill; **do not use** | `r002e/tools/r002e-harness.fs` + `r002e/tools/r002e-common.fs` |
| `r002p/tools/r002p-wrong-candidates.fs` | memory-unsafe (transposed indexing, out-of-bounds reads) | `r002e/tools/r002e-wrong-candidates.fs` |
| `r002p/USAGE.md`, `r002p/REPORT.md` §7 reproduction commands | superseded | `r002e/harness-reproduction-corrections.md` §4 |
| `r002s/current-bottlenecks.json` (`fresh_r002s_kernel_measurements_small_model`) | 4 of 6 entries unverifiable against the archived raw log | `r002e/corrected-measurements.json` |
| `r002s/memory-traffic-analysis.md`, `r002s/estimated-performance-ceilings.md` | weight traffic confirmed; DRAM ceiling superseded | §3 below |

Corrected tools are drop-in for the same models, tensors, shapes, worker counts
and warmup/median protocol; they add explicit pool-safety, a serial reference
for verdicts, and auditable bandwidth units.

## 2. Harness usage rules (new, mandatory)

1. Register a kernel with `r002e-register-safe` **only** if it implements the
   `( W x y M K -- )` contract for pooled chunks **and** is re-entrant. Anything
   registered through the three-argument `r002p-register` is treated as unsafe
   and is never dispatched through the pool.
2. A case at `nw>1` whose candidate is unsafe is **skipped before dispatch**
   (`R002E SKIP … reason=candidate-not-pool-safe`). Do not work around this.
3. The reference buffer for every verdict is computed **serially**. Never
   compute a portable reference through the pool: pooled portable execution
   showed run-to-run variation (1/60 repetitions with corrected inputs, 6/60
   with the historical fill) — see `oracle-repeatability-assessment.md`.
4. Weight fills must be row-major with full coverage
   (`r002e-fill-w-u16-finite`). The historical fills covered 25.07% of the
   `real-attn-q` weight buffer and wrote out of bounds whenever `M < K`.

## 3. Superseded values

| Value | Historical | Corrected | Source |
|---|---|---|---|
| CPU DRAM read ceiling | `127.15 GB/s` @ 10 threads | `123.35–126.00 GB/s` across 4–16 threads; `125.42` @ 10, `126.00` @ 8 | `R002.B` `hw-dram-read-bw` |
| `0.8B` Q8_0 `ffn_gate` 1 worker | `62.9 GB/s` (JSON) / `60.93` (archived raw) | archived-raw `60.93`; fresh R002.E median `69.63` (`61.90–69.63`) | `corrected-measurements.json` |
| `0.8B` FP16 `attn_q` 1 worker | `21.3` (JSON) / `23.30` (archived raw) | archived-raw `23.30`; fresh median `23.30` (`19.88–23.37`) | same |
| `0.8B` BF16 `attn_q` 1 worker | `21.6` (JSON) / `21.13` (archived raw) | archived-raw `21.13`; fresh median `21.56` (`19.15–21.62`) | same |
| BF16/FP16 single-worker band | `21.3–21.6 GB/s` | approximately `21–23 GB/s`; FP16-vs-BF16 ordering is not established | `bandwidth-corrections.md` §7 |
| Decode weight traffic per token | `29,526,829,056 B` | `29,526,849,536 B` (+0.0001%) — confirmed | `evidence/weight-traffic.json` |
| Theoretical decode ceiling | `4.31 tok/s` @ `127.15 GB/s` | `4.3063 tok/s` @ `127.15`; **`4.247 tok/s` @ `125.4 GB/s`** | same |
| Oracle gate expectation | "rejects the FP32-accumulating candidate 5/5" | **does not**: a memory-safe binary32-accumulation kernel passes `19/19` at `1e-5` | `harness-reproduction-corrections.md` §6 |
| Oracle gate `nw=8` case | "always differs by 3 bytes" | **run-dependent**: pooled portable reference varies 1/60 (corrected fill) or 6/60 (historical fill) | `oracle-repeatability-assessment.md` |

## 4. Corrected baseline for R002

| Workload | Corrected reference |
|---|---|
| `27B` decode, 10 workers, batch 8 | `3.63–3.65 tok/s` (`R002.B` decode bench); sweep medians `281.2 ms/token` at 8 workers, `292.4` at 10 — 8 and 10 are effectively tied, and the sweep ran under external load |
| `0.8B` decode, 8 workers, batch 8 | `69.6–70.3 tok/s` (`14.04 ms/token` in the sweep) |
| `0.8B` portable decode, 1 worker | `4,730–4,778 ms/token`; native 1 worker `53.5–55.2 ms/token` (identical greedy token streams) |
| Kernel bandwidth | see §3; treat single-run values as one sample, not a stable reference |

## 5. Does the primary target remain justified?

**Yes — BF16/FP16 binary64-preserving projection acceleration remains the
primary target, with corrected numbers and tighter acceptance rules.**

- The finding the target rests on is confirmed by every capture: at one worker
  the BF16/FP16 path is roughly `2.6–3.2×` slower than the Q8_0 path
  (`~21–23 GB/s` versus `~61–70 GB/s`), and it accounts for `4.89 GB` of the
  `29.53 GB` per-token weight traffic (16.6%) plus the LM head.
- The decode headroom is unchanged in substance: the measured best `27B` decode
  (`~3.56–3.63 tok/s`) sits at roughly `84–86%` of the corrected arithmetic
  ceiling (`4.25 tok/s` at `125.4 GB/s`), so the remaining headroom is small —
  about `1.17–1.19×`. **Neon should expect single-digit percentage gains on
  decode, not a step change**, and should treat the DRAM ceiling as the binding
  constraint.
- Prefill headroom is larger and is dominated by portable elementwise and
  normalization work (`R002.S`, `R002.B`); batching already amortizes weight
  reads (`27B` Q8_0 `ffn_gate` batched GEMM `4.63×` at `B=8`).

## 6. Fallback target (Q8_0 / SMMLA) reassessment

The fallback remains the largest single decode lever (`24.62 GB` of the
`29.53 GB` per-token traffic), but the numerical evidence changes how it must be
specified:

- The accuracy reference for Q8_0 GEMV is the **portable binary64 scalar** path
  (`3.45e-9` RMSE, `0 ULP`); the production native `fused2` kernel measures
  `2.34e-8` and is **not established** as more accurate than pinned GGML
  unrepacked (`0.9944×` on real 27B data, `0.957–0.977×` on synthetic) — see
  `numerical-accuracy-erratum.md` §4.
- An SMMLA-based kernel would change the accumulation contract. It must
  therefore declare its contract explicitly and be gated by **byte identity at
  `nw=1`** against the contract it claims; the `1e-5` oracle gate cannot verify
  an accumulation contract (it passes a binary32-accumulating kernel `19/19`).
- If the goal is a *precision-preserving* default, SMMLA is not a drop-in for the
  binary64 contract; if the goal is a *reference-compatible* or explicitly
  performance-oriented profile, that must be stated in the numerical profile
  contract rather than implied.

## 7. Recommended acceptance criteria for R002

1. **Byte identity at `nw=1`** against the incumbent for any kernel claiming to
   preserve the binary64 contract. This is the only gate that detects
   accumulation-contract violations.
2. **Worker-count invariance** for native kernels: pooled output must equal the
   serial output (`R002.B` and this experiment observed `120/120` for
   `bf16.fused2`).
3. **Serial reference** for every verdict; never a pooled portable reference.
4. **Pool-safety declaration** before any `nw>1` dispatch.
5. **Raw quantity echo** for every derived number (bytes, microseconds), so
   bandwidth claims are auditable.
6. **Corrected, fully initialized inputs**; record coverage for any synthetic
   fill.

## 8. Authoritative reproduction commands

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export OPENBLAS_NUM_THREADS=1 TERM=dumb
T=experiments/r002e-research-errata/tools

# corrected kernel comparison harness (all documented scenarios)
gforth-fast $T/r002e-harness.fs
FB_R002P_REF=bf16.portable FB_R002P_CANDIDATE=bf16.fused2 FB_R002P_GATE=oracle gforth-fast $T/r002e-harness.fs
FB_R002P_KERNEL_FILE=$PWD/$T/r002e-wrong-candidates.fs \
  FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.offset gforth-fast $T/r002e-harness.fs

# corrected bandwidth benchmark and unit self-test
gforth-fast $T/r002e-kernel-bench.fs
FB_R002E_UNIT_SELFTEST=1 gforth-fast $T/r002e-harness.fs

# diagnostics
gforth-fast $T/r002e-oracle-repeatability.fs
gforth-fast $T/r002e-bf16-scratch-race-probe.fs
gforth-fast $T/r002e-fill-defect-probe.fs

# artifacts and focused tests
python3 $T/build_corrected_measurements.py
python3 $T/verify_weight_traffic.py
python3 $T/verify_archives.py
python3 -m unittest discover -s experiments/r002e-research-errata/tests -v
```

## 9. Open items for R002

1. **Pooled portable reference variability** (1/60 with corrected inputs) —
   unresolved; the shared `bf16-tmp` scratch in `src/bf16.fs` `bf16>f32` is the
   leading hypothesis but was **not** demonstrated by a direct probe.
2. **`bf16-tmp` shared scratch** — a real shared mutable cell used by the
   portable BF16 path; `r002e-bf16>f32` is a ready re-entrant reference
   implementation. Production code was not modified in this round.
3. **DRAM ceiling** — `125.4–126.0 GB/s` measured versus `127.15 GB/s`
   archived; re-measure under controlled conditions before using it as an
   acceptance bound.
4. **`27B` worker-count optimum** — 8 and 10 workers are effectively tied; the
   `R002.B` sweep ran under external load and should not be treated as a
   controlled scaling study.
5. **Small-tensor microbenchmark noise** — pooled `nw=8` cases varied by up to
   ~2× between runs on this host; use medians of several runs.
