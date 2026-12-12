# 009I.5C.R — Performance Evidence Review

## 1. Summary

The 009I.5C performance campaign contains three classes of evidence. They do not
carry equal weight.

| Evidence class | Host conditions | Usable for absolute timings? | Usable for relative speedups? |
|---|---|---|---|
| Isolated kernel A/B (`kernel-performance-results.json`) | Battery, Blender ~85–92% CPU, MoonSweepers ~60–89% CPU | **No** | **Partially** — directionally, with wide ranges |
| Complete-model prefill/decode (`complete-model-performance-results.json`) | Same heavy load | **No** | **Weakly** — `n = 2` reps under varying load |
| Standalone server comparison (`server-performance-results.json`) | Battery; initial capture hit a 96.4 s cold-mmap spike; warm matched re-run afterwards | **Yes, with caveats** | **Yes** — this is the most credible evidence |

The 009I.5C report itself acknowledges a measured `~10.7×` load slowdown on an
isolated kernel check (`3,986 us` under load versus `373 us` earlier in the same
session). This review quantifies the same contamination at the complete-model
level and finds it is **larger than the report's own speedup claims**.

## 2. Material finding: complete-model timings are load-contaminated by 10–20×

### 2.1 Independent measurement on a clean host

This assignment re-measured the same 0.8B configuration on a clean host
(AC power, load average 1.85–2.20, no Blender, no MoonSweepers, `llama-server`
resident but idle), using the same settings (`nw = 8`, `B = 8`, `ctx = 4096`,
`max_new = 8`) and **complete-logit** equivalence checks.

| Prompt | Config | 009I.5C (loaded host) | 009I.5C.R (clean host) | Ratio |
|---|---|---|---|---|
| `w2` (22 tok) | incumbent | `2.458 s` (`8.95 tok/s`) | `0.1245 s` (`176.7 tok/s`) | **19.7×** |
| `charcard` | incumbent | `20.427 s` for 221 tok (`10.82 tok/s`) | `1.0362 s` for 185 tok (`178.5 tok/s`) | **16.5×** |

The independent clean-host figure of `176.7 tok/s` for the 22-token prompt matches
the 009I.4D clean-host measurement of `185 tok/s` almost exactly, which is strong
independent corroboration that the 009I.5C complete-model numbers were dominated by
concurrent owner CPU load rather than by the engine.

### 2.2 Consequence for the reported speedups

| Prompt | 009I.5C reported speedup | 009I.5C.R measured speedup (clean host) |
|---|---|---|
| `w2` (22 tok, `B = 8`) | **1.471×** | **1.036×** |
| `charcard` (`B = 8`) | **1.110×** (221 tok) | **1.029×** (185 tok) |

The 009I.5C report's claim that `r002-gemm` improves small-model complete prefill
"up to 1.471×" is **not supported on a clean host**. The correct figure is
approximately **1.03×**.

This is consistent with two other pieces of evidence:

1. The 009I.5C **server** comparison, which was run after the load subsided, reports
   only `+0.8%` to `+3.5%` on the 27B.
2. The bottom-up cost model in `prefill-profile-results.json` predicts a
   `1.0268×` component-level speedup for the R002 GEMM substitution at 27B shapes.

All three independent lines now agree at roughly `+3%`. The `1.20–1.49×` isolated
kernel gains are real at the kernel level but do **not** translate into
double-digit end-to-end gains, because BF16/FP16 GEMM is a minority of prefill
work.

### 2.3 Consequence for the 27B standalone figures

The archived 27B standalone character-card result — `100.000 s` → `92.747 s`
(`0.80 tok/s` → `0.86 tok/s`, `1.078×`) — is contaminated in the same way:

- The archived 27B server Turn 1 measured `14.34 s` for `169` prompt tokens
  (`11.7 tok/s`) under comparable conditions, i.e. **14.7× faster** than the
  standalone figure for a comparable workload.
- The archived initial server capture recorded a `96.40 s` cold-mmap/load spike
  for incumbent Turn 1, numerically almost identical to the `100.000 s` standalone
  prefill.
- The standalone figure is suspiciously round (`100.000 s`) and is a median of
  only `n = 2` repetitions.

**Assessment:** the 27B standalone complete-model numbers should **not** be quoted
as production-relevant timings. The `+7.8%` relative figure has `n = 2` under
varying load; the archived server comparison (`+0.8%` Turn 1, `+3.5%` Turn 2) is
the more credible evidence and is consistent with the bottom-up model.

## 3. Independent kernel A/B reproduction

Two representative 27B-shaped kernel A/B comparisons were reproduced on the clean
host using the real production pooled dispatch (`nw = 10`, `B = 8`), medians of
three blocks:

| Shape | Incumbent | `r002-gemm` | Speedup | 009I.5C archive |
|---|---|---|---|---|
| `27b_attn_q` (`12288 × 5120`, `B = 8`) | `4,399 us` | `3,925 us` | **1.121×** | `1.081×` median, range `0.931–1.268×` |
| `27b_attn_k`/`attn_v` (`1024 × 5120`, `B = 8`) | `364 us` | `256 us` | **1.422×** | `1.243–1.257×` |

And one 0.8B shape:

| Shape | Incumbent | `r002-gemm` | Speedup | 009I.5C archive |
|---|---|---|---|---|
| `08b_attn_q` (`4096 × 1024`, `B = 8`) | `283 us` | `193 us` | **1.466×** | `1.289–1.489×` |

The independent clean-host kernel results are **consistent with, and in two cases
slightly better than, the archived figures**. The kernel-level gains claimed by
009I.5C are therefore reproduced. It is the *end-to-end translation* of those
gains that the archive overstates (§2.2).

## 4. Benchmark comparability checks

| Check | Result |
|---|---|
| Identical input buffers between candidate and incumbent | **Yes** — verified by construction in `probes/num-probe.fs` (shared `W`/`X`, separate `Y`/`yref`) |
| Identical numerical mode | **Yes** — both sides run under the same `TIER-FUSED2` profile; the candidate dispatcher is qualified `TIER-FUSED2` |
| Identical cache conditions | **Yes** within a run — alternating forward/reverse rounds on one resident model instance |
| Identical threading | **Yes** — `nw = 10` (27B) / `nw = 8` (0.8B) for both sides |
| Correct incumbent selected | **Yes** — `gemm-{bf16,f16}-f32-raw` is the production incumbent; `gemv-*-f32-forth-fused2` for `B = 1`. Confirmed by reading `src/gemm-native.fs` and by the byte-parity result |
| Actual candidate invocation | **Yes** — the 009I.5C archive's counting proxies (`f16_raw_calls = 2736`, `f16_inline_calls = 216`, `bf16_raw_calls = 1440`) and this assignment's independent sweeps confirm the candidates execute |
| Numerical equivalence | **Yes** — `0` differing bytes across 8,496 independent cases and across every complete-model run |
| Calculated speedups | **Recomputed and confirmed arithmetically** for the archived figures; the 27B `1.0782×` is `99999771 / 92746790`, the 0.8B `1.471×` is `2458 / 1671` — arithmetic is correct, the inputs are the problem |

## 5. Timing variability

| Workload | Variability observed |
|---|---|
| 009I.5C 27B standalone `w2` `B = 4` decode, `r002-gemm` | `17.41 s` vs `32.71 s` between two repetitions — a **1.88×** swing |
| 009I.5C 27B standalone `charcard` prefill | `n = 2`; incumbent `99.76–100.23 s`, `r002` `89.79–95.70 s` (non-overlapping, but only two samples) |
| 009I.5C 27B server Turn 1 | initial capture `96.40 s` (cold mmap) versus `14.34 s` warm — a **6.7×** swing |
| 009I.5C.R 0.8B production (clean host) | incumbent `125.6 / 123.4 ms`; `r002` `120.7 / 119.7 ms` — ranges do not overlap, `n = 2` per config |

The `1.88×` decode swing and the `6.7×` server swing show that the archived 27B
campaign was operating in a regime where single measurements are not stable enough
to support two-significant-figure speedup claims.

## 6. Throughput improvement versus elapsed-time reduction

The archived results conflate two distinct quantities:

- **Throughput** (`tok/s`) is `tokens / elapsed`.
- **Elapsed-time reduction** is what a user experiences as TTFT.

For a fixed prompt length these move together, but the archive reports both
`prefill_tps` and `ttft_us` as separate "speedups" that are numerically identical
in every case (`1.0782` / `1.0782`, `1.0081` / `1.0081`, `1.0349` / `1.0335`). They
are the same measurement expressed twice, not two independent confirmations.

The owner's stated problem is **waiting for initial generated content**, i.e. TTFT.
The relevant metric is therefore elapsed prefill time, and the relevant archived
evidence is the warm server comparison: `14.3423 s` → `14.2270 s` (Turn 1) and
`2.6724 s` → `2.5857 s` (Turn 2). Those are the numbers that matter, and they show
`+0.8%` and `+3.5%`.

## 7. Is retaining incumbent GEMM as the default justified?

**Yes — more strongly than the 009I.5C report argued.**

The report's rationale for keeping `incumbent` as the default rested on
Q8_0 dominance capping the 27B gain. This review strengthens that conclusion:

1. The end-to-end gain is approximately `+3%` on both the 0.8B (independently
   measured) and the 27B (archived server, plus the bottom-up model), not the
   `+11%` to `+47%` claimed for the 0.8B.
2. `r002-gemm` is byte-identical to the incumbent, so there is no correctness
   argument either way.
3. The candidate adds two extra dispatch branches, an extra `l1tile` code path
   with `~40.1 KiB` of stack scratch, and a `K > 16384` guard whose **absence is a
   correctness hazard** (independently confirmed in
   `production-dispatch-verification.json`).
4. The measured `27b_attn_q` kernel gain on a clean host is `1.121×`, and the
   archived range for that shape (`0.931–1.268×`) includes values below 1.0.

Retaining `incumbent` as the default is therefore correct on performance grounds,
and the opt-in `--gemm r002` / `/gemm r002` / `FORTHBRAIN_GEMM` surfaces remain
appropriately available.

## 8. Findings

| # | Severity | Finding |
|---|---|---|
| P1 | **Material (evidence, not code)** | The 009I.5C complete-model timings were measured under heavy concurrent owner CPU load and are inflated by 16–20×. The claimed `1.471×` small-model complete-prefill gain does not reproduce; the clean-host figure is `1.036×`. The `100.0 s → 92.7 s` 27B standalone figures should not be quoted as production timings. |
| P2 | Minor | The archived 27B standalone speedups rest on `n = 2` repetitions in a regime with observed `1.88×` and `6.7×` swings. |
| P3 | Minor | `prefill_tps` and `ttft` "speedups" are the same measurement reported twice, not independent confirmations. |
| P4 | Informational | The isolated kernel gains (`1.20–1.49×`) **do** reproduce on a clean host (`1.121×`, `1.422×`, `1.466×` on the shapes tested here). |
| P5 | Informational | Raw measurement logs referenced by the 009I.5C archive (`build/tmp/009i5c/logs/`) no longer exist; only summarized JSON survives. See `archive-integrity.json`. |

None of these findings affects the correctness, dispatch or lifecycle verification
of the integration. They affect the **magnitude** of the reported performance
benefit and the durability of the raw evidence.
