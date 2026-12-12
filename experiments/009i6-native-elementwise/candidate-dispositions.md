# 009I.6 — Native Elementwise & Normalization Candidate Dispositions

| Operation | Candidate Word(s) | Numerical Parity | Dispatch Policy | Disposition |
|---|---|---|---|---|
| `op-silu-mul` | `silu-mul-f32-forth-neon` / `pool-silu-mul` (`ELEM-EXP-POOL-MIN = 2048`) | 0 differing bytes across all 598 Forth sweep cases (`n = 0..139264`, unaligned, in-place, partial-overlap, extremes, `nw = 1,4,8,10`) + `0/2053` Python IEEE-754 binary64 mismatches | Serial native (`silu-mul-f32-forth-neon`) in single mode or `n < 2048`; pooled (`pool-silu-mul`) when pool active and `n >= 2048` (plus contiguous `B * ff` FFN batching) | **Integrated (opt-in via `/elem native`, `--elem native`, `forthbrain-elem-on`)** |
| `op-rmsnorm` | `rms-norm-f32-forth-neon` | 0 differing bytes across all 42 sweep cases + adversarial Pass 1 binary64 / Pass 2 single-rounding controls + `0/2053` Python mismatches | Always serial NEON (`rms-norm-f32-forth-neon`) to preserve exact left-to-right Pass 1 binary64 sum | **Integrated (opt-in)** |
| `op-vec-add` (new `Defer` for `vec-add-f32`) | `vec-add-f32-forth-neon` | 0 differing bytes across all 37 serial cases + `0/2053` Python mismatches | Always serial NEON (`vec-add-f32-forth-neon`) in both single and pooled modes; serial NEON takes 0.3–16 us up to `n=40960` (18–37× faster than portable) without pool barrier risk | **Integrated (opt-in)** |
| `op-sigmoid-mul` | `sigmoid-mul-f32-forth-neon` / `pool-sigmoid-mul` (`ELEM-EXP-POOL-MIN = 2048`) | 0 differing bytes across all sweep cases (`nw = 1,4,8,10`) + `0/2053` Python mismatches | Serial native in single mode or `n < 2048`; pooled (`pool-sigmoid-mul`) when pool active and `n >= 2048` | **Integrated (opt-in)** |

## Notes on Host Contention During Operation Benchmarking
- Operation benchmarks at 10:11–10:14 AM ran concurrently with owner-operated
  `MoonSweepers.app` (PID 29776, ~96–140% CPU, load average 4.8–5.8), which
  inflated `pool-dispatch-empty` from `0.695 us/call` (measured clean at 10:02 AM)
  to `521 us/call`.
- Serial native improvements (`rmsnorm` 5.4–9.4×, `vec_add` 18–37×, `silu_mul` /
  `sigmoid_mul` 2.0–2.4×) and large-vector `pool-silu-mul` (`n=139264`: 3.93× vs
  incumbent, 1.66× vs serial) were already decisive even under load.
- Clean-host multi-worker crossover measurements will be collected in Step 7 if
  host load clears, or explicitly deferred under Section 14 if load persists.
