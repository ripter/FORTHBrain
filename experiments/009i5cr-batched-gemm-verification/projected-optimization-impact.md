# 009I.5C.R — Projected Complete-Model Optimization Impact

## 1. How to read this document

Every number below is an **Amdahl projection**, not a measurement.

```
projected speedup = 1 / (1 - s + s / f)
```

where `s` is a component's share of the reference total prefill time and `f` is an
assumed operation-level acceleration factor.

- `s` values come from `prefill-profile-results.json`, which is itself a bottom-up
  **model** (the 27B model was not loaded — see `prefill-bottleneck-assessment.md` §1).
- `f` values are **illustrative assumptions**. No kernel achieving them has been
  written or measured.
- The reference total is the 009I.4D clean-host figure of `71 ms/token` at `B = 8`
  (`568 ms` per batch). Using the load-contaminated 009I.5C server figure would
  inflate the residual share and deflate every projection below.

**None of these projections is a measured result.**

## 2. Component shares

| Component | Share of reference total |
|---|---|
| Q8_0 GEMM | 43.55% |
| Unmeasured residual (GDN + attention + RoPE + sync + copies) | 25.58% |
| BF16/FP16 GEMM | 14.44% |
| SiLU gated elementwise | 7.90% |
| RMS normalization | 4.92% |
| Vector add (residual) | 2.93% |
| Activation quantization | 0.68% |

## 3. Single-target projections

### 3.1 Native Q8_0 batched GEMM efficiency (share 43.55%)

| Assumed operation-level factor | Projected complete-model speedup |
|---|---|
| 1.5× | **1.170×** |
| 2× | **1.278×** |
| 4× | **1.485×** |
| Idealized elimination | **1.772×** |

This is the largest single lever. Even idealized elimination of the entire Q8_0
GEMM component would not reach 2×.

### 3.2 Native BF16/FP16 GEMM (share 14.44%)

| Factor | Projected speedup |
|---|---|
| 1.5× | 1.051× |
| 2× | 1.078× |
| 4× | 1.121× |
| Idealized elimination | 1.169× |

Already partly realized: the R002 substitution delivers a measured `1.0268×`
component speedup (`1.121×` on `attn_q`, `1.422×` on `attn_k`/`attn_v`). The
remaining headroom is small.

### 3.3 Native elementwise and normalization

| Target | Share | 1.5× | 2× | 4× | Eliminated |
|---|---|---|---|---|---|
| SiLU gated elementwise | 7.90% | 1.027× | 1.041× | 1.063× | 1.086× |
| RMS normalization | 4.92% | 1.017× | 1.025× | 1.038× | 1.052× |
| Vector add | 2.93% | 1.010× | 1.015× | 1.022× | 1.030× |
| **Combined (all three)** | **15.75%** | 1.058× | 1.085× | 1.133× | 1.187× |

Individually small. The reason to pursue them is not the Amdahl number but the
**risk profile**: these are portable single-threaded Forth loops with no
numerical-contract subtlety beyond matching an existing scalar reference, and
they are a serialized bottleneck next to 10-worker GEMMs.

### 3.4 Activation quantization (share 0.68%)

| Factor | Projected speedup |
|---|---|
| 2× | 1.003× |
| Eliminated | 1.007× |

**Not worth pursuing.** The same post-norm activation vector is re-quantized up to
four times per GDN layer at `K = 5120`; caching would save at most ~0.35%.

### 3.5 The unmeasured residual (share 25.58%)

| Factor | Projected speedup |
|---|---|
| 1.5× | 1.093× |
| 2× | 1.146× |
| 4× | 1.231× |
| Eliminated | 1.344× |

**These numbers are the least trustworthy in this document**, because the
component's internal composition is not established. A 2× factor on the residual
might mean 2× on GDN, or 2× on attention, or 2× on worker synchronization — three
very different engineering problems with very different costs.

## 4. Combined scenarios

| Scenario | Projected complete-model speedup |
|---|---|
| Q8_0 GEMM 2× + BF16 2× + all elementwise 4× | **1.709×** |
| Same, plus the residual halved | **2.187×** |

## 5. Is the ~2× throughput milestone realistic without GPU acceleration?

The stated milestone is approximately twice the current 27B prefill throughput
(currently ~13–15 tok/s in historical production workloads).

**Assessment: achievable, but not by any single optimization, and not on the
present evidence alone.**

What the evidence supports:

1. **A single target cannot reach 2×.** The largest component (Q8_0 GEMM, 43.6%)
   would need a `4×` operation-level factor — i.e. running at roughly the 10-worker
   SDOT compute ceiling — to reach `1.485×` on its own. Even idealized elimination
   of that component yields only `1.772×`.

2. **A coordinated three-target program reaches ~1.7×.** Q8_0 GEMM at 2×, BF16 at
   2×, and all elementwise at 4× projects to `1.709×`. Each of those factors is
   plausible but none is demonstrated.

3. **Reaching 2× additionally requires progress on the 25.6% residual**, which is
   currently unmeasured. Halving it on top of the three-target program projects to
   `2.187×`.

4. **The 2× factor on Q8_0 GEMM is the least certain assumption.** The existing
   kernel already runs at ~30% of the 10-worker SDOT ceiling and 4× above the DRAM
   floor, so headroom exists — but closing a 2× gap on an already-SDOT-based,
   already-batched, already-pooled kernel is a substantial kernel-engineering task,
   not a configuration change. The evidence-backed opportunity is narrower: the
   `5120 × 6144` shape (`ssm_out` on 48 layers, `attn_output` on 16 layers, 64
   calls per batch) achieves only `1.78×` per-token efficiency versus GEMV against
   `4.4–5.4×` elsewhere.

5. **Measurement uncertainty is material.** The residual's 25.6% share is derived
   from a 009I.4D reference total whose own elementwise component is stale by two
   orders of magnitude. If the true residual share is materially different, every
   projection here shifts.

**Recommendation:** treat 2× as a **program target across three assignments plus a
measurement milestone**, not as an acceptance criterion for any single assignment.
Do not commit to it as a guaranteed outcome.

## 6. Summary table

| Candidate | Share | 1.5× | 2× | 4× | Eliminated | Complexity | Numerical risk |
|---|---|---|---|---|---|---|---|
| Native Q8_0 GEMM efficiency | 43.55% | 1.170 | 1.278 | 1.485 | 1.772 | **High** | **High** (new reduction tree) |
| Unmeasured residual | 25.58% | 1.093 | 1.146 | 1.231 | 1.344 | **Unknown** | Unknown |
| Native BF16/FP16 GEMM | 14.44% | 1.051 | 1.078 | 1.121 | 1.169 | Medium | Medium |
| Native SiLU-mul | 7.90% | 1.027 | 1.041 | 1.063 | 1.086 | **Low** | **Low** |
| Native RMS norm | 4.92% | 1.017 | 1.025 | 1.038 | 1.052 | **Low** | **Low** |
| Native vector add | 2.93% | 1.010 | 1.015 | 1.022 | 1.030 | **Low** | **Very low** |
| Activation quantization | 0.68% | 1.002 | 1.003 | 1.005 | 1.007 | Low | Low |

**All values are projections under stated assumptions. None is a measured result.**
