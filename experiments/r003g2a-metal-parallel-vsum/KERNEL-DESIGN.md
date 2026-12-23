# R003.G.2A — Kernel Design: Strict Output-Parallel Attention Value Accumulation

## 1. Sources

- Incumbent production strict V accumulation:
  `experiments/r003f4d-metal-full-attention/metal/r003f4d-kernels.metal`
  (`r4d_attn_vsum_f32_exact`, assembled into
  `experiments/r003f4d-metal-full-attention/metal/kernels.metal`), dispatched
  by `g4-rec-vsum` in
  `experiments/r003f4d-metal-full-attention/forth/metal-full-attention.fs`.
- R003.G.1 diagnostic candidate:
  `experiments/r003g1-metal-performance-characterization/metal/r003g1-diag-kernels.metal`
  (`diag_attn_vsum_f32_exact_perdim`), measured in `run_fidelity_cost.py`.
- Numerical contract: `experiments/r003f4d-metal-full-attention/ATTENTION-NUMERICAL-CONTRACT.md`.
- Qualification evidence: `evidence/diagnostic-reproduction.json`
  (raw samples, shader hashes, geometry, bit comparisons, host snapshots).

No historical archive file was modified. The diagnostic shader is loaded
read-only and appended only inside the reproduction harness, matching the
R003.G.1 method.

## 2. Incumbent execution geometry

`r4d_attn_vsum_f32_exact` maps one thread to `(row = b*nh+h, group g)` and
handles up to 64 contiguous V dimensions per thread:

- Dispatch (production `g4-encode`, `fbm_group_encode` uses Metal
  `dispatchThreads:grid threadsPerThreadgroup:`): grid
  `(groups, B*nh, 1)`, threads `(32, 1, 1)`, where `groups = ceil(hd/64)`.
- At 27B decode (`B=1, nh=24, nkv=4, hd=256, L=547`): `groups=4`, grid
  `(4,24,1)` → **96 total threads** (24 threadgroups of 32 threads with only
  4 active x lanes each). At 0.8B decode (`B=1, nh=8, nkv=2, hd=256,
  L=547`): `groups=4`, grid `(4,8,1)` → 32 total threads.
- Each thread declares `uint acc[64]`, initializes all 64 accumulators to
  `+0.0f` bits, loops `i=0..nvalid-1` and performs 64 exact guarded fmas per
  position. With only 96 active threads on a 40-core / 1280-lane GPU, SIMD
  lane occupancy is ~7.5% and the 64-element accumulator array adds register
  pressure. This is the occupancy/implementation bottleneck identified by
  R003.G.1, not DRAM bandwidth (effective logical V bandwidth ~2.3 GB/s vs
  ~379 GB/s measured streaming read).

The incumbent is retained unchanged and remains selectable as reference and
fallback.

## 3. Output-parallel geometry and work mapping

The candidate changes only the parallel decomposition:

- One thread per independent output element `(b, h, d)`:
  - dispatch grid `(hd, B*nh, 1)`, threads `(32, 1, 1)`.
  - At 27B decode `B=1, L=547`: grid `(256, 24, 1)` → **6,144 total
    threads** = 192 full 32-lane threadgroups (every group has 32 active
    lanes because `hd=256` is a multiple of 32); ~4.8 threadgroups per
    GPU core. Each thread holds one accumulator (`acc=0u`) with ILP 1 and a
    dependent serial FMA chain over `i=0..nvalid-1`.
  - At 0.8B decode `B=1`: grid `(256, 8, 1)` → 2,048 threads / 64 full
    threadgroups. Batched prefill multiplies `grid.y= B*nh` (e.g. 27B B=32 →
    `(256, 768, 1)` = 196,608 threads).
- Parallelized axis: independent output elements `(b,h,d)` (and query rows).
  The reduction over KV positions is **not** parallelized, tiled, tree-summed
  or reassociated.
- Each thread executes exactly:
  `acc = fma(prob[i], V[i,hkv,d], acc)` for `i = 0 .. nvalid-1` sequentially,
  starting from `+0.0` (`uint acc = 0u`), then writes the raw 32-bit result.
  This is the same arithmetic operation, operand order, and helper as the
  incumbent per output element, so every output bit is preserved without
  assuming that a parallel reduction over the position axis would round the
  same way.
- Bounds: `row >= B*nh || d >= hd` returns; no threadgroup shared memory or
  barriers; every output element is written by exactly one thread; there are
  no inter-thread reductions and no writes outside `[B, qdim]`. Unused
  `R4dVsumParams.groups` is ignored (the Forth dispatcher must pass `hd` as
  grid.x for this kernel; incumbent keeps `groups` as grid.x).

## 4. Arithmetic precision, rounding, and exceptional values

The candidate calls the incumbent exact helper `r4d_f32_fma_bits`
(`r003f4d-kernels.metal`), compiled with `fastMathEnabled = NO`
(`compile_flags = 0`):

- Exact IEEE binary32 fused multiply-add with round-to-nearest-even,
  including subnormal inputs/results and signed zeros.
- Guarded fast path: if all three operands and the resulting fma are finite
  normal binary32 exponents `1..254`, hardware `fma()` is correctly rounded
  RNE and returns the same bits as the exact integer path (qualified in
  R003.F.4D: 0 diffs on 20,000-case fixture; 0 diffs on normal-domain subset).
- Otherwise (zero, subnormal, overflow/underflow, Inf, NaN, cancellation to
  subnormal), it runs the exact integer `R4dXf32` path. NaN propagation
  follows ARM AArch64 priority: signaling before quiet; within a class for
  FMA addend `c`, then `a`, then `b`; payload preserved/quieted. `0*inf` and
  `inf-inf` yield canonical quiet NaN. Subnormals are never flushed.
- Because both kernels call the same helper in the same `i` order with the
  same initial `+0.0f` bits, exceptional-value behavior is identical per
  output element. Qualification (Milestone 2) exercises signed zeros,
  subnormals, cancellation, large/small finite values, Inf/NaN payloads,
  zero/sparse/concentrated probabilities, tails, and repeatability against the
  native CPU attention V accumulation and the strict Metal incumbent.

## 5. KV layout, strides, addressing, and GQA

Both kernels require:

| Parameter | Meaning | Production value |
|---|---|---|
| `B` | query rows in current batch | 1..32 |
| `nh`, `nkv` | query / KV head counts | 27B 24/4, 0.8B 8/2 |
| `grp = nh/nkv` | GQA group size (integer division) | 27B 6, 0.8B 4 |
| `hkv = h/grp` | query-head → KV-head mapping | floor mapping |
| `hd` | head dimension (elements) | 256 in production graph=4 |
| `qdim = nh*hd` | query/output batch stride | 6144 (27B), 2048 (0.8B) |
| `kvdim = nkv*hd` | V position stride | 1024 (27B), 512 (0.8B) |
| `prob_stride` | probability row stride (elements) | **capacity `cap`** (e.g. 4096), not populated length |
| `slot0` | first populated query position / prior length `L0` | `L0` |
| `nvalid` | causal length for query row `b` | `slot0 + b + 1` |

Addressing in the candidate:

```
pr     = probs_bits + (ulong)row * prob_stride
V(i)   = kv_v[(ulong)i * kvdim + (ulong)hkv * hd + (ulong)d]
out    = out_bits[(ulong)b * qdim + (ulong)h * hd + (ulong)d]
```

Production KV layout: per-context KV-K and KV-V buffers of
`n_full * cap * kvdim * 4` bytes, layout `[layer][slot][kv_dim]`; the `kv_v`
binding carries byte offset `layer * cap * kvdim * 4`. Probabilities are
`[B*nh rows][cap stride]` (stride is capacity, only `i<nvalid` initialized);
output slot is contiguous `[B, qdim]`. The candidate reads the same addresses
and causal prefix as the incumbent; all offsets are 64-bit widened before
multiplication (`(ulong)`), matching the incumbent.

## 6. Milestone 1 reproduction result

Fixture: exact R003.G.1 27B geometry `B=1, L=547, nh=24, nkv=4, hd=256`,
`groups=4`, compact `prob_stride=547`, normal finite Q/K/V and strict exact
softmax probabilities (same deterministic seeds 201/202/203 and kernel chain
as `run_fidelity_cost.py`). Timing boundary: identical synchronous
single-dispatch path (`fbm_dispatch_offsets` through `metal_ctypes.dispatch`),
same buffers/params, warmup 2, reps 9; GPU time = command `GPUEnd-GPUStart`.

| Kernel | Grid / threads | GPU median ms | GPU range ms | client command median ms |
|---|---|---:|---:|---:|
| `r4d_attn_vsum_f32_exact` (incumbent) | `(4,24,1)` / 32 | 5.7982 | 5.7520–7.0033 | 6.0748 |
| `diag_attn_vsum_f32_exact_perdim` | `(256,24,1)` / 32 | 0.1898 | 0.1879–0.2818 | 0.3992 |

- GPU median speedup: **30.56×** on this shared-host run (the archived R003.G.1
  run reported 23.68× under different host/GPU state; the same order-of-
  magnitude result is reproduced). Client-visible single-dispatch command time
  speedup is 15.22× because ~0.2 ms of dispatch/commit/wait overhead dominates
  the tiny optimized kernel in isolation. Production graph=4 encodes vsum into
  an existing command buffer, so end-to-end gain is governed by GPU active
  time, not isolated client latency.
- Bitwise output differences: **0 / 6,144** elements (0 nonfinite), both
  compacts stride and production-capacity stride `4096` with poisoned padding
  (`0xA5`) outside the valid prefix. Repeated dispatch is bit-identical for
  both kernels. Same FMA work: `nh*hd*L = 3,361,536` fma operations, one
  dispatch each.

## 7. Limitations identified in the diagnostic (must be resolved in Milestone 2)

1. **Compact probability stride only.** The R003.G.1 benchmark passed
   `prob_stride=L=547`; production uses `prob_stride=capacity` (4096) with
   stale/poisoned padding beyond `nvalid`. The kernel address math uses
   `p.prob_stride` correctly, but qualification must cover production stride,
   nonzero row padding, and poisoned unread tails.
2. **B=1 only, no batched causal rows.** The diagnostic never exercised
   `B>1` where `nvalid = slot0+b+1` differs per row (prefill chunks). The
   candidate must preserve per-row causal lengths and allow batch rows to
   occupy distant probability rows.
3. **Offset 0 only.** No nonzero KV layer buffer offset or non-zero binding
   offsets were tested; production binds `kv_v` at
   `layer * cap * kvdim * 4`. Qualification needs layer offsets, canaries, and
   poisoned neighboring layers/positions.
4. **Single head shape (27B) and no tails.** Only `hd=256` (divisible by 64
   and 32) was measured. Need 0.8B shape, multiple GQA mappings, head dims not
   divisible by 32/64, partial final workgroups, and unsupported/fallback
   behavior.
5. **Normal-domain equality only.** The diagnostic verified bit identity on
   finite normal inputs but did not compare exceptional domains (signed zeros,
   subnormals, cancellation, huge/tiny values, Inf, NaN payloads) between the
   incumbent and optimized kernels. Need adversarial bit-exact qualification
   against native CPU and strict Metal incumbent.
6. **No guard/isolation checks.** Output buffers had +64-byte slack but
   canaries were not verified; unwritten cache slots, other-context state,
   overlapping/non-overlapping outputs, and repeated execution isolation were
   not checked.
7. **No independent reference.** Comparison was optimized vs incumbent only;
   Milestone 2 must include independent native CPU attention V accumulation
   and deliberate negative controls (wrong indexing/order/GQA/causal/corrupt).
8. **Nonuniform threadgroups for tails.** Grid.x=hd with threadgroup width 32
   relies on Metal `dispatchThreads` handling `hd` not a multiple of 32; the
   kernel has a defensive `d >= hd` guard. Tail dimensions require explicit
   qualification on this device.
9. **Selector/integration not present.** The diagnostic kernel is
   non-production, not in the production shader, with no selector, fallback,
   stats, or state-signature integration. Milestone 3 adds the production
   kernel to a new assembled shader (without touching archived shaders), an
   explicit selector defaulting conservatively until gates pass, fallback to
   the incumbent for unsupported configurations, and diagnostics reporting.
10. **Timing context.** Isolated single-dispatch timing on a shared host shows
    the ~24–31× kernel speedup and a small client overhead floor; whole-model
    gains must be measured separately with rotated campaign methodology and
    exact committed decode accounting.

## 8. Production candidate design (Milestone 2/3 preview)

- Kernel: `r4d_attn_vsum_f32_exact_perdim` appended in a new archive shader
  assembled read-only from the R003.F.4D shader plus
  `experiments/r003g2a-metal-parallel-vsum/metal/r003g2a-vsum-kernels.metal`.
- Production dispatch: grid `(hd, B*nh, 1)`, threads `(32,1,1)`, identical
  params/offsets/hazards; same slot/op/tap interface; one dispatch per layer.
- Selector: explicit original/optimized selection (environment, Forth words,
  CLI `/vsum`, and diagnostics reporting); original retained as fallback for
  unsupported dimensions, missing pipeline, and regression comparison.
- Numerical contract: bit-identical strict incumbent contract; no
  approximation tier, no order change, no arithmetic relaxation.
