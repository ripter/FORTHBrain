# Candidate Optimization Ranking — R002.S

Ranked shortlist (≤5). Evidence basis: 009I.4A profile, 009I.4D batched
prefill, R001 contracts, R002.S fresh kernel/instruction/decode measurements,
and the hardware capability probe. **Measured** vs **estimate** vs **hypothesis**
are distinguished throughout.

---

## Rank 1 — Native elementwise & normalization (silu-mul / rms-norm / vec-add)

- **Source/ops:** `src/nn-ops.fs` (`silu-mul-f32`, `rms-norm-f32`, `vec-add-f32`),
  `src/qwen35-recurrent.fs` (`ssm-l2-f32`, `ssm-sigmoid-f32`, `ssm-gate-f32`,
  `sigmoid-mul-f32`). Portable, single-threaded, binary64 helpers.
- **Measured bottleneck:** 28% of 27B batched prefill, **>55% of 0.8B batched
  prefill** (historical profile, verified applicable); measured isolated cost
  silu-mul 75 ns, vec-add 56 ns, rms-norm 117 ns at n=17408 (cache-resident).
- **Hardware evidence:** FP32 4-lane FMA 0.27 ns/instr; BF16/FP16 FMA
  available; 10 cores idle during portable elementwise (prefill GEMM workers
  partition rows; elementwise is not pool-parallel).
- **Hypothesis:** NEON FP32 SIMD + pool-parallel elementwise reduces the
  55% (0.8B) / 28% (27B) prefill share by ~5–8×, giving complete-model prefill
  ~1.2–1.3× (0.8B) and ~1.15–1.25× (27B); decode gain small (~+2–4%).
- **Contract implications:** must preserve binary64 accumulation and single
  FP32 rounding of rms-norm-f32 and silu-mul-f32 (R001: these are more
  accurate than GGML and are the default precision profile). Sigmoid may use
  libm `expf`-compatible path — exact rounding requirement must be checked per
  op; where byte identity isn't required, bounded-difference criteria apply.
- **Difficulty:** Low–Medium (NEON + pool reuse; no weight layout changes).
- **Risk:** Low (ops are small, replaceable, well-tested; fallback trivial).
- **Decode estimate:** +2–4%. **Prefill estimate:** +15–30%.
- **Validation:** byte-identity or bounded-difference vs current portable ops
  on real activations; batched prefill bench B=8; ops-info binding check.
- **Neon vs cheaper model:** suitable for a cheaper implementation model.

## Rank 2 — Q8_0 GEMV instruction/kernel optimization (single-token decode)

- **Source/ops:** `src/arm64/generate-q8_0-q8_0.fs` (fused2 default),
  `src/gemm-native.fs`, `src/pool-state.fs`.
- **Measured bottleneck:** op-matvec-q8_0 = **57.6% of 27B decode step**
  (504 ms/token, 448 calls). Fresh: Q8_0 GEMV 63→100 GB/s at 1→8 workers on a
  0.8B ffn_gate (bandwidth-bound).
- **Hardware evidence:** SDOT 0.20 ns/instr with 4 independent accumulators
  (~1.2/cyc); **SMMLA (I8MM) available, 4× MAC density, 0.41 ns/instr
  independent**; 128 B lines; decode already ~85% of the 127 GB/s DRAM ceiling.
- **Hypothesis:** decode is DRAM-bandwidth-bound; kernel work can raise the
  achieved % of ceiling (scheduling, SMMLA packing trade-offs, row fusion,
  software prefetch, alignment) toward ~90–95%, worth ~+5–10% decode
  (3.9–4.1 tok/s). SMMLA alone does not add bytes/cycle without layout costs.
- **Contract implications:** fused2 arithmetic tree (pairwise faddp, binary32
  FMA) must be preserved for the pool path (0-byte diff requirement across
  worker counts and batch sizes is established in 009I.4D).
- **Difficulty:** Medium (assembly-level, but existing AOT emitter to extend).
- **Risk:** Medium — the fused2 tree and worker-count byte-identity are
  established contracts; any SMMLA variant changes the accumulation order and
  must be validated against the exact contract or bounded criteria.
- **Decode estimate:** +5–10%. **Prefill estimate:** +2–5% (GEMM already
  bandwidth-amortized).
- **Validation:** 27B 10w-vs-1w byte identity; kernel-bench bandwidth; decode
  tok/s; SMMLA packing microbench.
- **Neon vs cheaper model:** Neon (assembly scheduling + competing designs).

## Rank 3 — BF16/FP16 projection optimization (binary64-constrained)

- **Source/ops:** `src/arm64/generate-bf16.fs`, `generate-f16.fs`,
  `src/bf16-native.fs` (fused2 default), `src/gemm-native.fs`.
- **Measured bottleneck:** op-matvec-bf16 = **29.0% of 27B decode step**
  (254 ms/token, 49 calls). Fresh: single-worker BF16 GEMV 21.6 GB/s vs Q8_0
  62.9 GB/s — the binary64 widening/accumulation serializes the path.
- **Hardware evidence:** FP64 FMA (2 lanes) 0.27 ns/instr independent (chain
  0.54 ns); BF16 FMA available but accumulates in FP32 (contract-violating);
  M3 Max has FEAT_BF16 (convert) but no EBF16/BFMMLA.
- **Hypothesis:** better register scheduling + independent binary64
  accumulators + row fusion (and possibly conversion reuse across the batched
  GEMM) improves the BF16 path 1.3–1.6× **while preserving the binary64
  accumulation contract** (R001). Complete-model decode +9–10% if achieved.
- **Contract implications:** binary64 accumulation is a hard contract (R001
  F1.2; reference-compatible profiles separate). Reduced-precision
  accumulation is explicitly out of scope.
- **Difficulty:** Medium–High (register allocation for 4+ independent v.2d
  chains; AOT emitter).
- **Risk:** Medium (contract-preserving; risk is low payoff if latency-bound).
- **Decode estimate:** +5–10%. **Prefill estimate:** +2–5%.
- **Validation:** 0-byte-diff vs current fused2 on real tensors (all B, M, K);
  kernel bandwidth; decode tok/s.
- **Neon vs cheaper model:** Neon.

## Rank 4 — Operation fusion (elementwise + projection / norm + prep)

- **Source/ops:** op boundaries in `src/qwen35-model.fs`, `qwen35-recurrent.fs`,
  `batch-ops.fs` (quantize-q8_0, silu-mul, rms-norm, projections).
- **Measured bottleneck:** intermediate activation round-trips and per-op call
  overhead; elementwise is the dominant prefill share (see Rank 1).
- **Hardware evidence:** small per-op ns; DRAM/L2 round-trip cost of
  intermediate buffers; worker dispatch per op.
- **Hypothesis:** fusing silu-mul→projection input, rms-norm→prep, residual
  add→norm removes intermediate reads/writes; prefill +5–15%. Must preserve
  observable activations (act-probe), hook/intervention boundaries, and state
  invalidation semantics; sequential fallback when hooks are installed.
- **Difficulty:** Medium (contracts around observability).
- **Risk:** Medium-High (intervention/hook semantics are a FORTHBrain
  architectural principle).
- **Decode estimate:** +1–3%. **Prefill estimate:** +5–15%.
- **Neon vs cheaper model:** cheaper model for design; Neon for the fused
  kernel if one operation is a new native kernel.

## Rank 5 — Memory & cache optimization (worker scheduling, prefetch, alignment)

- **Source/ops:** pool partition (`src/pool-state.fs`), kernel load scheduling.
- **Measured bottleneck:** decode at ~85% of DRAM ceiling; 10 workers optimal,
  12+ slightly worse (E-cores); single-threaded 90.9 GB/s.
- **Hardware evidence:** 127.15 GB/s @ 10 workers; 122.72 @ 16; 128 B lines;
  16 KiB pages; two 6-core L2 clusters.
- **Hypothesis:** core-affinity pinning of the 10 workers to P-cores
  (cluster-aware partitioning), software prefetch distance tuning, and
  alignment of weight row starts to 128 B could raise achieved bandwidth
  toward ~90–95% of ceiling (decode +5–10%). Cluster-aware row partition
  would place per-cluster rows in the matching L2 slice.
- **Difficulty:** Low–Medium. **Risk:** Medium (changes worker scheduling
  behavior; partition-compat and worker-count byte-identity must hold;
  scheduler redesign is out of scope — pinning/partitioning tuning is not).
- **Decode estimate:** +5–10%. **Prefill estimate:** +2–5%.
- **Neon vs cheaper model:** cheaper model (systematic experiment), or Neon
  for the kernel prefetch parts.

---

## Not shortlisted (with rationale)

- **AMX (candidate G):** documentation-level feasibility only; decode is
  DRAM-bound so AMX arithmetic gains would not raise the 4.3 tok/s floor;
  undocumented instruction interface, no public reference, portability and
  precision-contract risk; reserved for a dedicated feasibility experiment.
- **Long-context cached attention (candidate F):** currently 0.07% of decode
  at short context; attention cost grows linearly with context, but the
  current workloads are short. Better reserved for a dedicated long-context
  experiment; single-threaded per head is a known future cost, not a current
  one. **Do not prioritize.**

## Summary table

| # | Candidate | Decode | Prefill | Memory | Difficulty | Risk | Model |
|---|---|---|---|---|---|---|---|
| 1 | Elementwise/norm native | +2–4% | +15–30% | lower traffic | Low–Med | Low | cheaper |
| 2 | Q8_0 GEMV (incl. SMMLA eval) | +5–10% | +2–5% | — | Medium | Medium | **Neon** |
| 3 | BF16/FP16 (binary64-preserving) | +5–10% | +2–5% | — | Med–High | Medium | Neon |
| 4 | Fusion | +1–3% | +5–15% | lower | Medium | Med–High | cheaper/Neon |
| 5 | Worker/bandwidth tuning | +5–10% | +2–5% | — | Low–Med | Medium | cheaper |

Primary success metric is **decode tok/s**; Rank 2 and Rank 3 are the decode
levers; Rank 1 is the prefill lever. Ranks 1 and 5 do not require Neon.
