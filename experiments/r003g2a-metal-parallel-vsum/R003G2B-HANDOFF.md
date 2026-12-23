# R003.G.2B Handoff — Next Optimization After Exact Output-Parallel Vsum

R003.G.2A integrated the strict output-parallel attention value-accumulation
kernel into graph=4, qualified it bit-for-bit, measured whole-model gains,
and made it the default graph=4 vsum implementation (original retained and
selectable). Graph selection defaults are unchanged: **graph=2 remains the
Metal default** and ordinary CPU remains the non-Metal default.

## 1. State to inherit

- Repository: `~/dev/FORTHBrain-public`, branch
  `feature/metal-parallel-vsum` (merged to local `main` via ordinary
  non-fast-forward merge at assignment completion), starting commit
  `983e5e5`.
- New archive/production integration sources:
  `experiments/r003g2a-metal-parallel-vsum/`:
  - production shader assembly (`metal/kernels.metal`, `tools/assemble_kernels.py`)
    = archived R003.F.4D shader + `r4d_attn_vsum_f32_exact_perdim`;
  - generated graph=4 Forth module
    (`forth/metal-full-attention-parallel.fs`, `tools/assemble_production.py`)
    loaded by `forthbrain.fs`;
  - selector `FORTHBRAIN_METAL_VSUM=optimized|incumbent|auto` (default
    optimized after gates), CLI `/vsum`, server `--vsum`, Makefile
    `METAL_VSUM`; diagnostics `fb-gpu-vsum$`, counters
    `fb-g4-vsum-*`, server/CLI fields;
  - all historical archives byte-for-byte unchanged (5,119 files verified).
- Graph=4 eligibility, persistent KV ownership, recurrent state, taps,
  custom-op fallback, failure recovery, and per-forward single wait are
  unchanged. Selector changes invalidate state signatures and force replay.
- Do not change graph=2 default without a strict whole-engine win across
  representative workloads.

## 2. Measured facts to preserve/beat

- Isolated production kernel (27B B=1 L=547, identical buffers/params):
  incumbent group GPU 8.445 ms vs optimized 0.314 ms (**26.9×**, 0 diffs);
  L=1352 21.360 → 0.762 ms (**28.0×**); 0.8B L=547 6.594 → 0.266 ms
  (**24.8×**); batched B=32 9–17×; partial B=7 13–31×. Diagnostic 23.68×
  reproduced (M1 30.6× under a different GPU state).
- Whole-model 27B graph=4 primary (3 rotated reps; 48 new tokens = 47
  committed decode steps, batch 32, ctx 4096, greedy, BF16 auto, Q8 opt,
  workers 10):
  - 55t: decode 4.50 → 4.79 tok/s (+6.5%), e2e 12.64 → 12.00 s (-5.1%),
    prefill 25.06 → 25.21 tok/s;
  - 166t: decode 4.11 → 4.74 tok/s (+15.3%), e2e 17.88 → 16.21 s (-9.3%),
    prefill 25.78 → 26.38 tok/s;
  - 547t: decode 3.13 → 4.48 tok/s (+43.0%), e2e 36.94 → 31.02 s (-16.0%),
    prefill 24.93 → 26.64 tok/s (+6.8%);
  - 1352t: decode 2.09 → 4.01 tok/s (+91.7%, opt rep3 slow under host
    contention), e2e 82.62 → 63.78 s (-22.8%), prefill 22.46 → 25.97 tok/s.
- Graph=4 optimized now beats original graph=4 and graph=3/CPU at long
  context, but graph=2 still leads decode (6.16 vs 4.79 at 55t; 6.01 vs 4.74
  at 166t; 5.55 vs 4.48 at 547t). llama.cpp historical Metal remains far
  ahead (171/9.07 at 547t).
- 0.8B bounded: optimized graph=4 decode +4.8%/+8.6%/+52.5% at 55/166/547t;
  CPU R002 still fastest on 0.8B.
- Whole-model exactness: 34 archived cases (8,442,880 logits) + 14 direct
  selector cases (3,477,480 logits) + state/switch/interventions/taps/faults
  all 0 diffs; strict contract intact. vsum was 27.9% of 547t decode GPU
  active in R003.G.1 and is now ~2.4% modeled remaining share at long
  context.

## 3. Next priority: strict Q8_0 projection bandwidth (R003.G.2B)

Fresh card185 graph=4 optimized decode profile (46–47 decode steps, KPROF +
isolated production kernels; measured GPU active 9,798 ms, modeled 9,462 ms,
unaccounted 3.4%; blocking waits excluded):

1. **Q8_0 projection GEMV** — 3,485 ms modeled = **36.8% modeled / 35.6% of
   measured decode GPU active**. Largest remaining decode bottleneck.
   Measured effective logical BW 211 GB/s vs 379 GB/s practical stream.
   Priority: exact integer-dot/scale-order-preserving GEMV coalescing/
   occupancy/bandwidth optimization toward streaming; and strict Q8_0
   batched GEMM tiling for prefill (43–45% of prefill GPU active).
2. **Recurrent gating/decay/sigmoid** — 1,608 ms = 17.0% (16.4% measured).
3. **BF16 Q/K/V projections** — 1,453 ms = 15.3% (14.8% measured); prefill
   BF16 QKV is 20–23% of prefill GPU active.
4. DeltaNet state update 6.5%, Conv1D 6.1%, BF16 output 4.2%, attention
   softmax 2.9% at 166t (~8% modeled at 547t), RMSNorm 1.5%, quantization/
   SwiGLU ~1.3% each, attention scores/RoPE/QK norm/gate/KV <1% each.

**Recommendation:** prioritize strict Q8_0 projection bandwidth (decode GEMV
+ batched prefill GEMM exact tiling). Do not start with strict softmax or
attention scores at medium context; they are secondary until longer-context
decode or after Q8 bandwidth. Strict BF16 projection decode is third; DeltaNet
gating/recurrent and RMSNorm follow (measure real fallback rates first).
Do not relax the strict contract, introduce fast tiers, or multiply
independent isolated speedups.

## 4. Acceptance gates to preserve for R003.G.2B

- Preserve existing strict vsum default/fallback and all R003.G.2A
  qualification evidence (do not rewrite archives; add new assignment dir).
- Isolated strict fixtures (adversarial/exceptional/guards) 0 bit diffs;
  whole-model 34 archived + selector/intervention/taps/fault cases 0 logit/
  token/state diffs both models; exact incremental reuse & selector-switch
  invalidation; graph=3/graph=4/CPU/graph=2 roundtrips.
- Rotated 3-rep whole-engine 27B organically compared against both original
  vsum and graph=2/graph=3/CPU; graph=4 should keep exactly one wait/forward,
  KV upload/download 0, fallback 0 on 27B; record shared-host conditions.
- Isolated speedup must be verified not to over-claim; report logical vs
  physical bandwidth separately; compare predicted Amdahl vs observed.
- Focused regressions + archive integrity + clean workspace/process/merge
  discipline per AGENTS.md.

## 5. Reproduction quick start

```sh
export TMPDIR="$PWD/build/tmp/r003g2a"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_LIBDIR="$PWD/build"
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_focused_regressions_g2a.py
python3 experiments/r003g2a-metal-parallel-vsum/tools/verify_archive_integrity.py
```

Caveats: shared-host measurements (owner llama-server running; 1352t
optimized rep3 anomaly and 0.8B 166t original prefill outlier documented);
modeled category times are isolated kernel × KPROF counts, not hardware
counters; pre-existing MTL_DEBUG_LAYER flake on archived graph=3
`qualify-state-units.fs` under unittest (script passes without debug layer
and graph=3/graph=4 other debug tests pass; recorded in
`evidence/focused-regressions.json`).
