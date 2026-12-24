# R003.G.2B — Strict Q8_0 GPU Projection Optimization: Report

**HOW TO TRY THE FASTER FORTHBRAIN METAL BACKEND**

```sh
cd ~/dev/FORTHBrain-public
make metal-build

# Verified 27B graph=4 interactive CLI (q8opt is the default Metal Q8 selector;
# METAL_KERNEL=opt selects the retained incumbent reference/fallback):
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/stats\n/quit\n' | \
  make metal-chat \
    METAL_MODEL=qwen38-27b \
    METAL_GRAPH=4 \
    METAL_WORKERS=10 \
    METAL_BATCH=32 \
    METAL_CONTEXT=4096 \
    METAL_KERNEL=q8opt \
    METAL_GEMM=r002 \
    METAL_ELEM=native

# Verified OpenAI-compatible server (loopback; owner services untouched):
FORTHBRAIN_QWEN38_27B="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
FORTHBRAIN_MODELS_DIR="$HOME/dev/localGGUF/" \
FORTHBRAIN_METAL_KERNEL=q8opt \
tools/server/run-server.sh --model qwen38-27b --backend metal --graph 4 \
  --vsum optimized --port 18642 --host 127.0.0.1 --workers 10 --batch 8 \
  --context 4096 --gemm r002 --elem native --thinking off --preserve on \
  --max-tokens 16 --log-stats
```

Interactive CLI and server runs were executed and logs are archived under
`evidence/cli-server/` (`CLI-SERVER-DEMO.md`). `METAL_KERNEL=opt` (CLI/make) or
`FORTHBRAIN_METAL_KERNEL=opt` (server/env) selects the incumbent R003.F.2 Q8
dispatch; `b1`, `opt_f1`, `b4`, `simd_exp`, `sgmm_exp` remain selectable.
Graph=2 remains the Metal default; ordinary CPU defaults are unchanged.

## 1. Answers to the 15 completion questions

### Q1. What limits the previous production Q8_0 kernel?

Three measured limits (details in `BASELINE-KERNEL-PROFILE.md`,
`Q8-EXECUTION-INVENTORY.md`, `GEMV/GEMM-CANDIDATE-DISPOSITIONS.md`):

1. **Large 27B B=1 GEMV is memory-bandwidth/instruction-issue limited** near
   ~0.84× of contextual streaming read. Reproduced slow-state baseline was
   **212.1 GB/s** logical weighted (matching the prior 211 GB/s) during shared-
   host GPU contention; fast-state paired incumbent was **309.6 GB/s** (large
   shapes 299–317 GB/s; 368.3 GB/s same-host streaming read; 378.9 GB/s
   historical). `s32_r1` already coalesces 272 B/row but executes one 8-block
   group per loop iteration with serial FMA/shuffle chains. Strict even/odd
   FMA order (not integer arithmetic, which has large int32 headroom) prevents
   free-order SIMD reduction or hardware MMA; larger unrolls >16 blocks hit
   register pressure.
2. **Batched prefill GEMM is compute/instruction limited**, not DRAM-bandwidth
   limited: at B=32 weights are reused across tokens in registers, achieving
   only ~27–33 GB/s logical single-pass weight bandwidth but ~1.6–2.0 TFLOP/s
   logical (R003.G.2B optimized reaches 2.57–2.79 TFLOP/s on large shapes).
   The incumbent 4×4 register tile (`r4_b4`, 16 accumulators/thread) had lower
   arithmetic intensity than a 4×8 tile (`r4_b8`, 2.67 vs 2.0 FMA/load).
3. **Shape/occupancy edges:** tiny M=48 `ssm_alpha/beta` (12 threadgroups at
   tx=128) is latency/occupancy limited at 7–8 µs/call (only ~0.8% of Q8 decode
   time); 0.8B (K=1024–3584, smaller M) is short-loop/fixed-overhead limited
   (109–267 GB/s logical) and `r4_b8` regresses there 0.72–0.92×.

### Q2. Which optimization candidates succeeded?

- **`s32_r1_u16`** (`q8_0_projection_fused2_s32_r1_u16`, decode B=1): same
  32-thread/row mapping and exact ascending even/odd FMA order, unrolled to
  **16 blocks (544 contiguous bytes) per iteration** with two independent
  8-block load/dot groups per lane. Weighted 27B B=1 **309.6 → 322.1 GB/s
  (+4.05%, 79.55 → 76.45 ms/token)**; large shapes **312.7–328.2 GB/s**
  (1.035–1.049×); tiny M=48 1.14×; 0.8B B=1 weighted 229.5 → 234.3 GB/s
  (+2.1%). Exact 0 bit diffs on all qualification shapes.
- **Existing qualified `t8_r4_b8`** for restricted prefill domain
  **B=32, M≥1024, K≥4096** (4 rows × 8 tokens, 32 accumulators/thread):
  27B B=32 `attn_qkv` 1.063×, `ffn_up` 1.066×, `ffn_down` 1.047×,
  `ssm_out` 1.040×; tiny M=48 and all 0.8B shapes stay on `r4_b4`; B=2..19
  unchanged.

### Q3. Which candidates were rejected, and why?

Full tables with raw evidence in `GEMV-CANDIDATE-DISPOSITIONS.md` /
`GEMM-CANDIDATE-DISPOSITIONS.md`:
- Decode: `s16_r1` (16 thr/row, 2 rows/SIMD group) less consistent/lower
  coalescing (weighted ~1.01–1.03× vs u16 1.04×); `s32_r1_p2`
  (`packed_short2` loads) neutral 1.002×; `u16_p2` neutral vs u16; `v2`
  (`uint2` packed shuffle) neutral 1.006×; `u24` and `u32` regress dominant
  large shapes (1.016×/1.019× vs u16 1.042× due register pressure; u32 wins
  only tiny M=48, negligible whole-token weight); `u16_m16` +0.4% relative over
  u16 for extra kernel/fallback complexity; tx 32/64/128/256 geometry sweep
  within noise (retain tx=128).
- Prefill: `r4_b4_x` (hoisted short4 activation conversion) neutral;
  `r4_b4_p2x` and `r4_b8_p2x` (packed_short2 quant loads) neutral/no reliable
  gain over existing qualified `r4_b8`; broad `r4_b8` outside B=32 large
  27B (B<32 0.59–0.97×, M=48 ~0.60×, 0.8B B=32 0.72–0.92×) rejected for those
  domains; hardware `simdgroup_matrix` (`sgmm_f32_exp`) remains unqualified
  from R003.F.2 (failed strict logit gates, no exact int8 matrix path).
- Kernel candidates that failed/neutral remain archived in
  `metal/r003g2b-q8-kernels.metal`; no production pipelines are created for
  them.

### Q4. How much did actual projection bandwidth improve?

Isolated production kernels, real GGUF tensors, identical activations/buffers,
paired fast-state repeated grouped GPU time (0 bit differences):
- 27B B=1 decode weighted (448 calls): **309.55 → 322.08 GB/s logical
  (+4.05%)**; large shapes reach **312.7–328.2 GB/s** (target 280–320 GB/s
  met/exceeded); tiny M=48 33.5→38.0 GB/s (latency-limited).
- 0.8B B=1 weighted (93 calls): **229.5 → 234.3 GB/s (+2.1%)**.
- B=32 27B large shapes: logical single-pass weight GB/s ~27–33; the
  compute-throughput gain is +4.0–6.6% (to 2.57–2.79 TFLOP/s).
- Slow-state reproduced baseline was 212.1 GB/s (the prior ~211 figure);
  fast-state paired incumbent is 309.6 GB/s — the earlier 211 figure was a
  shared-host slow-state measurement, not an intrinsic ceiling. All logical
  bandwidth numbers are weight bytes/GPU time, not hardware DRAM traffic.

### Q5. How much did isolated decode GEMV improve?

27B B=1 weighted **1.0405×** (79.55→76.45 ms/token across all 448
projections): per-shape paired speedups 1.035–1.049× on dominant shapes
(`attn_qkv` 1.038×, `attn_gate` 1.045×, `ssm_out` 1.046×, `ffn_up` 1.035×,
`ffn_gate` 1.036×, `ffn_down` 1.047×, `attn_output` 1.049×), tiny M=48 1.14×.
Sync-GPU speedups 1.034–1.047× (tiny 1.18×). 0.8B per-shape 1.002–1.038×
(weighted +2.1%). Client-visible isolated command time includes 200–530 µs
dispatch overhead and is reported separately (`final-isolated-bench.json`).

### Q6. How much did batched prefill GEMM improve?

Production B=32 27B large-shape paired speedups: **ffn_up 1.066×**,
**attn_qkv 1.063×**, **ffn_down 1.047×**, **ssm_out 1.040×**
(2188.5→2052.2 µs, 1306.7→1231.5 µs, 2294.9→2194.3 µs, 816.3→783.8 µs).
Tiny M=48 `ssm_alpha` unchanged (0.999× policy); B=2/4/7/8/16/19 27B all
0.995–1.010× (unchanged kernels, no regression); 0.8B B=4/7/16/32
0.996–1.005× unchanged. A separate qualified decode kernel remains preferable
for B=1; the same tile does not benefit both decode and prefill.

### Q7. How much faster is actual 27B generation?

Primary rotated 48-new-token (47 committed decode steps) medians under a
contended shared host (`whole-engine-bench.json`):
- **graph=2**: decode **+1.54% / +3.15% / +4.55% / +1.91%** at
  55/166/547/1352 tokens (5.06→5.14, 4.49→4.63, 4.06→4.25, 3.59→3.65 tok/s);
  end-to-end −1.55% / −6.85% / −3.54% / −2.02%.
- **graph=4** (optimized vsum both sides): 55t decode 3.62→3.71 (+2.41%), E2E
  −2.14%; 1352t 2.88→2.89 (+0.26%), E2E −0.85%; 166t/547t medians were
  depressed by disclosed contaminated reps (below), while the focused
  same-process 5-pair check (`paired-whole-engine/`) showed decode time ratios
  **0.969–0.984** (**+1.62% to +3.24%** throughput; **all four** graph/config
  pairs improve; E2E ratios 0.979–0.983; GPU-active ratios 0.983–0.986).
  The paired check is a supplement with 12 new tokens (11 committed decode
  steps); absolute times in that session were lower due to host contention.
- Overall 27B graph=4 still remains below graph=2 decode throughput
  (3.71 vs 5.14 tok/s at 55t in this session; same ordering as R003.G.2A);
  graph2 stays default.

### Q8. How much faster is actual prompt processing?

Primary 48-token medians:
- graph2: **+1.71% / +4.61% / +2.88% / +2.08%** prefill at 55/166/547/1352t;
- graph4: **+1.06% / −0.67% / +0.85% / +1.01%** (166t affected by contaminated
  rep; paired check: graph2 +0.19%/+2.18%, graph4 +1.99%/+0.59% at 55/166t).
Expected scale from isolated B=32 `r4_b8` +4–6.6% on ~43% prefill Q8 share is
~1.7–2.8% prefill GPU-active bound; observed paired/prefill deltas are
consistent within shared-host noise.

### Q9. How did graph=2 and graph=4 benefit?

Both graphs use the same q8opt kernels (`s32_r1_u16` B=1; `r4_b8` B=32 large
27B; `r2_b8`/`r4_b4` otherwise); graph=4 additionally uses the optimized exact
vsum on both incumbent/optimized sides. Graph2 showed consistent rotated
median gains across all four workloads (decode +1.5–4.6%, prefill +1.7–4.6%,
E2E −1.6 to −6.9%); graph4 paired check showed +1.62–2.18% decode and
+0.59–1.99% prefill, with primary medians mixed due to shared-host contention
(disclosed). All graph4 27B runs retained exactly **1 wait per forward**
(53 waits for 53 forwards at 166t; 90/90 at 1352t), zero KV upload/download,
zero fallbacks, zero CPU Q8 fallbacks.

### Q10. How did 0.8B benefit?

q8opt changes only B=1 decode (`u16`); 0.8B B=32 prefill stays `r4_b4` by
measured policy (no regression). Isolated 0.8B B=1 weighted **229.5→234.3
GB/s (+2.1%)**, per-shape 1.002–1.038×. Bounded whole-model primary (2 reps)
was noisy under shared host: graph2 decode medians +1.32%/+0.10%/+4.72% at
55/166/547t; graph4 medians mixed (±<3%, one rep with 10.90 vs 18.06 tok/s
contamination). Graph2/graph4 0.8B absolute throughput in this session is
lower than R003.G.2A historical; CPU R002 remains fastest for 0.8B and was not
modified.

### Q11. How close are we now to the latest comparable llama.cpp measurements?

Latest matched-model llama.cpp Metal figures from R003.G.1 were verified
against archived raw log `llamacpp-current-27b.log` and `BASELINE-COMPARISON.md`:
prefill **96.20 / 135.47 / 171.17 / 184.05 tok/s** and committed decode
**9.34 / 8.97 / 9.07 / 9.21 tok/s** at 55/166/547/1352 tokens (historical
context; not remeasured in R003.G.2B; different timing class; no bitwise
equality or universal-superiority claim). FORTHBrain R003.G.2B best fresh
medians in the contended session: graph2 q8opt 21.69/20.48/18.81/15.98
prefill and 5.14/4.63/4.25/3.65 decode; graph4 q8opt 21.96/22.48/22.80/22.52
prefill and 3.71/3.17/3.08/2.89 decode. Thus FORTHBrain remains ~2–3× behind
on decode and ~4.5–8× on prefill in this session; R003.G.2A's fast-session
graph2 values were higher (6.16/6.01/5.55 decode), showing shared-host
absolute-time variation. The Q8 optimization does not close the cross-engine
architecture gap.

### Q12. Are strict numerical results and persistent state still identical within the qualified domains?

Yes.
- Projection-level (`q8-kernel-qualification.json`): **320/320 kernel checks
  0 bit differences vs Metal incumbent** across 70 edge/adversarial cases (odd
  M, K tails, all B=1..32, partial batches, int8 extrema, signed/zero/subnormal/
  extreme finite scales, cancellation, rounding boundaries, NaN/Inf) + 10 real
  27B/0.8B tensor-shape cases ×4 kernels; **0 finite-pattern diffs vs native
  CPU fused2** (odd-M CPU reference padded to even M with a zero row so every
  requested row uses the strict CPU fused2 tree); **24/24 independent Python
  binary32 `fmaf` reference exact**; 8/8 nonzero-offset/canary/poison/repeat
  runs exact; **6/6 negative controls detected** (block addressing, int16
  sub-dot overflow, wrong scale, reversed-order rounding, wrong output
  placement, OOB write). NaN/Inf: candidates match Metal incumbent bit-for-bit
  (429 nonfinite words); native CPU differs in NaN payload/sign on 2 fixtures
  (pre-existing CPU/Metal NaN encoding).
- Whole-model (`whole-model/whole-model-qualification.json`: **12/12 drivers
  PASS**, both models): 13 selector cases/model (opt vs q8opt complete
  248,320-logit + token vectors for graph2/graph4, B=1/7/8/19/32, partial
  batches, long contexts, seeded/greedy, complete conv/recurrent/KV state),
  6 graph2-cpu cases/model, 17 archived graph4 cases/model — **72 complete
  248,320-word logit vectors (17,879,040 words) all 0 diffs**, 0 token diffs;
  complete persistent state 0 diffs (27B conv 5,898,240 B, rec 150,994,944 B,
  KV layer 2,097,152 B; 0.8B conv 1,327,104 B, rec 18,874,368 B, KV layer
  1,048,576 B); selector switch invalidates state (valid -1→0, reused=0,
  reason=state-invalidated, full replay matches fresh 0 diffs); model
  identities verified (27B 31,457,991,680 B SHA-256
  `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`).

### Q13. Does incremental reuse and programmable computation still work?

Yes. Direct selector driver: growing context incremental
`reused=19 reason=none`, edited history `reused=0 reason=prefix-mismatch`, both
matching fresh replay 0 diffs; real 27B server demo: turn2 `reused=28 new=24
replay=none`, edited history `reused=0 new=46 replay=prefix-mismatch`,
cancellation `finish=cancelled` then recovery `replay=state-invalidated`;
activation observation/SET/ADD/MUL interventions restore 0 diffs; custom
attention/RMSNorm/gate bindings never bypassed; KV/upload/mid/alloc/cancel
fault recovery all pass with zero leaks/stack balance. Forth owns model
architecture, op binding, selector/dispatch policy, graph construction, state
ownership, and scheduling; `bridge.m` unchanged (no numerical/scheduling logic).

### Q14. What are the three largest remaining measured bottlenecks?

From the fresh 27B graph=4 card185 q8opt profile model
(`profile-categories.json`; fast isolated timings × exact KPROF counts;
modeled, not hardware timestamps): (1) **Q8_0 projections (incl. ssm_out)
3,593.3 ms = 38.6% modeled** (still #1 but reduced −141.8 ms / −3.8% from
R003.G.2A model; Q8 original is 36.0% + ssm_out 2.6%); (2) **recurrent
gating/decay/sigmoid 1,607.8 ms = 17.2%**; (3) **BF16 Q/K/V projections
1,452.6 ms = 15.6%**. Followed by DeltaNet state update 6.8%, Conv1D 6.4%,
BF16 output 4.4%, attention softmax 3.0%, RMSNorm 1.5%, optimized vsum
~1.0%.

### Q15. What should R003.G.2C optimize next?

**Strict BF16 Q/K/V projection optimization** (decode 15.6% + prefill 17–23%,
decode logical BW only ~91 GB/s vs 368 GB/s streaming; existing certified
EFT/DD strict primitives; best next opportunity to improve both decode and
prefill without relaxing precision). Secondary: strict recurrent
gating/DeltaNet (17.2% decode, less prefill), then strict softmax/attention at
long context (~7–8% modeled at 547t). Details/gates in
`R003G2C-HANDOFF.md`. No R003.G.2C work was started.

## 2. Compact before/after performance table (actual measurements)

| Measurement | Before (incumbent) | After (q8opt) | Change |
|---|---:|---:|---:|
| 27B B=1 Q8 decode weighted logical BW (paired isolated, fast state) | 309.6 GB/s (79.55 ms/tok) | **322.1 GB/s** (76.45 ms/tok) | **+4.05%** |
| 27B B=1 Q8 decode reproduced slow-state weighted BW | 212.1 GB/s | pair ratio ~consistent; see note | prior 211 GB/s reproduced |
| 27B B=32 `ffn_up` GEMM isolated | 2188.5 µs | **2052.2 µs** | **+6.6%** |
| 27B B=32 `attn_qkv` GEMM isolated | 1306.7 µs | **1231.5 µs** | **+6.3%** |
| 27B B=32 `ffn_down` GEMM isolated | 2294.9 µs | **2194.3 µs** | **+4.7%** |
| 27B B=32 `ssm_out` GEMM isolated | 816.3 µs | **783.8 µs** | **+4.0%** |
| 27B graph2 55/166/547/1352 prefill tok/s (primary medians) | 21.32/19.58/18.29/15.65 | **21.69/20.48/18.81/15.98** | **+1.7/+4.6/+2.9/+2.1%** |
| 27B graph2 55/166/547/1352 decode tok/s (primary medians) | 5.06/4.49/4.06/3.59 | **5.14/4.63/4.25/3.65** | **+1.5/+3.2/+4.6/+1.9%** |
| 27B graph4 55t prefill/decode tok/s (primary median; vsum opt) | 21.73 / 3.62 | **21.96 / 3.71** | +1.1% / **+2.4%** |
| 27B graph4 1352t prefill/decode tok/s (1 rep; vsum opt) | 22.29 / 2.88 | **22.52 / 2.89** | +1.0% / +0.3% |
| 27B paired whole-engine (5 reps, adjacent A/B, 12 new tokens): decode time ratio | 1.000 | **0.969–0.984** (g2/g4 × 55t/166t) | **+1.6–3.2%** |
| 27B paired whole-engine prefill time ratio | 1.000 | **0.979–0.998** | **+0.2–2.2%** |
| 0.8B B=1 Q8 decode weighted isolated | 229.5 GB/s | **234.3 GB/s** | **+2.1%** |
| 0.8B B=32 prefill GEMM / graph streams | incumbent | unchanged policy | ≤0.4% noise |
| Modeled 27B Q8 projection decode time | 3,735.1 ms (39.5%) | **3,593.3 ms (38.6%)** | **−141.8 ms / −3.8%** |
| Blocking sync waits / forward (27B graph4) | 1.0 | **1.0** | unchanged |
| Strict projection qualification | — | **320/320 exact, negatives 6/6** | PASS |
| Whole-model qualification | — | **12/12 drivers, 72 vectors 0 diffs** | PASS |

Notes: primary whole-engine absolute values are from a heavily contended
shared-host session (see `PERFORMANCE-ANALYSIS.md` §2 for all ranges and
contaminated reps); paired whole-engine supplement used 12 new tokens (11
decode steps) in a single process per workload with adjacent A/B ordering and
all four config/workload pairs improved. Logical bandwidth is not physical
DRAM traffic.

## 3. Milestones, commits, deliverables, and metadata

- **Repository/branch/worktree:** `~/dev/FORTHBrain-public`, single canonical
  worktree, no extra worktrees/clones/external project dirs. Started from local
  `main` at starting commit **`b62c182fff5b30dd35d1e6cd902f5dff64d495a7`**
  (`b62c182`, clean working tree verified). Work branch
  `feature/metal-q8-projection-optimization`.
- **Milestone commits (branch):**
  - `b89d014`: M1 baseline, inventory, numerical contract (`baseline-q8.json`,
    `model-inventory.json`, tools).
  - `948daa9`: M2–M3 candidate kernels, dispositions, raw candidate evidence.
  - `526b058`: M4 strict kernel qualification, negative controls, Forth units.
  - `b0b49ac`: M5–M6 production integration (generated backend/graph4 modules,
    selector/q8opt/fallback/diagnostics; default safe during promotion gate),
    whole-model qualification (12 drivers both models, model identity/selector
    scripts).
  - `813ccfd`: M7 final documentation, whole-engine/paired performance
    evidence, profiles, charts A–D, CLI/server demo, Makefile default switch to
    `q8opt`, focused regressions, archive integrity, model identity.
  - Merge commit `e2092281d089cabaabb9ecc5f0882a77d6aaa44f` (`e209228`):
    `feature/metal-q8-projection-optimization` merged into local `main` via
    ordinary **non-fast-forward** merge after all gates passed. Post-merge
    `make metal-build` (exit 0) and bounded 0.8B graph=4 real-model CLI smoke
    (default `q8opt`, `q8_decode=s32_r1_u16`, `q8_fallbacks=0`,
    `vsum=optimized`, clean `/quit`, exit 0) archived in
    `evidence/post-merge-build.log` and `evidence/post-merge-smoke.log`. Final
    closeout commit on `main` is the HEAD reported in the completion response
    (no push/tag/publish/deploy).
- **Deliverables** under `experiments/r003g2b-metal-q8-projection-optimization/`:
  `REPORT.md`, `Q8-EXECUTION-INVENTORY.md`, `NUMERICAL-CONTRACT.md`,
  `BASELINE-KERNEL-PROFILE.md`, `GEMV-CANDIDATE-DISPOSITIONS.md`,
  `GEMM-CANDIDATE-DISPOSITIONS.md`, `KERNEL-QUALIFICATION.md`,
  `PRODUCTION-INTEGRATION.md`, `BENCHMARK-METHODOLOGY.md`,
  `PERFORMANCE-ANALYSIS.md`, `CLI-SERVER-DEMO.md`, `R003G2C-HANDOFF.md`,
  `REPRODUCTION.md`, plus raw logs/JSON and charts A–D SVG+PNG under
  `evidence/`.
- **Numerical qualification counts:** projection-level **320/320** checks exact
  vs Metal b1, 80 cases vs native CPU (78 finite-pattern cases 0 diffs; NaN/Inf
  CPU payload difference documented), 24/24 independent Python ref, 8/8
  canary/offset/repeat, 6/6 negative controls detected; whole-model **12/12
  drivers**, **72 complete 248,320-logit vectors** (17,879,040 words) 0 diffs
  + complete conv/rec/KV state 0 diffs both models.
- **Regression counts:** focused runner **29 targets / 68 tests all pass**
  (`evidence/focused-regressions.json`; includes new 7-test
  `tests/test_metal_q8_projection_r003g2b.py`, Q8 R003.F.1/F.2 suites,
  graph2/graph3/graph4, numerical contracts, incremental state, CLI/server,
  CPU-only startup; archived graph3 state-unit script passes 20/20 without
  MTL_DEBUG_LAYER, documented pre-existing debug-layer flake).
- **Archive integrity:** final `evidence/archive-integrity.json` `ok=true`,
  **5,274** baseline-tracked historical files under `experiments/` checked
  byte-for-byte unchanged (changed=0, missing=0, untracked_historical=0);
  allowed top-level production changes only (`Makefile`, `forthbrain.fs`,
  `tools/cli/cli.fs`, `tools/server/api.fs`, new test file).
- **Workspace/process cleanup:** disposable `build/tmp/r003g2b/` scratch
  removed after evidence promotion; owned PID records verified empty via
  `tools/bench-pids.py` / `verify_no_owned`; no assignment-owned processes
  remain; no owner services or historical archive touched; clean Git status
  after closeout; model files in `~/dev/localGGUF/` read-only (no weights moved/
  duplicated).
- **Model/provider identity:** local OpenCode session DB records model
  `~deepseek/deepseek-flash-latest`, provider `openrouter`, variant `max`
  (session `ses_d59c3d2caffeC8uPaNP5jjimeH`); no Claude/Anthropic models,
  external subagents, or local model advisors used.
- **Active and wall-clock duration / expiry:** session `time_created`
  2026-12-23 23:08:11 EST → recorded `time_updated` 2026-12-24 00:30:48 EST
  (~82.6 min wall span including background benchmark waits; active-only
  duration is not separately exposed by the session DB and is not invented).
  Recorded OpenCode session cost at report writing: **$2.45033792**; tokens
  input 1,817,631, output 224,301, reasoning 175,367, cache read 131,897,399,
  cache write 0 (recorded values only; provider billing may differ; totals
  increase slightly during closeout). No separate expenditure was incurred for
  external services; `llama-server` owner process was preserved untouched.
- **Host conditions:** shared Apple M3 Max 128 GB, macOS 27.3, owner
  `llama-server` (Qwen4-35B-A3B) active throughout; host snapshots in raw JSON;
  varied GPU/memory pressure disclosed; both slow-state (212 GB/s) and
  fast-state (309.6 GB/s) incumbent baseline states recorded.
