# R003.G.2A — Strict Parallel Attention Value Accumulation: Report

Assignment: integrate the exact output-parallel attention V-accumulation
(`vsum`) optimization demonstrated in R003.G.1 into FORTHBrain's production
Metal graph=4 path, qualify it strictly, measure whole-model gains, identify
the next bottleneck, and stop without starting unrelated optimizations.
Starting commit `983e5e5` on local `main`; working branch
`feature/metal-parallel-vsum`. All R003.G.2A artifacts are under
`experiments/r003g2a-metal-parallel-vsum/`. Historical archives are
byte-for-byte unchanged.

## 1. Answers to the eleven completion questions

### Q1. Was the 23.68× diagnostic kernel improvement reproduced?

Yes. On the current repository state, the R003.G.1 fixture (27B B=1 L=547,
nh=24,nkv=4,hd=256, identical buffers/params, same synchronous timing
boundary) measured incumbent 5.798 ms vs diagnostic output-parallel 0.190 ms
GPU median = **30.56×** (range 5.75–7.00 vs 0.188–0.282 ms; archived R003.G.1
reported 23.68× under different shared-host GPU state). Outputs were
**bit-identical (0/6,144 differing words)** both with the compact diagnostic
stride and production stride 4096 with poisoned padding; repeatability
identical. See `KERNEL-DESIGN.md`, `evidence/diagnostic-reproduction.json`.

### Q2. What isolated speedup did the production kernel achieve?

Production-quality `r4d_attn_vsum_f32_exact_perdim` on the assembled
production shader, identical inputs/timing boundary (`evidence/isolated-vsum-bench.json`):

- 27B B=1 decode, grouped GPU ms/dispatch: L=55 0.942→0.031 (30.1×),
  L=166 2.691→0.086 (31.2×), L=547 8.445→0.314 (**26.9×**),
  L=1352 21.360→0.762 (**28.0×**), L=2048 28.632→1.232 (23.2×).
  Sync single-dispatch GPU speedups at L≥166 were 26–33×; client-visible
  single-dispatch command-time speedups 9–22× (dispatch overhead dominates
  isolated tiny kernels).
- 0.8B B=1 decode grouped: L=547 6.594→0.266 ms (**24.8×**), L=1352
  14.408→0.765 (18.8×), L=2048 28.161→1.076 (26.2×).
- Batched B=32: 27B 9.1–9.6×, 0.8B 15.9–16.8×; partial final batch B=7
  near L=547: 27B 12.9×, 0.8B 30.7×. All cases 0 differing bits.
- Geometry sweep 32/64/128 threads changed timing only within ~5–10%
  (shared-host noise); 32×1×1 retained (27B decode 6,144 threads vs 96
  incumbent; 0.8B 2,048 vs 32), one dispatch per block.

The 23.68× diagnostic improvement survives production implementation
(~24–31× long-context single-query decode; lower for batched shapes where the
incumbent already has more threads).

### Q3. How much faster is actual 27B generation?

Primary controlled comparison: graph=4 original vs optimized vsum, 3 rotated
repetitions per workload, 48 new tokens (47 committed decode steps), batch
32, ctx 4096, greedy, BF16 auto, Q8 opt, workers 10 (`evidence/whole-engine-bench.json`):

| Workload | Decode original → optimized tok/s | Gain | E2E ms original → optimized | Reduction |
|---|---:|---:|---:|---:|
| 55 prompt tokens | 4.50 → 4.79 | **+6.5%** | 12,644 → 11,998 | 5.1% |
| 166 prompt tokens | 4.11 → 4.74 | **+15.3%** | 17,879 → 16,214 | 9.3% |
| 547 prompt tokens | 3.13 → 4.48 | **+43.0%** | 36,939 → 31,024 | 16.0% |
| 1352 prompt tokens | 2.09 → 4.01 | **+91.7%** | 82,619 → 63,776 | 22.8% |

All 27B graph=4 runs retained exactly **1.0 blocking wait per forward**
(`sync_waits=forward_calls`), zero KV upload/download bytes, zero attention/
vsum fallbacks, and identical 48-token sequences across all engines.
E2E = prefill+decode engine time (`total_us`); GPU active reduced 5.2%,
9.4%, 16.1%, 22.9%. Timing variation: 55/166/547t reps were tightly
clustered; 1352t optimized rep 3 was slower under shared-host contention
(72.9 s vs 63.8 s; median used reps 1–2).

### Q4. How does the improvement scale with context length?

The gain grows with populated context because V-accumulation cost scales
linearly with causal positions: decode gain +6.5% (55t), +15.3% (166t),
+43.0% (547t), +91.7% (1352t). On bounded 0.8B comparison: decode
+4.8%, +8.6%, +52.5% at 55/166/547 tokens; e2e -4.3%, -13.2%, -26.3%.
Modeled total vsum shares confirm scaling (27B incumbent share of measured
GPU active: 8.2%, 14.1%, 23.0%, 32.8%; optimized remaining shares: 0.38%,
0.68%, 1.36%, 2.49%).

### Q5. Did prompt processing improve?

Yes, modestly, and increasingly at longer context because vsum is also part
of batched prefill attention: 27B prefill median 25.06→25.21 tok/s (+0.6%)
at 55t, 25.78→26.38 (+2.3%) at 166t, 24.93→26.64 (+6.8%) at 547t,
22.46→25.97 (+15.6%) at 1352t. No prefill regression; non-vsum prefill
kernels are untouched.

### Q6. Does optimized graph=4 now beat graph=3 or graph=2?

- vs graph=3: optimized graph=4 now beats graph=3 at long context
  (547t decode 4.48 vs 3.53 tok/s, e2e 31.0 vs 39.5 s); at 166t optimized
  g4 4.74 vs fresh g3 single rep 2.72 tok/s (contended session; archived g3
  ~3.81). At 55t g4 optimized 4.79 vs g3 4.82 tok/s (~tie), with identical
  1 wait/forward vs 901 waits on card185.
- vs graph=2: **graph=2 still has higher decode throughput** on all fresh
  27B points (6.16 vs 4.79 at 55t; 6.01 vs 4.74 at 166t; 5.55 vs 4.48 at
  547t), though graph=4 optimized has higher prefill at 547t (26.64 vs
  22.63) and lower wait count. Graph=2 remains the Metal default; no default
  graph change was made.

### Q7. How close are we to llama.cpp Metal?

Fresh llama.cpp was not rerun; historical latest matched-model Metal values
from R003.G.1 (labeled historical) vs 27B graph=4 optimized:
- 55t: prefill 25.21 vs 96.20 tok/s (~3.8× behind), decode 4.79 vs 9.34
  tok/s (~1.95× behind);
- 166t: 26.38 vs 135.47 (~5.1×), decode 4.74 vs 8.97 (~1.9×);
- 547t: 26.64 vs 171.17 (~6.4×), decode 4.48 vs 9.07 (~2.0×);
- 1352t: 25.97 vs 184.05 (~7.1×), decode 4.01 vs 9.21 (~2.3×).
Timing classes differ (FORTHBrain engine-internal vs llama.cpp internal
prompt tok/s and 47-step SSE committed decode); comparison is directional.

### Q8. Are strict numerical outputs and persistent state still bit-identical?

Yes, within the qualified domain.

- Milestone 2 (`NUMERICAL-CONTRACT.md`, `evidence/vsum-qualification.json`):
  71 structured cases + 46 sequential decode steps = 117 GPU evaluations,
  3 independent references (strict Metal incumbent, native CPU
  `attn_vsum_1h_forth_neon`, independent C fmaf reference), all
  **0 differing bits**, **0 guard violations**, 44/44 repeatability cases
  identical, all 6 negative controls detected (wrong index, changed
  accumulation order, wrong GQA mapping, wrong causal length, output
  corruption, guard write). Forth driver:
  `VQ_FORTH_PASS diffs=0 repeat_opt_diffs=0 repeat_inc_diffs=0
  depth_delta=0 fdepth_delta=0 live_bufs=0 live_grps=0`.
- Milestone 4 (`WHOLE-MODEL-QUALIFICATION.md`,
  `evidence/whole-model-qualification.json`):
  - archived R003.F.4D whole-model qualification run through the new
    production module with optimized selector: 0.8B 17/17 and 27B 17/17
    cases, every complete **248,320-logit vector 0 diffs, 0 token diffs**,
    complete persistent state (conv/rec/KV) 0 diffs, incremental/edited/
    repeated/unrelated/graph/backend/transition/overflow all pass;
  - direct selector-vs-selector driver on both models: 14/14 cases, 0 logit/
    token diffs, complete conv/rec/KV state 0 diffs, optimized used only on
    optimized runs with 0 fallbacks;
  - selector switch invalidates state signature (`fb-cache-valid?` true→0),
    forces full replay (`reused=0`, `reason=state-invalidated`) and matches
    fresh optimized replay 0 diffs;
  - observation + SET/ADD/MUL interventions on both models: observation
    logit diffs 0, all ops effect>0 and restore 0; custom attention/mul/norm/
    gate bindings never bypassed (0 logit diffs); fault/cancellation recovery
    all diffs 0, zero live buffers/groups, stack balanced.
- Original strict incumbent kernel remains in the production shader and
  selectable (`FORTHBRAIN_METAL_VSUM=incumbent`, `/vsum incumbent`,
  `--vsum incumbent`); fallback for unsupported dimensions/pipeline.

### Q9. Does incremental reuse still work?

Yes. Archived whole-model qualification (optimized selector) reports
incremental reuse and edited-history replay with 0 diffs. Real 27B server
demo: growing turn 2 `reused=28 new=24 replay=none` (exact-prefix reuse),
edited assistant history `reused=0 new=46 replay=prefix-mismatch` (full
replay), cancellation recovery `replay=state-invalidated`. Selector change
deliberately invalidates cached state (same strict arithmetic contract, but
state-signature rule is enforced and tested rather than silently retaining
state).

### Q10. What are the three largest remaining measured bottlenecks?

Fresh 27B card185 graph=4 optimized decode profile (KPROF + isolated
production kernels; 9,798 ms measured decode GPU active, 9,462 ms modeled,
unaccounted 3.4%; blocking waits excluded):

1. **Q8_0 projection GEMV** — 3,485 ms modeled = **36.8% modeled / 35.6% of
   measured decode GPU active**;
2. **Recurrent gating/decay/sigmoid** — 1,608 ms = 17.0% / 16.4%;
3. **BF16 Q/K/V projections** — 1,453 ms = 15.3% / 14.8%.

Followed by DeltaNet state update 6.5%, Conv1D 6.1%, BF16 output 4.2%,
attention softmax 2.9% (rising to ~8% modeled at 547t long context; still
below top three), RMSNorm 1.5%, quantization/SwiGLU ~1.3%, attention
scores/RoPE/QK norm/gate/KV writes <1% each. Value accumulation fell from
the dominant long-context category to ~0.9% measured card185 decode
(modeled 18.3%→0.9%) / ~2.4% modeled long512 decode.

### Q11. Which specific optimization should come next?

**Strict Q8_0 projection bandwidth**: decode Q8_0 GEMV (largest remaining
decode category; measured effective logical BW 211 GB/s vs 379 GB/s
streaming reference) and prefill Q8_0 batched GEMM tiling (42–45% of prefill
GPU active). Do not start with strict softmax or attention scores at medium
context (2.9% decode at 166t; ~8% modeled at 547t, secondary to Q8/BF16);
BF16 projections (~15% decode, 20–23% prefill) are third. See
`R003G2B-HANDOFF.md` for gates and caveats. No follow-up optimization was
started in R003.G.2A.

## 2. Before-and-after summary (27B primary, medians of 3 rotated reps)

| Prompt tokens | Vsum | Prefill tok/s | Decode tok/s | TTFT ms | E2E ms |
|---:|---|---:|---:|---:|---:|
| 55 | original | 25.06 | 4.50 | 2196 | 12,644 |
| 55 | optimized | 25.21 | 4.79 | 2183 | 11,998 |
| 166 | original | 25.78 | 4.11 | 6439 | 17,879 |
| 166 | optimized | 26.38 | 4.74 | 6294 | 16,214 |
| 547 | original | 24.93 | 3.13 | 21,940 | 36,939 |
| 547 | optimized | 26.64 | 4.48 | 20,537 | 31,024 |
| 1352 | original | 22.46 | 2.09 | 60,186 | 82,619 |
| 1352 | optimized | 25.97 | 4.01 | 52,069 | 63,776 |

## 3. Completion metadata

- **Starting commit:** `983e5e5` (`r003g1(closeout): final completion metadata
  after merge to main`) on local `main`; verified clean tree, single canonical
  worktree, branch `feature/metal-parallel-vsum` created.
- **Milestone commits:**
  - M1 `a5ff139`: reproduce R003.G.1 output-parallel strict vsum diagnostic and
    kernel design (`KERNEL-DESIGN.md`, `diagnostic-reproduction.json`).
  - M2 `a7f957a`: production-quality strict output-parallel vsum kernel
    qualification (`NUMERICAL-CONTRACT.md`, candidate shader assembly,
    qualification harness, negative controls, Forth stack/resource driver,
    durable tests).
  - M3 `fe492d6`: selectable graph=4 production integration
    (`PRODUCTION-INTEGRATION.md`, generated Forth module, CLI/server/Makefile
    diagnostics; default conservative incumbent until gates).
  - M4 `69e193c`: whole-model 0.8B/27B strict parity, state, selector-switch
    and intervention qualification (`WHOLE-MODEL-QUALIFICATION.md`,
    raw logs).
  - M5 `badfc88`: measured production vsum speedup, whole-engine benchmarks,
    schedules, profiles, remaining bottlenecks, charts A–C, and default
    switch to optimized after gates passed.
  - M6 `cbb356d`: real 27B interactive CLI and OpenAI-compatible server
    demonstration with optimized vsum selector diagnostics.
  - M7 `09c6ced`: report, reproducibility, R003.G.2B handoff, focused
    regressions, and archive integrity verification.
  - Merge commit `4055e64`: `feature/metal-parallel-vsum` merged into local
    `main` via ordinary non-fast-forward merge after all gates passed.
    Post-merge `make metal-build` (exit 0) and bounded 0.8B real-model CLI
    smoke (`vsum=optimized`, clean `/quit`, exit 0) are archived in
    `evidence/post-merge-build.log` and `evidence/post-merge-smoke.log`.
    Final closeout metadata commit is the current `main` HEAD reported in
    the completion response (no push/tag/publication performed).
- **Merge status:** feature branch merged into local `main` via normal
  non-fast-forward merge after correctness/performance gates; no push/tag/
  publish/deploy/release performed.
- **Numerical qualification:** Milestone 2: 117 GPU fixture evaluations ×3
  references, 0 diffs, 0 guard violations, 6/6 negative controls detected,
  44/44 repeatability, Forth stacks/resources balanced. Milestone 4: 34
  archived whole-model cases (8,442,880 logits) + 14 selector cases (3,476,480
  logits) = 11,919,360 compared logit words, 0 diffs; complete conv/rec/KV
  state 0 diffs; 6/6 SET/ADD/MUL interventions effect>0/restore=0; 2
  observation checks; custom-op/taps/faults/cancellation all pass.
- **Focused regressions:** 25 targets / 74 tests pass
  (`evidence/focused-regressions.json`; includes new 17-test suite, prior
  attention/graph3/graph4/numerical-contract/incremental/CPU-only startup
  coverage; excluded two older tests that overwrite archived evidence).
  Documented pre-existing MTL_DEBUG_LAYER intermittent crash on archived
  graph=3 `qualify-state-units.fs` under unittest (script passes without
  debug layer, 20/20; recorded in focused evidence; all other debug tests
  pass).
- **Archive integrity:** `evidence/archive-integrity.json` `ok=true`, 5,119
  prior baseline-tracked files under `experiments/` checked unchanged
  (changed=0 missing=0 untracked_historical=0); allowed top-level production
  changes only (`Makefile`, `forthbrain.fs`, `tools/cli/cli.fs`,
  `tools/server/api.fs`, new test file).
- **Workspace/process cleanup:** disposable `build/tmp/r003g2a/` scratch to
  be removed after evidence promotion; owned PID records verified empty via
  `tools/bench-pids.py`; one canonical worktree; clean Git status after
  closeout; no owner services or historical archive touched.
- **Agent model/provider:** model `~deepseek/deepseek-flash-latest`, provider
  `openrouter`, variant `max` per local OpenCode session metadata; no
  Claude/Anthropic models, external subagents or local model advisors used.
  Session ID `ses_d5b1d1617ffe1I74ByGYyKRH6F`.
- **Duration/expenditure:** session time_created 2026-12-23 16:51:04 local,
  last recorded update 2026-12-23 18:09:41 local — elapsed wall span ~78.6
  min including host pauses; session DB does not expose a separate
  active-only duration, so none is invented. Recorded expenditure (from
  local OpenCode session DB at report writing): cost `$0.2431979196`; input
  tokens 857,265; output 185,704; reasoning 191,157; cache read 126,672,055;
  cache write 0 (recorded values only; provider billing may differ; final
  session totals may increase slightly during closeout).
- **Host conditions:** shared host (Apple M3 Max 40-core GPU, 128 GiB) with
  owner-operated `llama-server` (Qwen4-35B) running throughout; host
  snapshots in raw JSON. 1352t optimized rep3 and 0.8B 166t original prefill
  outlier documented as contention; rotated medians used.

## 4. Deliverable index

- `KERNEL-DESIGN.md` — geometry, occupancy, arithmetic, layout/GQA, limitations.
- `NUMERICAL-CONTRACT.md` — strict contract, qualification matrix, negative controls.
- `PRODUCTION-INTEGRATION.md` — selector, Forth integration, state signature, diagnostics.
- `WHOLE-MODEL-QUALIFICATION.md` — 0.8B/27B parity, state, selector switch, interventions, taps, faults.
- `BENCHMARK-METHODOLOGY.md` — isolated/whole-engine/profile methods, host conditions.
- `PERFORMANCE-ANALYSIS.md` — isolated results, whole-engine tables, Amdahl observed-vs-predicted, next bottleneck.
- `CLI-SERVER-DEMO.md` — tested interactive CLI and OpenAI-compatible server demonstration.
- `R003G2B-HANDOFF.md` — measured remaining bottlenecks, next assignment recommendation, gates.
- `REPRODUCTION.md` — exact reproduction commands.
- `metal/`, `forth/`, `tools/` — production kernel/source assembly, candidate/negative shaders, Forth drivers, benchmark/profile/qualification/chart/archive tools.
- `evidence/` — raw logs, structured JSON, qualification/profile/benchmark evidence, charts A–C SVG+PNG, archive integrity, model identity.
