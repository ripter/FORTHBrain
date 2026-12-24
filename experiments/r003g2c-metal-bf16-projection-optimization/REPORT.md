# R003.G.2C — Strict Metal BF16 Projection Optimization: Report

## HOW TO TRY THE FASTER FORTHBRAIN METAL BACKEND

```sh
cd ~/dev/FORTHBrain-public
make metal-build

# Verified 27B graph=4 interactive CLI (a7 is the default strict BF16 selector;
# METAL_BF16_KERNEL=inc selects the retained incumbent reference/fallback):
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/stats\n/quit\n' | \
  make metal-chat \
    METAL_MODEL=qwen38-27b \
    METAL_GRAPH=4 \
    METAL_WORKERS=10 \
    METAL_BATCH=32 \
    METAL_CONTEXT=4096 \
    METAL_KERNEL=q8opt \
    METAL_GEMM=r002 \
    METAL_ELEM=native \
    METAL_BF16_KERNEL=a7

# Verified OpenAI-compatible server (loopback; owner services untouched):
FORTHBRAIN_QWEN38_27B="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
FORTHBRAIN_MODELS_DIR="$HOME/dev/localGGUF/" \
FORTHBRAIN_METAL_KERNEL=q8opt \
FORTHBRAIN_METAL_BF16_KERNEL=a7 \
tools/server/run-server.sh --model qwen38-27b --backend metal --graph 4 \
  --vsum optimized --port 18643 --host 127.0.0.1 --workers 10 --batch 8 \
  --context 4096 --gemm r002 --elem native --thinking off --preserve on \
  --max-tokens 16 --log-stats
```

`/stats`, the server banner, `[stats]` lines and `x_fb` report the effective
`bf16_kernel` plus `bf16_a7_calls`, `bf16_a7_fallbacks` and device-measured
`bf16_req_l2_rows` / `bf16_req_l3_rows`. Graph=2 remains the Metal default;
ordinary CPU defaults are unchanged. Evidence: `evidence/cli-server/`,
`CLI-SERVER-DEMO.md`.

## 1. Answers to the 16 completion questions

### Q1. What was limiting BF16 Q/K/V projection performance?

Measured, in order of importance (`BASELINE-KERNEL-PROFILE.md`):

1. **Per-row exact-integer fallback stragglers.** 0.59–0.80 % of real rows
   failed the incumbent `a6` certificate (margin `2^-45·sum_abs + 1e-33`), and
   each fallback row is a 640-iteration serial binary64 emulation chain on one
   SIMD group, ≈ 0.4–0.7 ms when isolated (a 64-row K window with one fallback
   row measured 445 µs versus 43 µs without it). With 6–100 fallback rows per
   call this dominated K/V and a large part of Q.
2. **An over-conservative certificate**: the margin is set by the double-single
   rounding error (`3·2^-48·sum_abs`) although the quantity that must be
   protected against the CPU reference is the binary64 tree rounding error
   (`2^-53·Σ|a_i+p_i|`). A row fails with probability `≈ 2·ε_b/ulp(result)`.
3. **Certified arithmetic throughput** ≈ 27 scalar operations per MAC (TwoProd,
   two TwoSums, magnitude accumulation, per-element flags). float4 per thread
   does *not* reduce the instruction count on a 32-lane GPU, so Q decode sat at
   ≈ 150 GB/s logical against 344 GB/s for the unqualified FP32 research kernel.
4. **K/V at B=1 are latency-limited** (8,192 threads; ≈ 20 GB/s although the
   tensor is cache-sized). Prefill is compute-bound, and the incumbent
   dispatch used `a6b4` for K/V at B ≥ 16 where `a6` is 1.2–1.4× faster.

### Q2. Was the existing numerical certification justified?

**Yes, in the ordinary domain — it bounds the difference to the CPU tree
result, not just to the exact real-number result** (`CERTIFICATION-ANALYSIS.md`
§2). The eight `a6` lanes are the incumbent lanes, so `sum_abs ≥ Σ|a_i+p_i|`;
the tree error (`2^-53·Σ|a_i+p_i|`) and the double-single error
(`≤ 3.12·2^-48·sum_abs`, error-free TwoProd/TwoSum) sum to
`3.13·2^-48·sum_abs < 2^-45·sum_abs` (2.56× margin). Flush-to-zero losses are
absolute `≤ 2^-126` per flushed value and are covered by the `1e-33` floor for
`K ≤ 28,000` with results inside the certified exponent window; exact-zero
operands are skipped by a branch and return the CPU `+0.0`. The weakness was
cost, not soundness: the margin is ~2^5 larger than the tree-error term it
protects, which is exactly why rows fell back (Q3 of `PERFORMANCE-ANALYSIS.md`).

### Q3. Were any real numerical counterexamples discovered?

No counterexample was found against the incumbent `a6` certificate or the CPU
reference on the tested domain (including signed zeros, subnormals, `±2^60`
tree-order and lane-order fixtures, midpoints, overflow and 104,197 non-finite
words). **Three real defects in the new code were found by the campaign and
fixed before merge:**

1. *Candidate tail defect* — the K remainder (`K % 32 ≠ 0`) was applied on all
   eight lanes of a row, so those rows returned up to 8× the true sum and were
   nevertheless L1-certified. Caught by the `k_tail` fixtures (279 in the full
   run); the production shape `K=5120` was unaffected, which is why the tail
   fixtures stay in the durable suite.
2. *Stack-balance defect* — the first device-counter reader leaked one cell per
   request (`DEPTH=74` instead of 0 in the whole-model drivers); fixed.
3. *Encoder-binding defect* — the graph=2/3 pre-projection slots bound the a7
   kernel with the 3-buffer incumbent encoder, so graph=2 batched prefill
   produced wrong results (all 248,320 logits differed) while graph=4 was
   exact. Caught only by the 27B whole-model selector driver; fixed with a
   shared 4-buffer encoder and all drivers rerun.

A diagnostic-twin layout bug (`a8b2d`, not production) was also fixed.

### Q4. Which optimization candidates succeeded?

**`bf16_a7_strict_dd_cert_s8_v4`**: the three-level certified cascade
(L1 vectorized double-single → L2 triple-single with exact low-part handling and
a `2^-53·(1+2^-20)·Σ|a+p|` margin → L3 unchanged exact integer) with
device-side L2/L3 row counters, behind `FORTHBRAIN_METAL_BF16_KERNEL`
(`a7` default for every `M < 65536` BF16 projection at any batch; `inc`
incumbent; `a7all` alias). The separate level is what removed ~99 % of the
incumbent fallbacks at ≈ 45 lane-ops per MAC instead of ~10^3 integer
operations per FMA.

### Q5. Which candidates were rejected, and why?

* `a9` (L2-only, no L1): 117 µs vs 93–210 µs at K B=1, but ≈ 2× L1 at B = 8
  and B = 32 — only affordable if every call had an L2 straggler.
* `a8b2` (2 tokens per weight load): never faster than one-token-per-lane a7
  in any paired round (memory traffic was not the limit at these shapes);
  qualified (0 differences) but not selected.
* A 16-lane-per-row exploration (`s16`): not archived, no claim attached.
* Uncertified double-single / FP32 / `simdgroup_matrix` kernels: not strict;
  hardware matrix instructions cannot express the binary64 even/odd tree with a
  certifiable margin.
* Changing the `output.weight` projection: no material measured gain, left on
  the incumbent.
* Ideas not built: branch-light select-based exact level, transposed-activation
  multi-token tiles, speculative splitting of the exact fallback (cannot be
  certified). They are the next BF16 items in `R003G2D-HANDOFF.md`.

### Q6. How much faster is isolated BF16 decode?

B=1, real GGUF tensors, identical inputs, paired grouped GPU time, 0 bit
differences: **K 5.57×** (532.7 → 95.7 µs), **V 5.45×** (535.4 → 98.2 µs),
**Q 1.07×** (836.6 → 778.8 µs; level within session variance). BF16 Q/K/V
kernel time per decode token: **30.48 → 15.56 ms**.

### Q7. How much faster is batched BF16 prefill?

B = 2/4/7/8/16/19/32: **Q 1.55/1.93/1.99/1.96/1.68/1.67/1.67×**,
**K 5.22/4.14/3.56/3.27/1.82/1.85/2.12×**, **V 5.31/4.26/3.50/3.28/3.76/3.68/2.59×**
against the production incumbent dispatch (`a6` for B<16, `a6b4` for B ≥ 16).
Graph=4 kernel time per 32-token chunk **255.5 → 143.6 ms**; graph=2 (BF16 Q on
GPU only) **198.1 → 118.9 ms**.

### Q8. How did fast-path acceptance and exact-fallback rates change?

Incumbent: 99.2–99.4 % certified, 0.59–0.80 % exact-integer rows (archived real
activations). Cascade, **device-measured on real 27B activations** (whole-model
drivers and CLI/server runs): L1 accepts 97.6–99.4 % of rows; 0.6–2.4 % enter
L2, which resolves ~99 % of those; **0.006–0.016 % of all Q/K/V rows reach the
exact level** (e.g. 158 of 1,032,192 rows in the 65-token CLI run; 1,180 of
≈ 9.1 M rows in the 547-token graph=4 run). Per Q decode call that is ≈ 1.8
exact rows, per K/V decode call ≈ 0.16.

### Q9. How much faster is actual 27B generation?

Primary rotated 48-token benchmark, graph=4, medians: **4.814 → 5.319 tok/s
(+10.5 %)** at 55 tokens, **4.766 → 5.238 (+9.9 %)** at 166, **4.498 → 4.928
(+9.6 %)** at 547. Paired same-process 5-rep check: decode time ratio
**0.910 / 0.908** (+9.9 % / +10.2 %), spread ≤ 1.2 %. Graph=2 decode is
unchanged (BF16 Q/K/V decode runs on the CPU in `bf16=auto`).

### Q10. How much faster is actual 27B prompt processing?

Graph=4 prefill medians **25.60 → 27.95 (+9.2 %)**, **27.07 → 29.61 (+9.4 %)**,
**27.31 → 29.53 (+8.1 %)** tok/s at 55/166/547 tokens; paired ratios 0.905 /
0.912 (+10.5 % / +9.7 %). Graph=2 (Q projection on GPU, K/V on CPU): medians
**+5.1 % / +5.4 % / +4.8 %**, paired +6.2 % / +5.6 %.

### Q11. How did graph=2 and graph=4 benefit?

Graph=4 benefits on both phases (≈ +10 % decode and prefill) because BF16
Q/K/V are GPU-resident there. Graph=2 benefits on prefill only (+5–6 %,
BF16 Q at B ≥ 16). Graph=2 remains faster than graph=4 on decode
(5.99 vs 5.32 tok/s at 55 tokens) and stays the Metal default.

### Q12. Does the optimized implementation retain the one-wait graph=4 topology?

Yes. Every graph=4 run has `sync_waits` equal to the forward count (49 / 53 /
65 for 55 / 166 / 547-token runs), zero KV uploads/downloads, zero fallbacks,
`copied_b = 0`, `mapped_b = 31,458,000,896`.

### Q13. Are complete logits and persistent state identical within the strict contract?

Yes. Whole-model qualification on the final integration: **12/12 drivers PASS
on both models** — 27B selector driver 15 cases (inc vs a7 vs a7all, B=1/8/19/
32, partial batches, long prompts, seeded sampling, graph=2 and graph=4) with
21 complete 248,320-logit vectors, 0 diffs; persistent conv 5,898,240 B,
recurrent 150,994,944 B and KV layer 2,097,152 B with 0 diffs; graph=2 vs
native CPU 6 cases; archived graph=4 model 17 cases, taps/custom 6, faults 15,
interventions 6. Kernel-level: 511 fixtures, 2,719,253 outputs, 0 bit
differences vs CPU / Metal incumbent / Python reference.

### Q14. Do incremental reuse and programmable computation still work?

Yes. Selector driver: growing context `reused=19 reason=none`, edited history
`reused=0 reason=prefix-mismatch`, selector switch `valid_after=0
reason=state-invalidated` with a 0-diff replay; activation observation and
SET/ADD/MUL interventions restore exactly; custom projection bindings are not
bypassed; fault/cancellation recovery passes. Server demo: turn 2
`reused=28 new=24 replay=none`, edited replay `prefix-mismatch`, cancellation
`finish=cancelled` then `state-invalidated` recovery.

### Q15. What are the three largest remaining measured bottlenecks?

Modeled card185 graph=4 decode after the change: (1) **strict Q8_0 projections
39.0 %**, (2) **recurrent gating/decay/sigmoid 18.7 %**, (3) **BF16 Q/K/V
8.6 %** (was 15.6 %), followed by DeltaNet state update 7.3 %, Conv1D 7.0 %,
BF16 output 4.8 %, attention softmax 3.3 %. Prefill: Q8_0 46.3 %, BF16 Q/K/V
13.8 % (was 22.2 %), RMSNorm 12.5 %, DeltaNet 10.1 %.

### Q16. What should R003.G.2D optimize next?

**Strict recurrent gating / decay / sigmoid** (measured #2 decode category at
18.7 %, confirmed by measurement rather than assumption). Scope, gates and the
secondary list (Q8 prefill headroom, DeltaNet/Conv1D exact-fallback structure,
BF16 residue: transposed multi-token tile, branch-light exact level, untouched
output projection) are in `R003G2D-HANDOFF.md`. No R003.G.2D work was started.

## 2. Compact before/after performance table (actual measurements)

| Measurement | Before (incumbent) | After (a7) | Change |
|---|---:|---:|---:|
| Isolated K decode B=1 | 532.7 µs | **95.7 µs** | **5.57×** |
| Isolated V decode B=1 | 535.4 µs | **98.2 µs** | **5.45×** |
| Isolated Q decode B=1 | 836.6 µs | 778.8 µs | 1.07× |
| Isolated Q prefill B=8 / B=32 | 3696 / 12381 µs | **1885 / 7432 µs** | 1.96× / 1.67× |
| Isolated K prefill B=8 / B=32 | 691 / 1856 µs | **212 / 877 µs** | 3.27× / 2.12× |
| Isolated V prefill B=8 / B=32 | 697 / 1728 µs | **213 / 666 µs** | 3.28× / 2.59× |
| BF16 Q/K/V kernel time per decode token | 30.48 ms | **15.56 ms** | **1.96×** |
| 27B graph=4 decode tok/s 55 / 166 / 547t | 4.814 / 4.766 / 4.498 | **5.319 / 5.238 / 4.928** | **+10.5 / +9.9 / +9.6 %** |
| 27B graph=4 prefill tok/s 55 / 166 / 547t | 25.60 / 27.07 / 27.31 | **27.95 / 29.61 / 29.53** | **+9.2 / +9.4 / +8.1 %** |
| 27B graph=4 paired decode time ratio (55 / 166t) | 1.000 | **0.910 / 0.908** | **+9.9 / +10.2 %** |
| 27B graph=2 prefill tok/s 55 / 166 / 547t | 24.88 / 25.60 / 23.11 | 26.14 / 26.99 / 24.21 | +5.1 / +5.4 / +4.8 % |
| 27B graph=2 decode tok/s | 5.990 / 5.931 / 5.601 | 5.993 / 5.974 / 5.523 | unchanged (a7 unused) |
| Rows reaching exact-integer arithmetic (real activations) | 0.59–0.80 % | **0.006–0.016 %** | ~40–100× fewer |
| Modeled BF16 Q/K/V share of graph=4 decode | 15.6 % | 8.6 % | −7.0 pp |
| Blocking waits per graph=4 forward | 1.0 | 1.0 | unchanged |
| Strict kernel qualification | — | 2,719,253 outputs, 0 diffs, 6/6 negatives | PASS |
| Whole-model qualification | — | 12/12 drivers, both models | PASS |

Logical bandwidth is weight bytes / kernel GPU time, not DRAM traffic. Absolute
whole-engine times are shared-host dependent; raw per-repetition samples are
kept (`evidence/whole-engine-bench.json`, `evidence/paired-whole-engine.json`).

## 3. Deliverables

`experiments/r003g2c-metal-bf16-projection-optimization/`: `REPORT.md`,
`BF16-EXECUTION-INVENTORY.md`, `BASELINE-KERNEL-PROFILE.md`,
`BF16-NUMERICAL-CONTRACT.md`, `CERTIFICATION-ANALYSIS.md`,
`BF16-GEMV-CANDIDATES.md`, `BF16-GEMM-CANDIDATES.md`,
`KERNEL-QUALIFICATION.md`, `PRODUCTION-INTEGRATION.md`,
`BENCHMARK-METHODOLOGY.md`, `PERFORMANCE-ANALYSIS.md`, `CLI-SERVER-DEMO.md`,
`R003G2D-HANDOFF.md`, `REPRODUCTION.md`; `metal/` (candidate + merged shader),
`forth/` (generated modules, qualification/benchmark/debug drivers), `tools/`
(17 scripts), `evidence/` (raw JSON/logs, charts A–D in SVG+PNG).

## 4. Repository, commits and validation counts

* Canonical checkout `~/dev/FORTHBrain-public`, single worktree; work branch
  `feature/metal-bf16-projection-optimization`; no additional worktrees,
  clones or external project directories.
* Starting commit `8d4abb2615bb72a742390b59ce3b61bcc3cc9514` (clean `main`).
* Milestone commits on the feature branch: `2421a95` (M1–M5 inventory,
  contract, certification analysis, cascade kernel, qualification harness),
  `1cb5659` (M6–M7 integration, kernel qualification, whole-model 12/12),
  `316a772` (M8–M10 final policy, performance, candidates, charts, CLI/server
  demo, handoff, this report), `f634f93` (focused-regression and archive
  evidence). Merged into local `main` with an ordinary **non-fast-forward**
  merge `41e8dc8`; closeout commits on `main`: `f1992aa` (post-merge build and
  smoke logs) and the commit that adds this metadata (hash in the completion
  message). No push, tag, publish or deploy was performed.
* Post-merge verification: `make metal-build` exit 0 and a bounded 0.8B
  graph=4 real-model CLI smoke with the default selector
  (`bf16_kernel=a7`, `bf16_a7_calls=0`, `q8_decode=s32_r1_u16`,
  `vsum=optimized`, clean `/quit`, exit 0) —
  `evidence/post-merge-build.log`, `evidence/post-merge-smoke.log`.
* Workspace: disposable `build/tmp/r003g2c/` scratch removed after evidence
  promotion; owned PID records empty; no assignment-owned process remains.
* Production files changed: `forthbrain.fs`, `tools/cli/cli.fs`,
  `tools/server/api.fs`, `Makefile`, new
  `tests/test_metal_bf16_projection_r003g2c.py`; everything else is under the
  new experiment directory or ignored `build/` scratch.
* Model identity: `Qwen3.8-27B-UD-Q8_K_XL.gguf` 31,457,991,680 B, SHA-256
  `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`
  (`evidence/model-identity.log`).
* Archive integrity: see `evidence/archive-integrity.json` (5,476 baseline
  files checked against `8d4abb2`, 0 changed).
* Focused regressions: **30 targets / 73 tests, all pass** on the recorded
  run (`evidence/focused-regressions-g2c.json`, `evidence/focused-regressions-g2c.log`).

## 5. Limitations and disclosures

* Shared host with an owner `llama-server`; absolute times vary between
  sessions. All ratios are paired inside one process. The 1352-token workload
  was not measured.
* The refreshed bottleneck profile is modeled (archived KPROF counts ×
  isolated kernel times), not hardware per-category counters.
* The first focused-regression run failed on two stale assertions in the new
  test file itself (fragments of the removed Q-decode carve-out and a wrong
  negative-control class expectation in the reduced fixture set); the test was
  corrected and the runner repeated. No production code changed for it. The
  second pass showed one transient failure of the pre-existing R003.G.2B unit
  script test (`qualify-q8opt-units.fs`: non-zero exit without output) that
  passed in passes 1 and 3 and in 6/6 standalone reruns; the archived evidence
  is the third pass.
* Exploratory measurements (fallback straggler windows, removed 16-lane
  variant) are labelled as such and are not part of the reproducible archive.
* Q decode in isolation is level (0.97–1.07×); its production enablement rests
  on the paired whole-engine real-activation comparison, whose per-run exact
  level is 0.006–0.016 % of rows.
* Session metadata: local OpenCode DB, session
  `ses_d59240683ffeGLrPgB3Fyoaleo`; model `minimax/minimax-m4`, provider
  `openrouter`, variant `max`; `time_created` 2026-12-24 02:02:43 EST;
  recorded `time_updated` 2026-12-24 04:48:08 EST (165.4 min span including
  benchmark waits; active-only time is not exposed); recorded cost
  $9.05793960 at that moment (tokens input 853,474, output 203,738, reasoning
  260,137, cache read 138,855,552, cache write 0; provider billing may differ).
  No Claude/Anthropic model, external subagent or local model advisor was used.
