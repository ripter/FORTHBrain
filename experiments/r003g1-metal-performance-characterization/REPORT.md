# R003.G.1 — Metal Performance Characterization Report

Assignment: establish a reproducible, non-perturbing performance baseline and
whole-engine profile for FORTHBrain on Apple M3 Max (Qwen3.8-27B and
Qwen3.5-0.8B), explain the graph=4 long-context decode regression, quantify the
strict numerical-fidelity cost and bandwidth/compute limits, and hand off a
prioritized strict optimization roadmap and a design-only fast-contract
proposal. No production behavior, defaults, claims, or historical archives were
changed.

All evidence is under `experiments/r003g1-metal-performance-characterization/`
(`REPORT.md`, nine companion documents, `tools/`, `forth/`, `metal/`,
`evidence/`). Structured figures are recalculated from raw logs by the archived
scripts; see `REPRODUCTION.md`.

## 1. Answers to the eleven completion questions

### Q1. What is the reproducible performance baseline and how does FORTHBrain compare to current llama.cpp and archived results?

Fresh rotated sequential campaign (3 reps 55/166/547 tokens, 2 reps 1352; 48
new tokens; ctx 4096; B=32; greedy; 2-token warmup + reset). Engine endpoint
medians (tok/s, prefill / decode), structured in
`evidence/performance-summary.json`:

| Model / engine | w3_short 55 | card185 166 | long512 547 | long1200 1352 |
|---|---:|---:|---:|---:|
| 27B Metal g4 (graph=4) | 25.07 / 4.49 | 22.70 / 3.39 | 24.43 / 3.13 | 22.43 / 1.76 |
| 27B Metal g3 (graph=3) | 24.26 / 4.63 | 24.25 / 3.81 | 21.29 / 4.37 | 16.88 / 3.20 |
| 27B Metal g2 (graph=2) | 24.90 / 6.05 | 24.72 / 5.98 | 22.66 / 5.08 | — |
| 27B CPU R002 | 12.10 / 3.93 | 15.66 / 3.85 | 14.89 / 3.80 | — |
| 0.8B CPU R002 | 272.26 / 77.32 | 262.85 / 75.12 | 226.60 / 68.66 | — |
| 0.8B Metal g4 | 199.46 / 18.31 | 199.87 / 16.99 | 184.74 / 13.62 | — |
| Current llama.cpp 27B (Homebrew 1.2.0 b13368) | 96.20 / 9.34 | 135.47 / 8.97 | 171.17 / 9.07 | 184.05 / 9.21 |
| Current llama.cpp 0.8B | 1380.14 / 105.14 | 2823.61 / 103.43 | 3699.10 / 98.04 | — |

Token sequences agree across FORTHBrain engines for every workload; all runs
passed. Shared-host conditions were contended (see Q11 and methodology); these
are contended-host medians, not quiet-host guarantees. Archived R003.F.4D
baseline was independently verified byte-for-byte against its raw evidence:
`evidence/archived-baseline-verification.json` `all_ok=true`. The fast default
for 27B Metal decode remains graph=2; graph=4 is slower than graph=3 at long
context. `BASELINE-COMPARISON.md` and Chart A present full detail; the prior
dev-build llama.cpp 1.1.1 outputs are preserved as `devbuild-1.1.1-*`.

### Q2. Where does 27B graph=4 execution time go?

Whole-engine profile (raw logs `evidence/profile/`, modeled category times from
measured isolated production kernels × verified dispatch counts; reconciliation
within ±9% of measured GPU active; structured `evidence/whole-engine-profile.json`):

**Prefill** is dominated by projections: Q8_0 batched GEMM 43.1–45.2% of GPU
active, BF16 Q/K/V 19.8–22.9%, strict RMSNorm 11.1–11.6%, DeltaNet state update
~9%, Conv1D+commit ~5.2%. Value accumulation grows with context 0.7%→6.8%.

**Decode** card185 (166t): Q8_0 GEMV 31.0%, recurrent gating 14.3%, attention
value accumulation 13.5%, BF16 Q/K/V 12.9%, DeltaNet update 5.6%, Conv1D 5.3%,
BF16 output 3.7%, softmax 2.5%. At long512 (547t) decode, **attention value
accumulation is the largest single category at 27.9%**, followed by Q8 GEMV
22.3%, recurrent gating 10.3%, BF16 Q/K/V 9.3%, softmax 5.3%.

At card185 graph=4 the complete request (53 forwards) has engine wall 17.855 s,
GPU active 17.669 s (98.9% of wall), encode 81.4 ms, commit 0.3 ms, queue delay
31.9 ms, GPU idle gaps 173.6 ms, true sync overhead 120.4 ms (**0.67% of wall**),
85,744 dispatches and 63,643 explicit barriers. Blocking waits are almost
entirely overlapped with useful GPU work. `WHOLE-ENGINE-PROFILE.md`, Chart B.

### Q3. Why is graph=4 decode slower than graph=3, and does the degradation reproduce?

Yes. Fresh medians reproduce a context-growing g4-vs-g3 decode penalty:
+3.2% ms/step at 55 tokens, +12.6% at 166, +39.7% at 547, +82.1% at 1352,
matching the archived directional trend with identical token sequences
(`GRAPH4-DECODE-ROOT-CAUSE.md`, `evidence/graph4-root-cause.json`).

Root cause classification: primarily **strict arithmetic emulation plus an
inefficient, low-occupancy strict attention implementation**, with GQA memory
amplification secondary and scheduling/host jitter minor. Isolated L=547 B=1
one-layer strict costs: value accumulation 7.6157 ms (one thread per 64-dim
group → only 96 threads), softmax norm 1.30 ms (24 threads), scores 0.1259 ms
(5.12× native same-order FP32), exp 0.0496 ms (11.68× native), softmax fused
1.5574 vs 0.3750 ms native; 16-layer context-stage total reaches ~111 ms/token
at L=547 and ~265 ms/token at L=1352. A **bit-identical** exact output-parallel
vsum mapping is 0.3215 ms (23.68× faster, 0 bit diffs). Logical vsum bandwidth
is only ~2.3 GB/s vs 378.9 GB/s measured streaming read (not DRAM-bound).
Graph=3 avoids ~3.28 s GPU decode attention work at card185 but pays 901 waits,
3.05 s idle gaps, 676 ms true sync and 770 ms profiled CPU attention; graph=4
removes CPU attention sync yet adds more strict GPU attention cost than it
saves. Causation is not memory bandwidth, cache layout (layer 0 vs 15 offsets
differ ~0.1%), host jitter, or command scheduling.

### Q4. What does strict numerical fidelity cost versus native/research alternatives?

Isolated non-production contrasts on real 27B shapes/weights (same-session
controls; `NUMERICAL-FIDELITY-COST.md`, `evidence/fidelity-cost.json`,
`evidence/fidelity-tax-share.json`, Chart C):

| Contrast | Strict vs alternative | Numeric result |
|---|---:|---|
| Exact output-parallel vsum (strict order preserved) | **23.68× faster** | **0 bit diffs** |
| Native per-dim vsum | 38.0× faster | 0 bit diffs (different arithmetic/algorithm) |
| Native fused softmax | 4.15× faster | max abs 2.98e-8 |
| Native softmax exp | 11.68× faster | max abs 5.96e-8 |
| Native score kernel (same order) | 5.12× faster | 0 bit diffs (normal domain) |
| Native attention gate | 8.75× faster | max abs 4.77e-7 |
| RoPE/QK head norm native | 1.48–1.57× faster | 0–9.5e-7 |
| Strict RMSNorm B=32 | 67.6× slower than native (fallback mix 2.89× normal) | max abs 3.81e-6 |
| Strict DeltaNet B=1/B=4 | 23.4× / 18.3× slower than native (forced fallback 5.85–10.48× normal) | state max abs up to 3.91e-3 |
| Strict BF16 output B=1 | 1.37× slower than unqualified DD tree | 0 diffs ordinary domain only |
| Strict BF16 attn_q B=32 | 9.75× slower than unqualified FP32 `c2` | 348k bit diffs vs strict |

Estimated upper-bound strict-fidelity tax: **21.1%** of card185 decode wall,
**25.6%** of long512 decode wall, **35.7%/36.2%** of prefill wall. A large
strict-compatible recovery is available without relaxing fidelity: exact
output-parallel vsum alone projects ~1,457 ms recovered on the card185 request
(~13% decode GPU active) and ~621 ms on the 7-step long512 decode (~27%). The
non-qualified research BF16 alternatives `b1_dd_tree`/`c1`/`c2` failed archived
adversarial/whole-model gates and are not production candidates.

### Q5. What are the bandwidth and compute limits?

Measured practical device streaming bandwidth on 1 GiB shared buffers: **378.9
GB/s read**, 330.1 GB/s copy, 324.2 GB/s write. 27B active weights are
29,516,267,520 bytes (Q8_0 24,624,660,480 + BF16 4,891,607,040). Isolated decode
projection effective logical bandwidth: Q8 GEMV 211.0 GB/s, BF16 GEMV 91.2
GB/s. Weight-only ceilings: **12.84 tok/s** at 378.9 GB/s, **7.15 tok/s** at
211 GB/s, ~10.16 tok/s at 300 GB/s. At L=547 decode, unique KV is 71.7 MB but
6× GQA logical read amplification produces ~215 MB each for scores K and vsum V
(~429 MB logical attention reads plus intermediates per token) — yet vsum runs
at ~2.3 GB/s effective, proving it is occupancy/compute-bound, not bandwidth
bound. Full analysis in `BANDWIDTH-AND-COMPUTE-ANALYSIS.md`,
`evidence/bandwidth-analysis.json`.

### Q6. Is the profiling instrumentation invariant/non-perturbing?

Yes, validated on both models and graphs 4/2 (`evidence/profiling-invariance.json`
`all_ok=true`): 0 logit diffs over all 248,320 logits and 0 token diffs in every
case; command buffers, dispatches, barriers, reuse-qualified signatures and
effective batch (32) identical OFF vs ON; disabled profiler produces zero
records; wall difference within noise (−2.7% to +0.95%). The diagnostic profile
bridge is generated from the archived production `bridge.m` and adds host-only
per-kernel dispatch counters only when enabled; the archived file is untouched.
Invariance methodology and CPU stage-timer caveat (host `utime` timers imposed
massive overhead on native CPU decode; not used for CPU attribution) are in
`HOST-AND-MEASUREMENT-METHODOLOGY.md` and `WHOLE-ENGINE-PROFILE.md`.

### Q7. Is the archived baseline verified and are historical archives preserved?

`tools/verify_archive_integrity.py` checked all **4,936** baseline-tracked files
under `experiments/` outside this assignment by SHA-256 against starting commit
`f7f2bb0`: `changed=0`, `missing=0`, `untracked_historical=0`, cited prior
evidence unchanged, and no top-level production files changed
(`evidence/archive-integrity.json`, `ok=true`). The archived historical baseline
table was also independently recalculated and matched
(`evidence/archived-baseline-verification.json` `all_ok=true`). No historical
archive text was rewritten.

### Q8. What is the prioritized optimization roadmap and conditional upside?

`OPTIMIZATION-ROADMAP.md` / `evidence/optimization-roadmap.json` rank 11
candidate families by measured share, numeric risk and whole-engine leverage.
Top strict candidates: (1) exact output-parallel vsum (measured 23.7×,
bit-identical); (2) strict Q8_0 batched GEMM tiling (prefill 43–45% share);
(3) strict attention score/softmax/exp optimization; (4) strict Q8_0 decode
GEMV; (5) strict BF16 projection; then KV/GQA layout, wider prefill batches,
DeltaNet, RMSNorm, sync overhead and 0.8B F16 offload. Conditional **projected**
(not measured end-to-end) Amdahl scenarios (`evidence/conditional-scenarios.json`,
Chart D):

| Scenario | Measured baseline | Projected GPU-active reduction | Conditional projected target |
|---|---:|---:|---:|
| card185 27B g4 decode — strict roadmap | 3.39 tok/s | −20.9% | ~4.28 tok/s |
| long512 27B g4 decode — strict roadmap | 3.13 tok/s | −33.1% | ~4.68 tok/s |
| card185 27B g4 prefill — strict roadmap | 22.70 tok/s | −17.6% | ~27.6 tok/s |
| long512 27B g4 prefill — strict roadmap | 24.43 tok/s | −21.4% | ~31.1 tok/s |
| card185 27B g4 decode — fast-contract diagnostic | 3.39 tok/s | −28.5% | ~4.74 tok/s |
| long512 27B g4 decode — fast-contract diagnostic | 3.13 tok/s | −40.9% | ~5.29 tok/s |

All scenario targets are explicitly projections conditional on assumed strict
speedups; they must not be quoted as measured results. Default Metal graph
selection should not change until a strict graph=4 path wins reproducibly with
all gates intact.

### Q9. Is a fast/approximate contract viable, and what would it require?

Design-only: `FAST-CONTRACT-PROPOSAL.md`. **No fast/approximate tier is
implemented, selectable or enabled.** Native/research diagnostic alternatives
show meaningful isolated upside (native per-dim vsum 38×, fused softmax 4.15×,
native exp 11.7×, gate 8.75×, research FP32 BF16 projections up to 9.75×) but
change numerical outputs and recurrent-state drift (e.g. DeltaNet state max abs
~3.9e-3 over four tokens). Any future fast contract requires explicit tier
separation from strict mode, pre-registered oracle/metric/threshold gates,
whole-model acceptance (logit/token/state), state-isolation safeguards, and
never relaxing the strict contract; do not port the diagnostic contrast kernels
into production inference without that qualification.

### Q10. What should R003.G.2 do next?

`R003G2-HANDOFF.md`: implement the strict exact output-parallel vsum first
(measured 23.68× isolated, bit-identical) with full acceptance gates (isolated
fixtures incl. exceptional domains, whole-model 248,320-logit 0 diffs and token
identity both models, profiling invariance, rotated baseline win, regression
and archive-integrity checks). Then strict Q8 batched GEMM tiling for prefill,
strict score/softmax/exp and Q8 decode GEMV optimizations, and measure real
fallback rates for RMSNorm/DeltaNet before deeper work. Defer fast-contract
work unless separately authorized.

### Q11. What validation, workspace/process hygiene, and metadata apply to this assignment?

- **Validation:** focused regression suite (9 tests: deliverables, archived
  baseline, performance summary, profiling invariance, whole-engine profile,
  fidelity cost, bandwidth, archive integrity, charts)
  `evidence/focused-regressions.json` `ok=true`; archive integrity `ok=true`
  (4,936 files); all raw logs preserved; no owned benchmark/capture processes
  remain; disposable scratch under `build/tmp/r003g1/` removed after evidence
  promotion; single worktree; explicit-path Git staging only; no push/tag or
  remote publication.
- **Host conditions:** Apple M3 Max 40-core GPU; shared host highly loaded
  during portions (loadavg observed up to ~70); all affected results labeled as
  shared-host ranges and isolated benchmarks archived with fast-state controls
  (control probe 177.9/177.8 µs start/end for the final isolatedrun;
  contended first run preserved separately). These are not quiet-host
  guarantees.

## 2. Summary table — measured vs projected

| Claim | Value | Type |
|---|---:|---|
| 27B Metal g2 decode, card185 (fresh median) | 5.98 tok/s | **Measured** |
| 27B Metal g4 decode, card185 (fresh median) | 3.39 tok/s | **Measured** |
| 27B Metal g4 decode, card185 vs g3 penalty | +12.6% ms/step | **Measured** |
| 27B Metal g4 decode, long1200 vs g3 penalty | +82.1% ms/step | **Measured** |
| Current llama.cpp 27B decode, card185 | 8.97 tok/s | **Measured** |
| Whole-engine card185 g4 GPU active / wall | 17.669 s / 17.855 s | **Measured** |
| Card185 g4 true sync overhead | 0.67% of wall | **Measured** |
| Long512 decode vsum share of GPU active | 27.9% | **Measured/modeled** (isolated kernels × dispatch counts) |
| Strict exact output-parallel vsum isolated speedup | 23.68× (7.6157→0.3215 ms), 0 bit diffs | **Measured** (isolated diagnostic) |
| Device streaming read bandwidth | 378.9 GB/s | **Measured** (1 GiB buffer) |
| 27B Q8 decode effective logical bandwidth | 211.0 GB/s | **Measured** (isolated) |
| Weight-only 27B decode ceiling at 378.9/211 GB/s | 12.84 / 7.15 tok/s | **Measured inputs, derived ceiling** |
| Strict-fidelity tax (card185 decode wall) | ~21.1% | **Modeled attribution** (upper bound) |
| Exact-vsum recoverable card185 request time | ~1,457 ms | **Projected** (Amdahl from isolated speedup) |
| Strict-roadmap long512 decode | ~4.68 tok/s | **Projected** |
| Fast-contract diagnostic long512 decode | ~5.29 tok/s | **Projected, unqualified diagnostic** |

Clearly distinguished: end-to-end baseline figures and isolated kernel times
are measured; whole-engine category times are modeled from measured kernels ×
counts; optimization/scenario targets are conditional projections and are not
claimed as achieved.

## 3. Completion metadata

- **Starting commit:** `f7f2bb0` (`f7f2bb0...` R003.F.4D closeout) on local
  `main`.
- **Assignment branch:** `research/metal-performance-r003g1`.
- **Milestone commits:**
  - M1 `c5b7568`: host conditions, sustained timing-variation probe, measurement
    methodology.
  - M2 `b4d267b`: fresh rotated baseline vs current llama.cpp, archived baseline
    verification and `BASELINE-COMPARISON.md`.
  - M3 `47f5833`: profiling bridge, latency-invariance validation, whole-engine
    profile instrumentation and raw profile logs.
  - M4 `fb7ff39`: isolated production-kernel timings and whole-engine profile
    evidence/analysis (`WHOLE-ENGINE-PROFILE.md`).
  - M5 `49982f0`: strict-vs-native numerical-fidelity cost, strict-tax
    attribution, bandwidth/compute analysis and document.
  - M6 `a985181`: graph=4 decode root cause, optimization roadmap, conditional
    scenarios, charts A–D and documents.
  - M7 `90e30a1`: reproduction guide, R003.G.2 handoff, report, focused tests
    and archive-integrity verification.
  - M8 `e55b427` / `ff08631`: record milestone hashes in completion metadata
    and refresh the focused-regression log after scratch cleanup.
  - Merge commit `0bbb85d`: `research/metal-performance-r003g1` merged into
    local `main` via ordinary non-fast-forward merge.
  - Final closeout metadata commit is the current `main` HEAD reported in the
    completion response (no push/tag/publication performed).
- **Merge status:** feature branch merged into local `main` via ordinary
  non-fast-forward merge after all validation gates passed.
- **Agent model/provider:** `~deepseek/deepseek-flash-latest`, provider
  `openrouter`, variant `max` (no Claude/Anthropic models, subagents or local
  advisors used). Session ID `ses_d5fca787affeD0j3Fp9pSTalQ9`.
- **Duration:** session created 2026-12-22 19:03:12 local, last recorded activity
  2026-12-23 13:15:53 local — elapsed wall span ~18.2 h including harness/server
  restart gaps and pauses; the session DB does not expose a separate active-only
  duration, so no active-only figure is invented.
- **Recorded expenditure (from local OpenCode session DB):** cost
  `$0.7185849208`; input tokens 6,956,024; output 250,012; reasoning 208,914;
  cache read 207,389,265; cache write 0. (Recorded values only; provider
  billing final may differ.)
- **Validation status:** focused regressions 9/9 pass
  (`evidence/focused-regressions.json`), archive integrity `ok=true`
  (`evidence/archive-integrity.json`), profiling invariance `all_ok=true`,
  baseline performance summary `all_ok=true`, fidelity cost `all_ok=true`.
- **Workspace/process cleanup:** disposable `build/tmp/r003g1/` scratch removed
  after evidence promotion; owned PID records verified empty
  (`tools/bench-pids.py`); one worktree; clean working tree after final commit;
  no owner services touched; historical archive checksums unchanged.

## 4. Deliverable index

- `HOST-AND-MEASUREMENT-METHODOLOGY.md` — host conditions, sustained probe,
  timing-variation methodology and caveats.
- `BASELINE-COMPARISON.md` — fresh FORTHBrain vs current llama.cpp vs archived
  baseline tables and recalc notes.
- `WHOLE-ENGINE-PROFILE.md` — instrumentation invariance, reconciliation,
  category breakdowns, timeline, g3 vs g4, 0.8B overview.
- `GRAPH4-DECODE-ROOT-CAUSE.md` — causal analysis of the graph=4 decode
  degradation (causes A–F).
- `NUMERICAL-FIDELITY-COST.md` — isolated strict-vs-native/research contrasts
  and strict-tax attribution.
- `BANDWIDTH-AND-COMPUTE-ANALYSIS.md` — practical streaming bandwidth, logical
  traffic, effective projection bandwidth and ceilings.
- `OPTIMIZATION-ROADMAP.md` — ranked candidates, projections, overlaps and
  acceptance criteria.
- `FAST-CONTRACT-PROPOSAL.md` — design-only qualification proposal for a future
  optional approximate tier.
- `R003G2-HANDOFF.md` — focused next-assignment scope and gates.
- `REPRODUCTION.md` — exact reproduction commands.
- `evidence/` — raw baseline/profile logs, JSON evidence, charts A–D
  (SVG+PNG), validation and archive-integrity outputs.
- `tools/`, `forth/`, `metal/` — archived measurement/analysis drivers and
  non-production diagnostic kernels.
