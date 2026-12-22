# R003.F.4D — GPU-Resident Full Attention and Persistent KV Cache: Report

Date: 2026-12-22. Branch: `feature/metal-full-attention`. Starting local `main`
commit: `e0e70117f14f3425212d51e10a5e3621e3bd89e4` (R003.F.4C.3 closeout).
Agent: DeepSeek Flash Latest (`~deepseek/deepseek-flash-latest`, provider
OpenRouter), no Claude/Anthropic models, no subagents, no local advisors. All
development stayed in `~/dev/FORTHBrain-public`; model files were read-only
under `~/dev/localGGUF/`; no remote push/tag/release was performed.

---

## 1. Plain-language summary

R003.F.4D implements an opt-in **graph=4** (`attn-full`) execution mode on top
of the qualified graph=3 Metal backend. With
`FORTHBRAIN_METAL_GRAPH=4`/`attn`/`attn-full`/`full-attention`,
`METAL_GRAPH=4`, CLI `/graph 4`, or server `--graph 4`, Qwen3.8-27B executes
all 16 full-attention blocks and persistent KV-cache updates GPU-resident inside
Forth-controlled `gx-ctx` command buffers, while retaining graph=3's
GPU-resident residual/RMSNorm/Conv1D/Gated DeltaNet layers. Qwen3.5-0.8B
executes its three eligible Q8 full-attention blocks on GPU and safely runs its
three F16 Q/K full blocks on the incumbent exact CPU path (explicitly counted
as `attn_fallbacks`).

The numerical contract is strict bit-exact arithmetic with no approximate
production tier and no reduced KV precision: exact IEEE f32/binary64
add/mul/fma (with a guarded normal-domain hardware-fma fast path and exact
fallback), a bit-exact port of macOS arm64 libsystem exp, Gforth-compatible
softmax max/accumulation, native-ordered scores/V accumulation/gate, and exact
f32 K/V storage. **21 kernel fixtures (0 diffs on all strict fixtures; all three
negative controls nonzero), 34 whole-model cases (17 per model, complete
248,320-logit vectors, all `diffs=0 tok_diffs=0 ngen_eq=1`), complete KV/conv/
recurrent state comparisons (0 diffs), 58/58 state-unit checks, both-model
tap/custom/hook non-bypass tests and both-model fault/cancellation/lifecycle
tests passed.** Real 27B CLI and OpenAI-compatible server demos passed.

Graph=4 collapses 27B blocking Metal waits from **17 to 1 per forward**
(65→1 versus graph=2). On 0.8B waits drop only 61→58 because of the three F16
CPU fallback blocks. Defaults were preserved: ordinary CPU remains the
non-Metal default and graph=2 remains the Metal default; graph=4 is explicit
opt-in. Measured benchmark results and disposition are in §§4–7 and
`PROFILE-ANALYSIS.md`.

## 1.1 HOW TO TRY THE NEW FORTHBRAIN METAL BACKEND

Graph=4 is explicit opt-in; graph=2 stays the Metal default and ordinary CPU
stays the non-Metal default. Commands below were tested from
`~/dev/FORTHBrain-public` on the Apple M3 Max with read-only models in
`~/dev/localGGUF/`.

**Interactive CLI (27B, graph=4):**

```sh
cd ~/dev/FORTHBrain-public

printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
make metal-chat \
  METAL_MODEL=qwen38-27b \
  METAL_GRAPH=4 \
  METAL_WORKERS=10 \
  METAL_BATCH=32 \
  METAL_CONTEXT=4096 \
  METAL_GEMM=r002 \
  METAL_ELEM=native
```

(Interactive use: omit the pipe; type `/graph 4` or set `METAL_GRAPH=4`. The
banner prints `Effective graph: attn-full`; stats print
`graph_mode=attn-full attn_blocks=... attn_fallbacks=... kv_writes=...
kv_alloc=... kv_pop=... kv_up_bytes=... kv_down_bytes=...`,
`sync_waits=`, and `cpu_q8_fallbacks=0`.)

**OpenAI-compatible server (27B, graph=4; SillyTavern-compatible):**

```sh
cd ~/dev/FORTHBrain-public
FORTHBRAIN_GFORTH="$HOME/local/gforth-1.0.2/bin/gforth-fast" \
FORTHBRAIN_QWEN38_27B="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
FORTHBRAIN_MODELS_DIR="$HOME/dev/localGGUF/" \
tools/server/run-server.sh \
  --model qwen38-27b \
  --backend metal \
  --graph 4 \
  --host 127.0.0.1 \
  --port 18640 \
  --workers 10 \
  --batch 8 \
  --context 4096 \
  --gemm r002 \
  --elem native \
  --thinking off \
  --preserve on \
  --max-tokens 16 \
  --log-stats
```

Choose any free loopback port (the recorded demo used `18640`; default
documented port is `18632`). API base is `http://127.0.0.1:18640/v1`
(`/health`, `/v1/models`, `/v1/chat/completions`, SSE streaming supported).
Wait for the ready banner and stop with SIGINT/SIGTERM for clean shutdown.
Raw demo logs are in `evidence/cli-server/` and recorded in
`CLI-SERVER-DEMO.md`.

For 0.8B replace model/path with `qwen35-0.8b` / `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`
and workers=8; note three full blocks remain CPU fallbacks on 0.8B.

## 2. Answers to the completion questions

**1. Does real GPU-resident full-attention inference work on both supported
Qwen models?** Yes, with the stated 0.8B scope. Graph=4 executes strict exact
full attention and persistent KV updates on GPU and matches graph=3/graph=0/
native CPU R002 on **17/17 whole-model cases per model (34 total)** with
`diffs=0 max_abs=0 nonfin=0 tok_diffs=0 ngen_eq=1`. On 27B all **16/16** full
blocks per forward execute on GPU (`attn_blocks=16×forward_calls`,
`attn_fallbacks=0`). On 0.8B, 3 of 6 full-attention blocks (blocks 7, 11, 19)
execute on GPU and 3 F16 Q/K blocks (3, 15, 23) execute the strict incumbent
CPU attention fallback (`attn_blocks=3×forward_calls`, `attn_fallbacks=3×
forward_calls`); whole-model logits still match exactly. Graph=2 remains the
Metal default; ordinary CPU remains non-Metal default.

**2. Is the KV cache actually GPU-resident and persistent between tokens and
requests?** Yes for graph=4 layers. Each independent `g4-ctx` owns combined
K/V Metal buffers with per-layer offsets and layer ownership states
`INVALID/CPU/GPU/BOTH`. Pure graph=4 generation keeps KV on GPU
(`kv_uploads=0 kv_downloads=0` in measured benchmark runs) and copies only on
real CPU fallback/backend transitions. At context 4096 the KV allocation is
**100,663,296 B (96 MiB) for 0.8B** and **536,870,912 B (512 MiB) for 27B**
plus attention scratch 14,681,088 B / 39,848,960 B. The 58/58 state-unit suite
proves two independent `gx-ctx`+`g4-ctx` pairs have isolated KV and attention
outputs, poison canaries survive beyond populated length, bounded reset clears
only `len` positions, destroying one context releases exactly its 6 buffers
without touching the other, and unallocated reads/faults are rejected cleanly.
Whole-model state comparisons show `kv_diffs=0` at lengths 20 and 121 (0.8B)
and length 20 (27B) with complete conv/rec state `conv_diffs=0 rec_diffs=0`.

**3. How many CPU–GPU synchronization points were eliminated?** On 27B graph=4
uses **1 blocking wait per forward** (final logits host boundary) versus
**17 per forward** for graph=3 and **65** for graph=2 — **16 waits/forward
(−94.1%) eliminated relative to graph=3**, and 64 (−98.5%) relative to graph=2.
The benchmark/recalc checks every run against
`forward_calls = ceil(prompt_n/eff_b) + decode_steps`; examples: 55t/48new
(`w3_short`) has 2 prefill chunks + 47 decode steps = 49 forwards → 49 waits
(graph=3: 833 = 49×17); 166t (`card185`) 53 forwards → 53 waits (graph=3:
901); 547t (`long512`) 65 forwards → 65 waits (graph=3: 1105); 1352t
(`long1200`) 90 forwards → 90 waits (graph=3: 1530). On 0.8B graph=4 cadence
is **58 waits/forward** versus **61** for graph=3 because the three F16 CPU
full-attention fallbacks split the command buffer (e.g. 55t: 2842 = 49×58 vs
2989 = 49×61). Taps add documented split waits only when targeted.

**4. How fast is 27B prompt processing now?** Measured medians from the completed rotated campaign in §4 and `evidence/performance-summary.json` (under recorded host load; min/max preserved in raw logs):
With graph=4 on Apple M3 Max (medians of 3 rotated reps, ctx=4096, B=32, greedy, 2-token warmup): `w3_short` (55t): **24.75 tok/s**, TTFT 2.22 s; `card185` (166t): **21.01 tok/s**, TTFT 7.90 s; `long512` (547t): **23.80 tok/s**, TTFT 22.98 s; `long1200` (1352t): **19.77 tok/s**, TTFT 68.41 s. Raw logs: `evidence/bench-27b-metal_g4-*-r*.log`; independent medians in `evidence/performance-summary.json` and `PROFILE-ANALYSIS.md`.

**5. How fast is 27B token generation now?** Measured medians from the completed rotated campaign in §4 and `evidence/performance-summary.json`:
With graph=4 on Apple M3 Max (47 committed decode steps, 48 generated tokens, first emitted at end of prefill): `w3_short`: **4.47 tok/s**, total 12.76 s; `card185`: **2.83 tok/s**, total 24.52 s; `long512`: **2.99 tok/s**, total 38.68 s; `long1200`: **1.65 tok/s**, total 96.93 s. Decode is dominated by per-token linear/recurrent/attention GPU work plus the single final host sync per token; see `PROFILE-ANALYSIS.md` §2.

**6. How do those measurements compare against graph=3, CPU R002 and the
historical llama.cpp context?** The measured table (medians of 3 rotated
reps, 48 new tokens, ctx=4096, B=32, greedy) is in §4 below and generated in
`PROFILE-ANALYSIS.md`. Graph=4's synchronization win does not automatically
mean lower total latency: strict exact attention/softmax/gate GPU execution
costs more than graph=3's CPU full-attention islands on some workloads, and
0.8B retains F16 CPU fallbacks. The measured medians and disposition are
therefore reported honestly rather than forcing a default change.

| Model | Workload | CPU prefill/decode tok/s | graph=3 prefill/decode tok/s | graph=4 prefill/decode tok/s | graph=3 total ms | graph=4 total ms | graph=4 vs g3 total | graph=4 vs CPU total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 27B | w3_short | 18.16 / 3.52 | 24.41 / 4.81 | 24.75 / 4.47 | 12010.1 | 12759.6 | +6.2% | -22.1% |
| 27B | card185 | 6.88 / 2.17 | 20.67 / 3.51 | 21.01 / 2.83 | 21296.0 | 24520.0 | +15.1% | -46.4% |
| 27B | long512 | 9.07 / 2.94 | 20.65 / 3.87 | 23.80 / 2.99 | 37151.8 | 38680.9 | +4.1% | -50.6% |
| 27B | long1200 | 8.39 / 3.39 | 15.83 / 2.98 | 19.77 / 1.65 | 101168.8 | 96929.8 | -4.2% | -44.6% |
| 0.8B | w3_short | 245.13 / 61.55 | 175.27 / 15.09 | 174.80 / 14.09 | 3424.3 | 3653.1 | +6.7% | +272.3% |
| 0.8B | card185 | 222.57 / 63.42 | 171.38 / 14.84 | 160.01 / 12.71 | 4138.8 | 4808.8 | +16.2% | +223.4% |
| 0.8B | long512 | 192.66 / 55.94 | 162.56 / 17.20 | 187.03 / 10.05 | 6585.7 | 7601.1 | +15.4% | +106.6% |

**7. What is the remaining gap against historical llama.cpp Metal?** Against
the explicitly historical R003.F.3B llama.cpp Metal baseline (not re-run here;
different engine with relaxed GPU arithmetic and client/SSE timing class),
27B graph=4 is roughly **5.0–10.0× slower in prefill** and **2.75–7.41× slower
in decode**; 0.8B graph=4 is roughly **10.3–32.0× slower in prefill** and
**13.4–18.7× slower in decode**. The historical numbers are preserved and
SHA-256/cross-check verified in `evidence/performance-summary.json` and
`PROFILE-ANALYSIS.md` §9; they remain context only and are not mixed into
FORTHBrain same-configuration claims. Historical token divergence remains as
recorded (27B `long512` pos 21; 0.8B `w3_short` pos 7, `long512` pos 21).

**8. Was the attention/KV numerical contract fully qualified?** Yes.
Kernel qualification (`tools/run_kernel_qualification.py`,
`evidence/kernel-qualification.json`, raw logs under `evidence/kernel-logs/`)
passes all strict fixtures with 0 diffs: f32-fma 20,000; f32-add 12,000;
f32-mul 12,000; b64-badd 8,000; b64-bmul 8,000; b64-bfma 12,000; exp 5,000;
gate 5,000 vs native; scores 136 (0.8B B1) and 3,840 (27B B4 partial) vs
native; softmax finite 1,184 and exceptional 300 vs Gforth; RMSNorm-head 2,048
+ 95 vs native; RoPE 8,192 + 2,048; vsum 8,192 + 12,288 vs native. Three
negative controls are nonzero exactly as required: unguarded hardware fma
2,548/20,000, archived exp helper 7/5,000, naive f32 softmax accumulation
70/384. The C reference was not allowed to override actual ARM/Gforth NaN
semantics; native dylib and Gforth references were used. Complete details are
in `ATTENTION-NUMERICAL-CONTRACT.md`.

**9. Is the hardware-fma fast path safe and exact?** Yes within its guard:
`r4d_f32_fma_bits` uses hardware `fma()` only when all three operands and the
result are finite normal binary32 (exponent 1..254), and otherwise runs the
exact integer path (subnormal/zero/Inf/NaN/signed-zero boundaries). The full
f32-fma fixture has 0/20,000 diffs; the unguarded hardware negative control has
2,548 diffs showing why the guard is required; the normal-domain subset has 0
hardware-vs-exact diffs (archived in `f32-fma-normal-domain` of
`kernel-qualification.json`). No approximate production tier or reduced KV
precision exists.

**10. Are persistent KV ownership, resets, faults and lifecycle validated?**
Yes. `forth/qualify-graph4-state-units.fs` passes **58/58** checks (two
independent contexts, layer offsets, poison canaries, synthetic attention,
bounded reset isolation, destroy isolation, allocation-fault cleanup, zero
leaked buffers/groups/stack). `forth/qualify-graph4-faults.fs` passes both
models: download fault caught and recovery `diffs=0`; upload fault caught on
both (`0.8B` via model incremental path; `27B` via direct owned-layer upload,
since 27B incremental with CPU-owned KV safely falls back to CPU while a prior
linear group is open) and unfaulted retry `UPLOAD_OK caught=0
upload_attempts=1`; mid-attention fault caught with recovery `diffs=0`; decode
cancellation (`ngen=2`) and prefill progress-callback cancellation both
recover `diffs=0`; KV allocation fault on reload caught with recovery
`diffs=0`; open-group unload leaves `live_bufs=0 live_grps=0 depth=0
fdepth=0`.

**11. What numerical comparisons passed, and what remains untested?** Passed:
21 kernel probes (18 strict fixtures 0 diffs; 3 negative controls nonzero),
34 whole-model cases (17 per model; 248,320 logits each; 34×248,320 =
8,442,880 compared f32 logits, all zero diffs, zero nonfinite, identical token
sequences); complete persistent KV/conv/rec state comparison zero diffs on
both models; 58/58 state units; tap/custom/fault/lifecycle both models; CLI and
server demos. Untested/limits: arithmetic probe and kernels certified only on
this Apple M3 Max (untested Apple GPU generations must re-probe/re-qualify);
0.8B F16 full blocks execute strict CPU fallback (not GPU-covered); graph=4
contexts >4096 and long-context >1352 tokens were not latency-benchmarked;
image/vision/MTP trailing tensors are not executed; no fresh llama.cpp
comparison was run; peak RSS is observed process RSS, not device memory.

**12. Do incremental reuse, activation interventions and replaceable
operations still work?** Yes. Whole-model cases verify greedy/seeded,
incremental reuse (`reused=20`), edited-history full replay, repeated prompt
and unrelated conversation isolation, graph 4→3→2→1→0→4 roundtrip, native
CPU↔Metal backend roundtrip, incremental 4→3 and 3→4 replay, and context
overflow recovery — all `diffs=0 tok_diffs=0 ngen_eq=1`. Full-attention tap
16 (`ATTN-GATED`) observation leaves logits exact (`0` diffs; 2048/6144
elements on 0.8B/27B; +3/+16 split waits), SET intervention changes logits
(248,320 / 248,319) and clearing restores baseline exactly (`restore_diffs=0`).
Custom wrappers for `op-attn-cached`, `op-sigmoid-mul`, `op-rmsnorm` and legacy
`q35-attn-gate-hook` are never bypassed: wrappers run (hits 0.8B: 6/6/397/6;
27B: 16/16/2881/16) with `logit_diffs=0`, and signature lifecycle transitions
`before=-1 → after_bind=0 → after_restore=-1`. Incremental server multi-turn
reuse and edited-history replay confirmed in `CLI-SERVER-DEMO.md`; graph=4
reuse-on/off contrast is archived in `evidence/incremental-27b-graph4*.json`
and discussed in `PROFILE-ANALYSIS.md` §6.

**13. What still executes on CPU?** On 27B graph=4: model loading/tokenization,
host orchestration/sampling/final logits boundary, and any explicit CPU
fallback when bindings/hooks/eligibility fail; all 16 full-attention blocks and
graph=3 recurrent layers are GPU-resident (`attn_fallbacks=0`,
`rec_cpu_fallbacks=0`, `cpu_q8_calls=0`). On 0.8B the three F16 Q/K
full-attention blocks remain CPU fallback as above; eligible full blocks and
graph=3 recurrent core execute on GPU. Graph=0/1/2 remain selectable
reference/fallback modes; CPU backend remains available and default outside
Metal configuration.

**14. What is the recommended next assignment?** R003.F.4G handoff: optimize
strict attention kernels (score/Vsum chains, exact exp/softmax, fused stages)
and graph=3 recurrent GPU cost; optionally add a qualified exact F16 full-block
path for 0.8B GPU coverage; keep graph=2 as Metal default until an exact
graph=4 path demonstrates a clear measured win without weakening correctness,
lifecycle or programmability gates. See `R003G-HANDOFF.md`.

### Completion metadata

- **Starting commit:** `e0e70117f14f3425212d51e10a5e3621e3bd89e4` (R003.F.4C.3
  closeout on local `main`).
- **Milestone commits:** `b15dd23` (M1 inventory/dependency graph), `6af66c6`
  (strict kernels, persistent KV context, graph=4 hooks and interface parsing),
  `894685d` (kernel NaN semantics/qualification and whole-model logs),
  `53121f6` (58-check persistent KV state units), `9a95734` (final
  qualification, CLI/server demos, benchmarks, charts, tests and docs);
  feature branch merged into local `main` by normal non-fast-forward merge
  **`f90eb35`**. The final closeout metadata commit adding this section and the
  post-merge smoke logs is the current `main` HEAD reported in the completion
  response.
- **Final branch/merge status:** all mandatory gates passed; feature branch
  merged into local `main` via normal `--no-ff` merge `f90eb35` (no history
  rewrite, no push/tag/release). Integrated `main` was verified with bounded
  `make metal-build` and a real-model 0.8B graph=4 CLI smoke (13-token prompt,
  4 generated tokens, prefill 0.23 s, decode 0.16 s/18.97 tok/s, 232 waits =
  4 forwards × 58, attn_blocks=12, attn_fallbacks=11 first-forward fallback
  count, kv_writes=48, kv_alloc=6291456 B, kv_pop=65536 B,
  cpu_q8_fallbacks=0, clean unload; raw logs
  `evidence/final-main-build.log`, `evidence/final-main-smoke.log`). Working
  tree clean on `main`; single worktree; no external clones/directories.
- **Regression counts:** focused regression runner **15/15 suites passed** (0
  failed, 0 skipped; **42 Python unittest cases executed**, 0 skipped),
  including R003.F.4D suite (8/8 tests), R003.F.4C.3 suite, R003.F.4A/B,
  contract/elementwise regressions, CLI lifecycle and server JSON/HTTP/reuse,
  and portable startup. Qualification counts: kernel probes 21 kernel fixtures
  (18 strict fixtures, 120,323 elements, 0 diffs; 3 negative controls nonzero)
  plus normal-domain fast-path check 15,189 cases 0 diffs; whole-model graph=4
  **17/17 cases on 0.8B and 17/17 on 27B** (34 total; 248,320 logits each;
  8,442,880 compared f32 words, all `diffs=0 tok_diffs=0 ngen_eq=1`), complete
  KV/conv/rec state comparisons 0 diffs on both; state units 58/58; taps/custom
  and fault/cancellation/lifecycle scripts pass both models; memory
  characterization 4/4 runs `all_ok=true`; benchmark campaign 27 runs (0.8B) +
  36 runs (27B) all `ok=true` with independent recalc `all_ok=true`; multi-turn
  reuse contrast all checks pass; CLI 27B session and 7-request server demo
  pass with zero Q8 fallbacks. Raw details in
  `evidence/focused-regressions.{json,log}`,
  `evidence/verification-summary.json`, `evidence/performance-summary.json`,
  and `evidence/cli-server/server-27b-graph4.json`.
- **Archive integrity:** **4,774** historical tracked files under `experiments/`
  (excluding the new R003.F.4D directory) verified by SHA-256 against baseline
  `e0e70117f14f3425212d51e10a5e3621e3bd89e4`: **0 changed, 0 missing, 0
  untracked historical**. Top-level production hook changes are strictly the
  additive files `forthbrain.fs`, `src/batch-config.fs`, `src/qwen35-block.fs`,
  `src/qwen35-model.fs`, `tools/cli/cli.fs`, `tools/server/api.fs`. See
  `evidence/archive-integrity.json`.
- **Cleanup/process ownership:** no assignment-owned benchmark/capture/server
  processes remain; all `tools/bench-pids.py` ownership records were verified
  (`verify_no_owned=True`) and removed; disposable assignment scratch under
  `build/tmp/r003f4d/` was deleted after archiving raw evidence. Shared build
  products (`build/libforthbrain_metal.dylib`, `build/cache/`) remain build
  outputs, not assignment scratch. No owner process or historical model file was
  modified; `git worktree list` shows only this repository on `main`.
- **Model identity/provider/duration/expenditure:** agent model **DeepSeek
  Flash Latest** (`~deepseek/deepseek-flash-latest`, provider **OpenRouter**,
  variant `max`), read from the OpenCode session database. Evaluated models
  (read-only GGUF): `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (1,186,443,520 bytes; SHA-256
  `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`) and
  `Qwen3.8-27B-UD-Q8_K_XL.gguf` (31,457,991,680 bytes; SHA-256
  `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`), confirmed
  by the M1 GGUF inventory and runtime memory/whole-model logs. Wall-clock
  duration from first session message 16:11:10 to closeout ~18:47 local
  ≈ **2 h 36 min** (~9,360 s). Recorded session expenditure in the OpenCode
  session DB at closeout retrieval (18:44 local): **$2.2840349692 USD** (tokens:
  input 3,051,732; output 341,784; reasoning 518,889; cache read 292,075,008;
  cache write 0). No paid cloud renders or external inference services were
  used; all benchmarks ran locally on the M3 Max.

## 3. Deliverables

| File | Content |
|---|---|
| `ATTENTION-INVENTORY.md` | Verified 0.8B/27B attention geometry, tensor types, CPU full-attention path inventory |
| `DEPENDENCY-GRAPH.md` | Graph=3 baseline dependency graph and target graph=4 GPU-resident attention/KV flow |
| `ATTENTION-NUMERICAL-CONTRACT.md` | Exact arithmetic contracts, kernel qualification table, negative controls, whole-model qualification |
| `KERNEL-DESIGN.md` | Strict attention kernel source/layout/dispatch design and Forth ownership |
| `CANDIDATE-DISPOSITIONS.md` | Accepted/rejected candidates and dispositions |
| `KV-STATE-OWNERSHIP.md` | Per-context KV layout/ownership state machine/reset/invalidation/transitions/multi-context evidence |
| `MEMORY-CHARACTERIZATION.md` | Measured RSS, mapped/copied weights, KV/scratch/rec/arena byte accounting and scopes |
| `GRAPH4-DESIGN.md` | Graph=4 selection, hooks, eligibility, per-forward flow, taps, transitions, diagnostics |
| `PROGRAMMABILITY-VALIDATION.md` | State units, tap/intervention, custom-op non-bypass, fault/cancellation/lifecycle evidence |
| `CLI-SERVER-DEMO.md` | Real 27B CLI and OpenAI-compatible server graph=4 demo |
| `BENCHMARK-METHODOLOGY.md` | Hardware, engines, workloads, accounting, warmup/first-use, wait/fastpath checks, historical label |
| `PROFILE-ANALYSIS.md` | Recalculated medians, GPU execution/wait, KV/state/memory profile, reuse contrast, attention scaling, historical context |
| `R003G-HANDOFF.md` | Delivered state and recommended next work |
| `evidence/performance-chart.{svg,png}` | CPU R002 vs graph=3 vs graph=4 vs labelled historical llama.cpp performance chart |
| `evidence/sync-history-chart.{svg,png}` | Blocking synchronization history progression chart |
| `evidence/performance-summary.json` | Independently recalculated performance medians/checks |
| `evidence/memory-characterization.json` | Independent memory accounting summary |
| `evidence/verification-summary.json` | Consolidated verification counts |
| `forth/*.fs`, `tools/*.py` | Production module, strict kernels, qualification drivers, benchmark/recalc/chart/memory/server/integrity tools |
| `tests/test_metal_full_attention_r003f4d.py` | Durable regression suite for graph=4 |

## 4. Measured whole-model performance summary

### Qwen3.8-27B

| Workload | Prompt | CPU prefill/decode tok/s | g3 prefill/decode tok/s | g4 prefill/decode tok/s | g3 waits/fwd | g4 waits/fwd | g3 total ms | g4 total ms | g4 vs g3 total | g4 vs CPU total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w3_short | 55 | 18.16 / 3.52 | 24.41 / 4.81 | 24.75 / 4.47 | 17.00 | 1.00 | 12010.1 | 12759.6 | +6.2% | -22.1% |
| card185 | 166 | 6.88 / 2.17 | 20.67 / 3.51 | 21.01 / 2.83 | 17.00 | 1.00 | 21296.0 | 24520.0 | +15.1% | -46.4% |
| long512 | 547 | 9.07 / 2.94 | 20.65 / 3.87 | 23.80 / 2.99 | 17.00 | 1.00 | 37151.8 | 38680.9 | +4.1% | -50.6% |
| long1200 | 1352 | 8.39 / 3.39 | 15.83 / 2.98 | 19.77 / 1.65 | 17.00 | 1.00 | 101168.8 | 96929.8 | -4.2% | -44.6% |

### Qwen3.5-0.8B

| Workload | Prompt | CPU prefill/decode tok/s | g3 prefill/decode tok/s | g4 prefill/decode tok/s | g3 waits/fwd | g4 waits/fwd | g3 total ms | g4 total ms | g4 vs g3 total | g4 vs CPU total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w3_short | 55 | 245.13 / 61.55 | 175.27 / 15.09 | 174.80 / 14.09 | 61.00 | 58.00 | 3424.3 | 3653.1 | +6.7% | +272.3% |
| card185 | 166 | 222.57 / 63.42 | 171.38 / 14.84 | 160.01 / 12.71 | 61.00 | 58.00 | 4138.8 | 4808.8 | +16.2% | +223.4% |
| long512 | 547 | 192.66 / 55.94 | 162.56 / 17.20 | 187.03 / 10.05 | 61.00 | 58.00 | 6585.7 | 7601.1 | +15.4% | +106.6% |

Multi-turn reuse contrast (27B graph=4): checks all pass = True; T2 prefill speedup 11.155× (total 6.880×); T3 prefill speedup 11.901× (total 2.686×). Raw logs `evidence/incremental-27b-graph4-reuse-{on,off}.log`.


## 5. Reproduction commands

```sh
# Shader source/merge check
make metal-build
python3 experiments/r003f4d-metal-full-attention/tools/assemble_kernels.py --check

# Kernel qualification
python3 experiments/r003f4d-metal-full-attention/tools/run_kernel_qualification.py

# State/taps/fault/model qualification
TMPDIR=build/tmp/r003f4d XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
  ~/local/gforth-1.0.2/bin/gforth-fast experiments/r003f4d-metal-full-attention/forth/qualify-graph4-state-units.fs
G4_MODEL="$HOME/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" G4_WORKERS=8 \
  TMPDIR=build/tmp/r003f4d XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
  ~/local/gforth-1.0.2/bin/gforth-fast experiments/r003f4d-metal-full-attention/forth/qualify-graph4-taps-custom.fs
# (and faults-{08b,27b}, whole-model-{08b,27b})

# CLI/server demo
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
  make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=4 METAL_WORKERS=10 METAL_BATCH=32 \
  METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native
python3 experiments/r003f4d-metal-full-attention/tools/run_server_demo.py

# Benchmarks, independent recalculation, charts, regressions, archive check
python3 experiments/r003f4d-metal-full-attention/tools/run_benchmarks_r003f4d.py --models 08b 27b
python3 experiments/r003f4d-metal-full-attention/tools/run_incremental_r003f4d.py
python3 experiments/r003f4d-metal-full-attention/tools/recalc_summary.py
python3 experiments/r003f4d-metal-full-attention/tools/render_profile_analysis.py
python3 experiments/r003f4d-metal-full-attention/tools/generate_charts.py
python3 experiments/r003f4d-metal-full-attention/tools/run_focused_regressions.py
python3 experiments/r003f4d-metal-full-attention/tools/summarize_evidence.py
python3 experiments/r003f4d-metal-full-attention/tools/verify_archive_integrity.py
```
