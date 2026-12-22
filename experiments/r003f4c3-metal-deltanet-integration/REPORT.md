# R003.F.4C.3 — GPU-Resident DeltaNet / Conv1D Production Integration: Report

Date: 2026-12-22. Branch: `feature/metal-deltanet-conv1d` (continued; no new
branch or worktree). Starting commit: `9447007` (R003.F.4C.2 tip); local `main`
before this assignment: `4d9b35414f345756af0f7fcc6c3ecc94815bf81b`.

Agent: DeepSeek Flash Latest (`~deepseek/deepseek-flash-latest`, provider
OpenRouter), no Claude/Anthropic models, no subagents, no local advisors.
All development stayed inside `~/dev/FORTHBrain-public`; model files were
read-only under `~/dev/localGGUF/`; no remote push/tag/release was performed.

---

## 1. Plain-language summary

R003.F.4C.3 turns the qualified strict Metal Conv1D + Gated DeltaNet kernels
into a production, Forth-controlled, opt-in **graph=3** (`rec-deltanet`) path.
With `FORTHBRAIN_METAL_GRAPH=3` (or `METAL_GRAPH=3`, CLI `/graph 3`, server
`--graph 3`), connected residual, RMSNorm, Conv1D+SiLU, L2 norm, Gated
DeltaNet, head-RMSNorm and gated-output operations remain GPU-resident inside
`gx-ctx` command buffers, with per-context persistent Conv1D history and
DeltaNet state and an explicit CPU/GPU ownership state machine. Metal graph=2
remains the default; ordinary CPU remains the non-Metal default.

The work fixed two production RMSNorm Stage-1 defects (DAZ/FTZ could certify a
1-ulp-wrong result) in both full-row and head-wise RMSNorm, fixed NaN/Inf
fidelity for the linear-attention exact fallbacks (including AArch64 `FCVT`
semantics for the binary64 decay NaN), and added a device arithmetic capability
probe gating the certified graph paths. Qualification now covers 39 RMSNorm
cases, 8 exceptional-fidelity checks, 11 DeltaNet NaN/Inf fixtures, the
28-case DeltaNet campaign, 20 state-unit checks, tap/intervention/custom-op
non-bypass tests on both models, Forth and bridge fault-injection phases, and
14 whole-model graph=3 cases per model (0.8B and 27B) with zero logit or state
differences versus graph=2/graph=0/native CPU. A real 27B CLI session and
OpenAI-compatible server demo (health, models, non-streaming, SSE streaming,
increasing multi-turn prefix reuse, edited-history full replay, mid-stream
cancellation/recovery, clean shutdown) passed with zero Q8 CPU fallbacks.

The 27B sync-wait forecast measured true: graph=3 reduces blocking waits from
**65 to 17 per forward call**. However, measured whole-model throughput is
**slower** than graph=2/CPU on the tested workloads (details in
`PROFILE-ANALYSIS.md`), so graph=3 remains explicit opt-in and graph=2 stays
the Metal default. 0.8B graph=3 is also slower due to existing F16 CPU post
fallbacks (`61` waits/forward vs `27` for graph=2). Historical R003.F.3B
`llama.cpp` numbers appear only as labelled historical context, not a
same-configuration comparison.

## 1.1 HOW TO TRY THE NEW FORTHBRAIN METAL BACKEND

All commands below were tested from `~/dev/FORTHBrain-public` on the Apple M3
Max with read-only models in `~/dev/localGGUF/`. Graph=3 is explicit opt-in;
graph=2 stays the Metal default and ordinary CPU remains the non-Metal default.
The path to `gforth-fast` can be supplied via `FORTHBRAIN_GFORTH` if not on
`PATH`.

**Interactive CLI (27B, graph=3):**

```sh
cd ~/dev/FORTHBrain-public

printf '/max-tokens 8\n/graph 3\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
make metal-chat \
  METAL_MODEL=qwen38-27b \
  METAL_GRAPH=3 \
  METAL_WORKERS=10 \
  METAL_BATCH=32 \
  METAL_CONTEXT=4096 \
  METAL_GEMM=r002 \
  METAL_ELEM=native
```

(Interactive use: omit the `printf` pipe, type `/graph 3` or pass
`METAL_GRAPH=3`; the banner prints `Effective graph: rec-deltanet` and the
stats line prints `sync_waits=`, `rec_*` coverage and `cpu_q8_fallbacks=`.
`/graph 2` or `METAL_GRAPH=2` selects graph=2; `/graph 0`/`1` select the older
reference modes.)

**OpenAI-compatible server (27B, graph=3; SillyTavern-compatible):**

```sh
cd ~/dev/FORTHBrain-public
FORTHBRAIN_GFORTH="$HOME/local/gforth-1.0.2/bin/gforth-fast" \
FORTHBRAIN_QWEN38_27B="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
FORTHBRAIN_MODELS_DIR="$HOME/dev/localGGUF/" \
tools/server/run-server.sh \
  --model qwen38-27b \
  --backend metal \
  --graph 3 \
  --host 127.0.0.1 \
  --port 18639 \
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

Choose any free loopback port (the tested demo used `18639`; the repo default
documented in `docs/sillytavern.md` is `18632`). The server banner reports
`effective graph: rec-deltanet`, weights/state reuse mode, and coverage; API
base URL is `http://127.0.0.1:18639/v1` (`/health`, `/v1/models`,
`/v1/chat/completions`, streaming supported). Wait for
`stop with SIGINT or SIGTERM`; stop with SIGINT/SIGTERM for clean shutdown.
The exact tested server demo command is recorded in
`evidence/cli-server/server-27b-graph3.json` and `CLI-SERVER-DEMO.md`.

For 0.8B, replace `qwen38-27b`/27B paths with `qwen35-0.8b`/`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`
and use 8 workers; note measured graph=3 is slower on 0.8B (see Q6/Q13).

## 2. Answers to the completion questions

**1. Does real GPU-resident DeltaNet inference work on both supported Qwen
models?** Yes, with the scope stated below. Graph=3 (`FORTHBRAIN_METAL_GRAPH=3`
/ `METAL_GRAPH=3` / CLI `/graph 3` / server `--graph 3`) runs real generation
on Qwen3.5-0.8B and Qwen3.8-27B with exact logits/state against graph=2/graph=0/
native CPU R002 across 14 qualification cases per model. On 27B the complete
connected recurrent core is GPU-resident (`rec_cpu_fallbacks=0`). On 0.8B the
incumbent F16 CPU-resident gate/beta/alpha/ssm_out pre/post boundaries remain
(`rec_cpu_fallbacks>0` in raw evidence); graph=3 still produces exact logits
but is slower and remains explicit opt-in. Graph=2 remains the Metal default;
ordinary CPU remains the non-Metal default.

**2. Is the recurrent state actually GPU-resident between tokens and
requests?** Yes for graph=3. Conv1D history and Gated DeltaNet state live in
per-context `gx-ctx` Metal buffers with explicit ownership
(`INVALID/CPU/GPU/BOTH-CLEAN`) and per-layer offsets; 27B state is
156,893,184 bytes (5,898,240 conv + 150,994,944 DeltaNet) and 0.8B is
20,201,472 bytes (1,327,104 + 18,874,368). A fresh graph=3 context uploads once
(`rec_state_uploads=1`, bytes equal to the arena) and performs zero downloads
during pure graph=3 generation (`rec_state_downloads=0`); state persists across
tokens, batched prefill, incremental continuation and server requests. CPU
execution/fallback/inspection synchronizes at real consumption boundaries;
state is never repeatedly downloaded merely to satisfy host conventions.
Fresh graph=2/CPU runs allocate and transfer zero GPU recurrent state
(`rec_arena_b=0`, `rec_state_uploads=0`); graph=3→graph=2 downloads before CPU
consumption and graph=2→graph=3 uploads once (`rec_state_uploads=1`), with
forced full replay when signatures/state contracts require it.

**3. How many CPU–GPU synchronization points were eliminated?** On 27B graph=3
reduces blocking waits from **65 to 17 per forward call**—**48 fewer
(−73.8%)**—and eliminates all 48 linear-layer CPU recurrent islands; the
remaining 17 waits are the 16 full-attention CPU boundaries plus the final
host sampling/logits boundary. The benchmark campaign verifies the exact
cadence on every run (`forward_calls = ceil(prompt_n/eff_b)+decode_steps`,
waits = forward_calls × 17 vs × 65), e.g. CLI 65-token/8-token run: 170 waits =
(3 prefill batches + 7 decode steps) × 17; server turn-2 reuse: 102 waits =
(3+3) × 17. No inspection or fallback waits are included in that cadence
(27B `rec_cpu_fallbacks=0`); taps/interventions add documented +1 splits. On
0.8B graph=3 the cadence is **61 waits/forward vs 27 for graph=2** because
F16 CPU pre/post fallback boundaries split the chain; that regression is
reported and why graph=3 stays opt-in.

**4. How fast is 27B prompt processing now?** With graph=3 on Apple M3 Max
(3 rotated sequential reps, 48 new tokens, ctx=4096, B=32, greedy, engine
internal medians), Qwen3.8-27B prefill is **24.30 tok/s** at 55t (`w3_short`),
**24.50 tok/s** at 166t (`card185`), **22.41 tok/s** at 547t (`long512`) and
**18.04 tok/s** at 1352t (`long1200`); engine TTFT medians are 2.26s, 6.78s,
24.41s and 74.94s respectively. Cold-vs-warm first-call behavior on `card185`
graph=3: cold 18.04 tok/s prefill / 4.70 decode with 126.8 ms internal load
(total 19.21s) vs warm 24.60 / 4.63 (total 16.91s); internal `fb-load` is
~126–128 ms for 27B (process `/usr/bin/time` real includes process start).

**5. How fast is 27B token generation now?** With graph=3, 47 committed
decode steps (48 generated tokens, first emitted at end of prefill):
**4.67 tok/s** (`w3_short`), **4.66 tok/s** (`card185`), **4.42 tok/s**
(`long512`), **3.89 tok/s** (`long1200`); engine total request times are
12.33s, 16.85s, 35.06s and 87.03s. Cold card185 graph=3 decode is 4.70 tok/s
vs 4.63 warm (decode unaffected by prefill warmup; total improves after
warmup).

**6. How do those measurements compare against graph=2 and native CPU?**
27B medians (prefill / decode tok/s):

| Workload | CPU R002 | Metal graph=2 (default) | Metal graph=3 | g3 total vs CPU | g3 total vs g2 |
|---|---:|---:|---:|---:|---:|
| 55t `w3_short` | 16.06 / 4.05 | 24.91 / 6.08 | 24.30 / 4.67 | −17.9% faster | +24.1% slower |
| 166t `card185` | 16.98 / 4.01 | 24.96 / 5.88 | 24.50 / 4.66 | −21.7% faster | +15.1% slower |
| 547t `long512` | 16.34 / 3.87 | 22.69 / 5.50 | 22.41 / 4.42 | −23.1% faster | +7.3% slower |
| 1352t `long1200` | 13.81 / 3.42 | 18.15 / 4.64 | 18.04 / 3.89 | −22.3% faster | +2.9% slower |

Graph=3 prompt processing is ~1.3–1.5× faster than CPU R002 and ~1–2% slower
than graph=2; graph=3 decode is ~14–16% faster than CPU R002 but ~16–23%
slower than graph=2, so total request time is ~18–23% faster than CPU but
~3–24% slower than graph=2. The cause is visible in the counters: graph=3
cuts waits 65→17/forward and command buffers by ~73.8%, but GPU execution
time rises (e.g. 27B `card185` 9,784→13,849 ms) because the GPU
Conv1D/DeltaNet kernels are more expensive than the CPU NEON island they
replace. On 0.8B graph=3 is slower than both (e.g. `card185` decode 19.59 vs
46.35 graph=2 / 74.88 CPU tok/s; total +86.3% vs graph=2) because of F16 CPU
pre/post fallback boundaries (61 vs 27 waits/forward). `PROFILE-ANALYSIS.md`
contains full tables, state/scratch/zero-copy metrics, cold/warm and
state-transfer comparisons.

**7. What is the remaining gap against the historical llama.cpp Metal
comparison?** Against the explicitly historical R003.F.3B llama.cpp Metal
baseline (not re-run; full GPU attention/DeltaNet/KV and relaxed GPU
arithmetic; different client/SSE timing class), 27B graph=3 is roughly
**5.1–11.0× slower in prefill** (24.30–18.04 vs 124.46–201.84 tok/s across
55–1352t) and **2.6–3.1× slower in decode** (4.67–3.89 vs 12.22–12.30 tok/s).
0.8B historical gaps are roughly 9–34× prefill and ~9.6–9.9× decode. This is
context only, not a same-configuration comparison: graph=3 remains a strict
hybrid with CPU full attention/KV/final logits and exact arithmetic, whereas
the historical numbers executed more on GPU with relaxed arithmetic; token
divergence was also recorded in the historical run (27B `long512` pos 21; 0.8B
`w3_short` pos 7 and `long512` pos 21).

**8. Was the recurrent head normalization fully qualified?** Yes.
`rmsnorm_head_f32_exact` was qualified against the native NEON incumbent
contract over **22 head cases** plus the 17 re-qualified full-row cases
(**39/39 passed**, 0 diffs vs native NEON, raw logs in
`evidence/rmsnorm-logs/`, per-case JSON in `evidence/rmsnorm-cases/`), covering
real 27B (`rows=48`/`1536`, `cols=128`) and 0.8B (`rows=16`/`512`) geometries,
irregular rows `1/3/17/127`, edge/subnormal/Inf/NaN, wide dynamic range,
rounding boundaries, FTZ/square-FTZ, epsilon variants and bit-identical
repeatability. The qualified head contract is the native NEON incumbent; the
portable Gforth NaN payload/sign divergence is recorded as an incumbent-side
divergence, not a relaxed GPU match.

**9. Did the RMSNorm FTZ investigation reproduce a production defect?** Yes.
On the archived production R003.F.4B full-row and R003.F.4C head kernels,
deterministic counterexamples produced a certified **1-ulp wrong result**
(archived `ftz-counterexample-{full,head}-{before,after}.log` and fixtures):
`dd_mul_f32` residuals and `t.lo*w` were flushed below `2^-126`, and the
relative-only error budget itself became subnormal. Both kernels were repaired
in this experiment's shader (`R4C3_RMS_FTZ_FLOOR=2^-112`, pass-1
`xe ∈ [88,174]`, `ve_e ≥ 48`, result `he ≥ 27`, exact Stage 2/3 fallback
otherwise) without modifying the historical archives; before/after diffs
1→0 and the 39-case campaign passes. Both production kernels also now have
the aligned `ve_e ≥ 48` gate (an earlier 40 gate in the head kernel was
tightened and re-qualified during this assignment).

**10. Are the selected numerical guards justified within their declared
domain?** Yes, within the declared and tested domain. The RMSNorm, L2 and
DeltaNet certificates pair relative error budgets with the absolute FTZ floor
`2^-112`, exponent/residual gates (`xe∈[88,174]`, `ve_e≥48`, `he≥27`), exact
double-single rounding/tie logic, and exact software-binary64 fallback for
anything outside the domain or for non-finite/subnormal/zero cases. DeltaNet
NaN/Inf fidelity uses the AArch64 `FCVT` mapping for binary64 decay NaNs
(11/11 fixtures). The startup device probe (`probe_ftz_f32`, 16 cases, 160
output words, FNV-1a hash `0x25de2457`) gates certified graph=2/3 paths and
declines them on mismatch; the signature is qualified only on Apple M3 Max and
untested Apple GPU generations must re-probe/re-qualify. The additive
accounting clarification is recorded in `NUMERICAL-QUALIFICATION.md`: the
`2,903,316` FP32 elements in the historical R4C2 campaign occupy
`11,613,264` **bytes**, not bits.

**11. What numerical comparisons passed, and what remains untested?**
Passed: 39/39 RMSNorm cases; 8/8 exceptional-fidelity checks; 11/11 DeltaNet
NaN/Inf fixtures; 28/28 R4C2 campaign rerun with 0 output/state/repeat diffs
and 0 leaks/stack failures; 14/14 whole-model graph=3 cases per model
(28 total; each compares 248,320 final logits and generated token sequence,
total 6,952,960 logits, all `diffs=0 tok_diffs=0 ngen_eq=1`, including
graph=3 vs graph=2/graph=0/native CPU, seeded, incremental, edited-history,
roundtrips and overflow recovery); complete persistent state comparison on
0.8B (conv 1,327,104 B / rec 18,874,368 B) and 27B (conv 5,898,240 B / rec
150,994,944 B) with 0 diffs and recorded digests; state-unit 20/20; tap/fault
qualification. Untested/limitations: real-model per-row RMSNorm Stage-1
acceptance is not exposed by production kernels (rejects fall back exactly to
Stage 2/3, speed only); untested Apple GPU generations; `s_k≠128` fast path is
conservative exact fallback; portable CPU NaN payload selection differs from
native NEON in RMSNorm/conv while GPU matches native NEON; image/vision/MTP
trailing tensors are not executed; context >4096 was not latency-benchmarked;
0.8B graph=3 full GPU coverage is not claimed due F16 CPU pre/post fallbacks;
real-model Stage-1 acceptance/fallback rates are not claimed as measured.

**12. Do incremental reuse, activation interventions, and replaceable
operations still work?** Yes.
- Incremental reuse: graph=3 whole-model case reuses 20 tokens and matches
  fresh replay; server growing multi-turn reports `reused=28 new=24
  replay=none`; edited assistant history forces `replay=prefix-mismatch`
  (full replay); multi-turn reuse-on vs reuse-off contrast confirms identical
  tokens, reuse-on `reused_n>0 full_replay=0`, reuse-off full replay every
  turn, and faster reuse-on prefill (details in `PROFILE-ANALYSIS.md` §6).
- Activation interventions: all 8 linear taps observe exact expected element
  counts with 0 logit diffs; 4 SET/ADD/MUL interventions change logits and
  restore bit-identically; legacy hooks are not bypassed; observation adds
  +1 split where needed and restores baseline unchanged.
- Replaceable operations: replacing `op-ssm-delta` or `op-rmsnorm` declines
  the GPU core and runs the user binding (`chains_delta=0`, custom hits
  18/48 and 397/2881, identical logits); restoring restores GPU execution and
  signature lifecycle (`before=-1 after_bind=0 after_restore=-1`).

**13. What operations still execute on CPU?** In graph=3: full-attention
paths (Q/K/V attention, RoPE, KV cache reads/writes), final output logits and
sampling, model loading/tokenization, and host-side orchestration. On 0.8B,
the incumbent F16 CPU-resident gate/beta/alpha/ssm_out pre/post projections
also remain (with explicit fallbacks); on 27B strict `bf16=auto`, BF16
projections use the existing established CPU/GPU policy (`bf16_gpu_calls`/
`bf16_cpu_calls` are reported raw), while the Q8_0 linear projections and
recurrent GPU core stay on GPU (`cpu_q8_calls=0`, `rec_cpu_fallbacks=0`).
Graph=0/1/2 remain selectable references/fallbacks.

**14. What is the recommended next assignment?** R003.F.4D as intended in the
handoff: GPU-resident full attention and KV-cache execution targeting the
remaining 16 attention CPU islands, preceded by profiling/optimizing the
graph=3 Conv1D/DeltaNet GPU kernels (the measured bottleneck—GPU execution
rises enough to outweigh the 65→17 wait reduction on the tested workloads).
Keep graph=2 as the Metal default until graph=3 wins empirically without
weakening strictness/lifecycle gates. See `R003F4D-HANDOFF.md`.

### Completion metadata

- **Starting commit:** `9447007` (R003.F.4C.2 tip); local `main` before
  assignment: `4d9b35414f345756af0f7fcc6c3ecc94815bf81b`.
- **Milestone commits:** `665b9cf` M1, `ad87d21` M2, `b75ef99` M3,
  `2cd0c79` M4, `d00aa4b` M5, `9d74e1f` head-gate alignment/evidence refresh;
  benchmark/fix `13144c7`, regression/docs `1792f2d`, final local merge
  `f85f721` (normal non-fast-forward merge of `feature/metal-deltanet-conv1d`
  into local `main`; parents `4d9b354` and `1792f2d`), final closeout metadata
  commit reported in the completion response.
- **Final branch/merge status:** all mandatory gates passed; feature branch
  merged into local `main` via normal non-fast-forward merge `f85f721`
  (`--no-ff`, no history rewrite, no push/tag/release). Integrated `main` was
  verified with bounded `make metal-build` and a real-model 0.8B graph=3 CLI
  smoke (13-token prompt, 4 generated tokens, 244 waits = 4 forward calls ×
  61, `cpu_q8_fallbacks=0`, clean unload; raw logs
  `evidence/final-main-build.log`, `evidence/final-main-smoke.log`). Working
  tree clean on `main`; single worktree; no external clones/directories.
- **Regression counts:** focused regression suite **23/23 passed** (0 failed,
  0 skipped; 38 Python unittest cases executed, 0 skipped markers), including
  R003.F.4C.1 Conv1D/DeltaNet suites, R003.F.4C.3 suite, R003.F.4B, R003.F.4A,
  Q8_0/BF16/contract/elementwise regressions, CLI lifecycle, targeted dynamic
  context, server JSON/HTTP/reuse, and portable startup. Qualification counts:
  RMSNorm 39/39, exceptional fidelity 8/8, DeltaNet NaN/Inf 11/11, R4C2
  campaign 28/28 zero diffs, whole-model graph=3 14/14 per model (28 total),
  state-unit 20/20, bridge fault phases 9/9, taps/custom/fault hooks both
  models all pass; benchmark campaign 63 main runs + 8 cold/warm runs + 6
  incremental turns. Raw details in `evidence/focused-regressions.{json,log}`
  and `evidence/verification-summary.json`.
- **Archive integrity:** **4,486** historical tracked files under
  `experiments/` (excluding the new R003.F.4C.3 directory) verified by SHA-256
  against baseline `9447007f9cf5e5b29f7e6f7df485d2b80d648091`: **0 changed,
  0 missing, 0 untracked**. See `evidence/archive-integrity.json`.
- **Cleanup/process ownership:** no assignment-owned benchmark/capture/server
  processes remain; all `tools/bench-pids.py` ownership records were verified
  and removed, and all disposable assignment scratch under
  `build/tmp/r003f4c3/` was deleted after archiving raw evidence. Shared build
  outputs (`build/libforthbrain_metal.dylib`, `build/cache/`) remain build
  products, not assignment scratch. No owner process or historical model file
  was modified; `git worktree list` shows only this repository on `main`.
- **Model identity/provider/duration/expenditure:** agent model
  **DeepSeek Flash Latest** (`~deepseek/deepseek-flash-latest`, provider
  **OpenRouter**, variant `max`), read from the OpenCode session database.
  Evaluated models (read-only GGUF): `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`
  (1,186,443,520 bytes; SHA-256
  `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`) and
  `Qwen3.8-27B-UD-Q8_K_XL.gguf` (31,457,991,680 bytes; SHA-256
  `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`, both
  verified in `evidence/model-identity.json`). Wall-clock duration from first
  session message 13:55:37 to closeout ~15:52 local ≈ **1 h 56 min**
  (6,985 s); sum of per-message active spans ≈ **1 h 33 min** (5,592 s).
  Recorded session expenditure in OpenCode session DB at closeout retrieval
  (15:52 local): **$1.1832933404 USD** (tokens: input 1,885,463; output
  321,916; reasoning 424,293; cache read 265,116,032; cache write 0). No paid
  cloud renders or external inference services were used; all benchmarks ran
  locally on the M3 Max.

## 3. Deliverables

| File | Content |
|---|---|
| `NUMERICAL-QUALIFICATION.md` | RMSNorm FTZ repair, exceptional fidelity, DeltaNet campaign, whole-model graph=3 qualification |
| `RMSNORM-FTZ-INVESTIGATION.md` | Reproduced production RMSNorm FTZ defect and repair details |
| `GRAPH3-DESIGN.md` | Graph=3 mode selection, Forth ownership, connected recurrent chain, taps, capability gate |
| `STATE-OWNERSHIP.md` | Per-context persistent state layout, ownership state machine, transition and fault validation |
| `PROGRAMMABILITY-VALIDATION.md` | State units, taps/interventions, custom-op non-bypass, signatures, fault injection |
| `CLI-SERVER-DEMO.md` | Real 27B CLI and OpenAI-compatible server graph=3 demo |
| `BENCHMARK-METHODOLOGY.md` | Hardware, engines, workloads, accounting, wait/fast-path verification, historical label |
| `PROFILE-ANALYSIS.md` | Recalculated profile analysis, sync/wait/state/scratch/zero-copy metrics, tradeoffs |
| `R003F4D-HANDOFF.md` | State delivered and recommended next work |
| `evidence/performance-chart.svg` / `.png` | Whole-model prefill/decode chart: CPU/g2/g3 + labeled historical llama.cpp; exact labels |
| `evidence/performance-summary.json` | Independently recalculated medians/min/max and checks from raw logs |
| `forth/bench-driver.fs`, `tools/run_benchmarks_r003f4c3.py`, `tools/recalc_summary.py` | Bounded benchmark harness and independent recalculation |
| `forth/incremental-driver.fs`, `tools/run_incremental_r003f4c3.py` | Multi-turn reuse on/off contrast |
| `tests/test_metal_deltanet_conv1d_r003f4c3.py` | Durable regression tests for R003.F.4C.3 |
| `tools/run_focused_regressions.py`, `tools/collect_verification_summary.py`, `tools/verify_archive_integrity.py` | Focused regression runner, counts, archive SHA-256 check |

## 4. Reproduction commands

See `BENCHMARK-METHODOLOGY.md`, `NUMERICAL-QUALIFICATION.md`,
`PROGRAMMABILITY-VALIDATION.md`, and `CLI-SERVER-DEMO.md` for per-area
commands. Core end-to-end:

```sh
# Build and shader reproducibility check
make metal-build
python3 experiments/r003f4c3-metal-deltanet-integration/tools/assemble_kernels.py --check

# Kernel/numerical qualification
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_rmsnorm_qualification.py
MTL_DEBUG_LAYER=1 G3_MODEL="$HOME/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" G3_WORKERS=8 \
  TMPDIR=build/tmp/r003f4c3 XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
  ~/local/gforth-1.0.2/bin/gforth-fast experiments/r003f4c3-metal-deltanet-integration/forth/qualify-graph3-model.fs

# Programmable/fault checks
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_fault_phases.py
MTL_DEBUG_LAYER=1 TMPDIR=build/tmp/r003f4c3 XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
  ~/local/gforth-1.0.2/bin/gforth-fast experiments/r003f4c3-metal-deltanet-integration/forth/qualify-graph3-taps-custom.fs

# CLI/server demo (27B, free port; records owned PIDs)
printf '/max-tokens 8\n/graph 3\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
  make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=3 METAL_WORKERS=10 METAL_BATCH=32 \
  METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_server_demo.py

# Benchmarks, independent recalc, chart, tests, archive check
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_benchmarks_r003f4c3.py
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_incremental_r003f4c3.py
python3 experiments/r003f4c3-metal-deltanet-integration/tools/recalc_summary.py
python3 experiments/r003f4c3-metal-deltanet-integration/tools/generate_charts.py
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_focused_regressions.py
python3 experiments/r003f4c3-metal-deltanet-integration/tools/summarize_evidence.py
python3 experiments/r003f4c3-metal-deltanet-integration/tools/collect_verification_summary.py
python3 experiments/r003f4c3-metal-deltanet-integration/tools/verify_archive_integrity.py
```
