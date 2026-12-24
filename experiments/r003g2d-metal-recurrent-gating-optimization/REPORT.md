# R003.G.2D — Strict Metal Recurrent Gating Optimization: Report

## HOW TO TRY THE FASTER FORTHBRAIN METAL BACKEND

```sh
cd ~/dev/FORTHBrain-public
make metal-build

# Verified 27B graph=4 interactive CLI (opt is the default strict selector;
# METAL_REC_KERNEL=inc selects the corrected exact reference/fallback):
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
    METAL_BF16_KERNEL=a7 \
    METAL_REC_KERNEL=opt

# Verified OpenAI-compatible server (loopback; owner services untouched):
FORTHBRAIN_QWEN38_27B="$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
FORTHBRAIN_MODELS_DIR="$HOME/dev/localGGUF/" \
FORTHBRAIN_METAL_KERNEL=q8opt \
FORTHBRAIN_METAL_BF16_KERNEL=a7 \
FORTHBRAIN_METAL_REC_KERNEL=opt \
tools/server/run-server.sh --model qwen38-27b --backend metal --graph 4 \
  --vsum optimized --port 18645 --host 127.0.0.1 --workers 10 --batch 8 \
  --context 4096 --gemm r002 --elem native --thinking off --preserve on \
  --max-tokens 12 --log-stats
```

`/stats`, the server banner, `[stats]` lines and `x_fb` report the effective
`rec_kernel` plus `rec_gate_opt_calls`, `rec_gate_host_fallbacks`,
`rec_gate_req_total`, `rec_gate_req_fallback`, `rec_gate_req_guard`,
`rec_gate_req_cert`, `rec_sig_opt_calls`, `rec_sig_req_total` and
`rec_sig_req_fallback`. Graph=2 remains the Metal default; q8opt, optimized
vsum, a7 BF16 and CPU defaults are unchanged. Evidence: `evidence/cli-server/`,
`CLI-SERVER-DEMO.md`.

## 1. Answers to the 24 completion questions

### Q1. What executes in the recurrent gating/decay/sigmoid category?

48 calls per 27B forward (18 on 0.8B) each of `ssm_sigmoid_f32_exact`
(B×n_v elements), `ssm_gate_decay_f32_exact` (B×n_v elements: gate `softplus(alpha+dtb)*a`
→ f32 `g`, then decay `exp((double)g)` → f64), and the unchanged separate
`silu_mul_f32_exact` (B×value_dim); `ssm_decay_from_g_exact` runs only for a
`GX-TAP-SSM-G` intervention. The gating kernels are one dispatch of
`ceil(count/128)` groups × 128 threads per layer, encoded into the single
graph=4 command buffer with one blocking wait per forward. Full source trace,
dimensions and call counts are in `GATING-EXECUTION-INVENTORY.md`.

### Q2. What was limiting baseline performance?

Measured, not assumed (`BASELINE-KERNEL-PROFILE.md`,
`evidence/baseline-isolated.json`): 27B `ssm_gate_decay_f32_exact` costs
**696.5 µs** (B=1) / **692.9 µs** (B=32) per layer call. Component probes
attribute **68.9 %** to `softplus` (`exp` + `+1` + `log`, ~480 µs) and
**31.1 %** to the second `exp` for decay (~233 µs); multiply/output is noise.
B=1 and B=32 have nearly identical duration despite 32× more elements, and
traffic is only 0.8–25 KiB: the limit is the serial per-thread software
Sd/SdDD binary64 transcendental chain, not bandwidth, occupancy or dispatch.
Sigmoid's fast path is ~9–20 µs, but at 27B B=32 one `1e-11`-margin fallback
thread stretched the dispatch to **230.2 µs**.

### Q3. What is the strict numerical contract?

The executed portable Forth binary64 sequence, stored bit-exactly
(`GATING-NUMERICAL-CONTRACT.md`): `x = RN64(alpha+dtb)`; `sp = x` if `x>20`,
else `fl64(log_libm(fl64(exp_libm(x)+1)))`; `g = RN32(sp*a)` then widened back
to binary64; `decay = exp_libm(g_widened)` as binary64 bits; sigmoid is
`RN32(1/RN64(exp_libm(-x)+1))`. Signed zeros, NaN payload/quieting, subnormals
(Apple GPU FTZ/DAZ means subnormal operands/results must avoid fast paths),
overflow/underflow and platform libm behavior are part of the contract.

### Q4. Were any pre-existing strict defects discovered?

Yes — two real violation classes in the archived production kernels, both
preserved as fixtures and fixed in corrected exact + optimized kernels
(`GATING-NUMERICAL-CONTRACT.md` §3):

1. **Softplus cancellation / SdDD split defect** in archived
   `ssm_gate_decay_f32_exact`. At `alpha=0x41da5919`, `dtb=0xc0b3d6d8`
   (x≈−32.922881), Gforth gives `g=0xa3c4388b` while archived GPU gives
   `0xa3c4388c`; at x≈−35.610695, Gforth gives `g=0xa736dc89`, decay
   `0x3fefffffffffffe9`, archived gives `g=0xa736dc8b`, decay
   `0x3fefffffffffff6f`. Root cause: SdDD split/multiply and near-1
   `sd_ln_exact` cancellation.
2. **Host-libm exp mismatch** in archived gate/decay and
   `ssm_decay_from_g_exact` (old `sd_exp_exact_hi` was not libm). On real 0.8B
   activations **13/5,184** archived decay words differed from Gforth; on the
   wide fixture **142 g + 12 decay words** differed. Example real 27B g
   −4.772955417633057: Gforth/libm `0x3f81510a6a7d95ad`, archived `…ae`.

The archived implementations remain as `*_archived` symbols in the merged
shader for negative controls; archived experiment sources are untouched.

### Q5. Why does host libm non-correct rounding matter?

macOS arm64 `libm` is not correctly rounded: measured **29/19,000** random
`exp` inputs and **2/12,820** `log` inputs differ by 1 binary64 ULP from exact
rounding (max errors 0.5057 / 0.5002 ULP; `evidence/numerical-bounds.json`,
seed 20261224). A fast path certified only against
mathematically correct rounding therefore cannot match the incumbent
`fexp`/`fln` bits. Consequences implemented here: decay always uses the
bit-exact port `r4d_libm_exp_bits` (extracted/verified by R003.F.4D); the gate
certificate includes explicit host-libm margins (exp ≤2 ULP, log ≤4 ULP,
measurement ≥4× below bounds); rejected gate cases use a new bit-exact port
`r2d_libm_log_bits` of the arm64 libm log main path plus the exact exp port.

### Q6. What certification method does the optimized path use?

`ssm_gate_decay_f32_opt` computes softplus/g in triple-single (~72-bit)
arithmetic with generated 64-entry exact tables (140-digit Decimal source),
a small-z `exp`/`log1p` branch, and a small-softplus exact-grid rounding
certificate (`K = RN(exp(x)·2^52)` with a 128-bit fixed-point midpoint check)
for the cancellation region. The f32 gate result is accepted only when the
TS value plus a conservative error bound lies >0.25 f32 ULP from any rounding
midpoint; all guards/midpoint rejections fall back in-kernel to the bit-exact
corrected path. Decay is never approximated (`r4d_libm_exp_bits`). Sigmoid
uses the incumbent DD path with a tightened `5e-13` relative certificate
(measured DD max error 7.353e-15, ~68× margin; `evidence/numerical-bounds.json`) and bit-exact libm-exp fallback.
Derivations and limits are in `CERTIFICATION-ANALYSIS.md`.

### Q7. Which candidates were accepted, rejected or deferred?

See `CANDIDATE-DISPOSITIONS.md`. **Accepted:** TS softplus + certified g +
bit-exact libm-exp decay (`ssm_gate_decay_f32_opt`); strengthened sigmoid
certificate (`ssm_sigmoid_f32_opt`); corrected libm-port exact kernels as
both `inc` reference/fallback and production fallback path; small-z
cancellation certificate. **Rejected:** archived Sd/SdDD kernels (two defect
classes); pure TS decay certified against correct rounding (2/480 real 27B
decay words differed from non-correctly-rounded libm); adaptive refinement for
decay (mismatch is systematic ~0.2–0.4 %, exact port is cheaper); host/CPU
fallback or extra round trips (violates one-wait); uncertified table
approximations. **Deferred/not built:** TS→DD refinement for gate,
table/series tuning; listed in `R003G2E-HANDOFF.md`.

### Q8. How fast is isolated gate/decay?

Paired A/B, identical real-activation buffers, 0 bit differences
(`PERFORMANCE-ANALYSIS.md` §1):

* 27B B=1/B=32: archived **696.5 / 692.9 µs** → corrected exact 311.4 / 309.6
  → opt **215.2 / 212.8 µs** = **3.24× / 3.26× vs archived**, **1.45× / 1.46×
  vs corrected exact**.
* 0.8B B=1/B=32: archived **700.4 / 789.6 µs** → opt **261.4 / 260.9 µs** =
  **2.68× / 3.03× vs archived** (1.16–1.20× vs corrected exact).
* `ssm_decay_from_g_exact` (tap only): 27B 234.3/230.0 → **89.9/88.3 µs**
  (2.60×), 0.8B 236.1/265.4 → **86.1/86.9 µs** (2.74×/3.05×), 0 diffs.

The dominant saving is replacing the two serial Sd/SdDD binary64 software
transcendentals with certified TS softplus and the bit-exact libm exp port.

### Q9. How fast is isolated sigmoid?

At 27B B=32: archived **230.2 µs** (one fallback straggler) → corrected exact
124.3 → opt **21.6 µs** = **10.67× vs archived / 5.76× vs corrected exact**,
removing stragglers. 0.8B B=32: corrected 121.3 → **21.5 µs** (5.64×).
At B=1 there is no straggler: corrected exact is 20.9 µs and opt 21.7 µs
(archived 8.5–8.7 µs), i.e. a ~0.6 ms/token cost for 48 layers of 27B decode,
small versus the ~23 ms/token gate/decay saving and included in the paired
whole-engine measurements. 0.8B B=32 archived 9.3 µs → opt 21.5 µs is also a
small per-layer cost offset by the gate/decay gain; 0.8B paired decode still
improves +28–37 %.

### Q10. How did fast-path acceptance and exact fallback change?

Kernel-level device counters (`KERNEL-QUALIFICATION.md` §2): real 27B 41,472
and real 0.8B 5,184 activations are **100 % fast-certified, 0 fallback**;
model shape/batch fixtures 5,696 → 100 %, 0 fallback. Adversarial
wide/boundary/special 7,434 → 93.2 % fast (502 fallback: 461 guard, 41 cert);
targeted near-FP32-midpoint 36 → 2 fast, 34 cert fallback; sigmoid wide/special
6,296 → 98.4 % fast, 98 fallback. Every fallback executes on device inside the
same kernel dispatch (no host round trip). On real whole-engine requests the
count is small but nonzero: 27B primary gate fallbacks **4/235,008**,
**6/490,752**, **24/1,368,576** (guard 0/1/0; cert 4/5/24) and sigmoid
fallbacks 11/19/44 for 55/166/547-token requests; whole-model selector run 27B
`q8_long_g4_p166` has 1 gate fallback of 382,464 elements, all other selector
cases 0.

### Q11. Is the optimized implementation strictly correct at kernel level?

**PASS** (`KERNEL-QUALIFICATION.md`, `evidence/kernel-qualification.json`):
59,822 gate elements / 119,644 words / 717,864 bytes compared against actual
Gforth binary64 reference for both opt and corrected exact → **0 g diffs, 0
decay diffs**; 6,296 sigmoid elements / 25,184 bytes → 0 diffs for opt and
exact; 5,022 `decay_from_g` elements / 40,176 bytes → 0 diffs; **7/7 negative
controls detected**; 0 canary violations; 0 repeatability failures; 64-byte
offset/canary checks pass. Archived defective kernels fail as expected on the
wide fixture (142 g + 12 decay diffs) and real 0.8B (13 decay diffs).

### Q12. Are complete logits and persistent state identical within contract?

Yes (`evidence/whole-model/whole-model-qualification.json`): **12/12 drivers
PASS on both 0.8B and 27B**. Selector drivers (13 cases/model: inc vs opt,
B=1/8/19/32, partial batch, long prompts, seeded sampling, graph=2 and
graph=4) have **0 complete-logit diffs, 0 token diffs, 0 non-finite outputs**;
persistent state diffs 0 for 0.8B conv 1,327,104 B / recurrent 18,874,368 B /
KV layer 1,048,576 B and 27B conv 5,898,240 B / recurrent 150,994,944 B / KV
layer 2,097,152 B. Graph=2 vs native CPU (6 cases/model) and archived graph=4
model (17 cases/model) pass with 0 diffs; taps/custom bindings (TAP_OBS/
TAP_INT/CUSTOM_*), faults/cancellation recovery and SET/ADD/MUL interventions
all pass their checks; clean closure reports 0 live buffers/groups and depth 0.

### Q13. Do incremental reuse, switching, taps, interventions and fault recovery still work?

Yes. Engine selector driver both models: growing context `reused=19
reason=none`; edited history `reused=0 reason=prefix-mismatch`; selector
switch invalidates cached state (`valid_after=0 reason=state-invalidated`)
and replays with 0 token diffs; taps/custom bindings are not bypassed;
SET/ADD/MUL interventions and observation restore exactly; fault/cancellation
recovery passes. Server demo (27B): turn 2 `reuse=none reused=26 new=24
replay=none`, edited assistant `prefix-mismatch reused=0 new=46`, mid-stream
cancellation `finish=cancelled`, recovery `state-invalidated`, clean SIGTERM
exit 0. The exploratory 0.8B server prefix-mismatch probe is preserved under
`evidence/failed-attempts/`; no 0.8B server reuse claim is made.

### Q14. Does graph=4 keep one blocking wait per forward and zero transfers?

Yes. Primary 27B opt `sync_waits` = **49 / 53 / 65** for 55/166/547-token
requests (= prefill chunks + 47 decode steps), identical to inc and archived
topology; `kv_uploads = kv_downloads = 0`; `copied_b = 0`;
`mapped_b = 31,458,000,896`; no host fallback (`rec_gate_host_fallbacks=0`).
The gate/sigmoid kernels add no sync or host round trip; the only extra device
memory is the 32-byte stats buffer read at quiescent request boundaries like
the BF16 counters.

### Q15. How much faster is actual 27B generation and prompt processing?

Paired same-process against the archived R003.G.2C kernel pipeline
(`g4_arch` vs `g4_recopt`, 5 alternating reps, 12 new tokens, identical
q8opt/vsum/a7): **27B 55t prefill time ratio 0.9634 (+3.74 %), decode 0.8396
(+18.63 %); 166t prefill 0.9513 (+4.31 %), decode 0.8336 (+19.82 %)**; token
agreement true in every rep; 5/30 gate fallbacks total across reps. Bounded
0.8B paired: +7.10 %/+36.85 % (55t) and +9.37 %/+28.24 % (166t) prefill/decode.
Fresh primary 27B runs were shared-host contended (~4.1 tok/s vs historical
5.32 at 55t; ranges 2.83–6.39) and are reported as raw evidence only:
inc→opt medians 20.64→21.71 / 23.21→24.28 / 24.37→23.80 prefill tok/s and
4.10→4.12 / 4.07→4.24 / 4.48→3.88 decode tok/s; long512 has no paired run and
no robust ratio claim is made. Full table and contamination disclosure:
`PERFORMANCE-ANALYSIS.md`.

### Q16. What does the modeled projection imply, and what are the remaining bottlenecks?

Conditional model (archived KPROF counts × isolated timings, not measured;
immediate R003.G.2C production baseline): recurrent gating row
1,607.8→549.4 ms decode (2.93×), affected share 18.67 % → modeled decode
total 8,609.9→7,551.5 ms = **1.140× (+14.0 %)**; prefill row 268.2→76.5 ms,
share 4.50 % → 5,962.9→5,771.1 ms = **1.033× (+3.3 %)**; cumulative vs
pre-G2C model +23.4 % decode / +14.5 % prefill. Updated card185 decode
modeled shares: Q8_0 GEMV **44.4 %**, BF16 Q/K/V **9.8 %**, DeltaNet state
update **8.4 %**, Conv1D **7.9 %**, recurrent gating **7.3 %** (was 18.7 %),
BF16 output 5.5 %, attention softmax 3.7 % (grows with context), RMSNorm
1.9 % decode / 12.9 % prefill. Top remaining decode bottlenecks are strict
Q8_0 GEMV, BF16 Q/K/V, DeltaNet state and Conv1D.

### Q17. How are graph=2, CPU default, and the inc/opt selectors affected?

Graph=2 remains the Metal default and CPU remains overall default; the
recurrent gating kernels are GPU-resident graph=3/4 path only. Graph=2 and
CPU driver cases pass with 0 diffs on both models; `q8opt`, optimized `vsum`
and `a7` BF16 selectors are untouched. `FORTHBRAIN_METAL_REC_KERNEL` /
`METAL_REC_KERNEL` = `opt` (default) or `inc` (corrected exact reference;
aliases `optimized`/`exact`). `opt` pipeline binding falls back to exact
pipelines if unavailable and increments host-fallback counters; both
selectors are reported in diagnostics and `mt-exec-id` hashes selector/opt
pipeline handles so cached incremental state invalidates on switch.

### Q18. What selector and diagnostic surfaces expose effective execution?

`/stats` CLI lines; server banner, `/health`, config, `[stats]` log lines and
`x_fb` JSON; `metal-stats`; and Forth helpers `fb-gpu-rec-kernel$`,
`fb-gpu-rec-gate-opt-calls`, `fb-gpu-rec-gate-host-fallbacks`,
`fb-last-gpu-rec-*` counters. Fields include effective `rec_kernel`, opt call
counts, host fallbacks, request element totals and device
total/fallback/guard/certificate counters (32-byte stats buffer; sigmoid at
offset 16). `PRODUCTION-INTEGRATION.md` §3 lists fields; CLI/server output is
shown in `CLI-SERVER-DEMO.md`.

### Q19. What CLI and server demonstration was verified?

27B CLI graph=4 with `METAL_REC_KERNEL=opt`: 65-token prompt, 8 generated
tokens, `/stats` shows `rec_kernel=opt`, 480 opt calls, host fallback 0,
165,888 gate request elements with 3 device fallbacks (cert, guard 0), 4
sigmoid fallbacks, `sync_waits=10`, no Q8/attention fallbacks, clean `/quit`.
27B loopback server driver all steps ok: models, non-stream (`Hello`), SSE
(`One, two, three.`, 19 events), reuse (`reused=26 new=24 replay=none`),
edited prefix-mismatch, cancellation (`finish=cancelled`), recovery
(`state-invalidated`), shutdown exit 0, no owned process remaining, every
stats line `rec_kernel=opt`. Details and raw paths in `CLI-SERVER-DEMO.md`.

### Q20. What deliverables and evidence are archived?

`experiments/r003g2d-metal-recurrent-gating-optimization/`: required docs
`REPORT.md`, `GATING-EXECUTION-INVENTORY.md`, `BASELINE-KERNEL-PROFILE.md`,
`GATING-NUMERICAL-CONTRACT.md`, `KERNEL-DESIGN.md`,
`CERTIFICATION-ANALYSIS.md`, `CANDIDATE-DISPOSITIONS.md`,
`KERNEL-QUALIFICATION.md`, `PRODUCTION-INTEGRATION.md`,
`BENCHMARK-METHODOLOGY.md`, `PERFORMANCE-ANALYSIS.md`, `CLI-SERVER-DEMO.md`,
`R003G2E-HANDOFF.md`, `REPRODUCTION.md`; `metal/` (candidate kernels, TS
tables, log data, rejected TS-decay, 7 negative controls, merged
`kernels.metal`); `forth/` (generated production modules, reference and
qualification/benchmark drivers); `tools/` (generators, assemblers, 7 driver
scripts, recalc/charts/archive-integrity runners); `evidence/` (raw JSON and
logs, captured real 27B/0.8B fixtures, qualification, whole-model 12 drivers,
isolated/baseline/primary/paired benchmarks, CLI/server demo, model SHA-256,
focused regressions, archive integrity, failed-attempts, charts A–D in both
SVG and PNG). Archive integrity checked **5,610 baseline files, 0 changed**
(plus allowed top-level production/test changes only); model identity
`Qwen3.8-27B-UD-Q8_K_XL.gguf` 31,457,991,680 B SHA-256
`af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`.

### Q21. What validation, regression and integrity checks pass?

Kernel qualification PASS (counts Q11); whole-model qualification **12/12
drivers, both models**; paired whole-engine checks all_ok on 27B and 0.8B;
focused regressions **32/32 targets, 76 tests** pass (including new
`tests/test_metal_recurrent_gating_r003g2d.py`: 6 tests, 27B opt-in skipped in
focused run and exercised in whole-model qualification) plus
`qualify-state-units.fs` 20/20; generated-source checks (`gen_tables`,
`extract_log_constants`, `assemble_kernels`, `assemble_production --check`)
pass; archive integrity 5,610/0 changed; model SHA verified. Raw failed
attempts: transient SIGKILL of one pre-existing q8 test child (passed
standalone and full rerun) and exploratory 0.8B server prefix probe are
preserved under `evidence/failed-attempts/`.

### Q22. What limitations and disclosures apply?

Shared host with owner `llama-server` caused wide absolute variance; paired
same-process ratios are the primary attribution and fresh primary 27B
throughput is lower than the historical baseline session (no matched
absolute comparison claimed). Long512 was not paired; no robust long512 ratio
claim. The updated profile is modeled, not hardware per-category counters.
Libm ports encode the tested macOS arm64 `libsystem_m.dylib` algorithms;
other platforms must re-extract (`--check`) and requalify. Sigmoid B=1 is
~13 µs slower than archived per layer (small net decode cost; disclosed Q9).
0.8B exploratory server reuse did not pass its prefix assertion and is not
claimed; 27B server and both engine drivers verify reuse. No fresh llama.cpp
run was made; no external subagent, local advisor or Claude/Anthropic model
was used.

### Q23. What is the repository, commit, cleanup and process state?

Canonical repository `~/dev/FORTHBrain-public`, single worktree, work branch
`feature/metal-recurrent-gating-optimization`, starting commit
`08f2e1348da0d486e51d9174d092ac2909ff479e` (clean `main`). Milestone commits
on the feature branch: `f283430` (M1–M5: inventory, contract, baseline
profile, design, certification, candidate kernels) and `7467e82` (M6–M10:
selector integration, qualification, benchmarks, charts, CLI/server demo,
handoff, report). Merged into local `main` with ordinary **non-fast-forward**
merge `05ed243`;
closeout commits on `main`: `479be0e` (post-merge build/smoke evidence) and the
closeout metadata commit (final hash in completion message). No push, tag,
release or publish was performed. Disposable `build/tmp/r003g2d/` scratch is
removed after evidence promotion; no assignment-owned PID records or running
processes remain; owner `llama-server` was untouched. Production files
changed: `forthbrain.fs`, `tools/cli/cli.fs`, `tools/server/api.fs`,
`Makefile`, new `tests/test_metal_recurrent_gating_r003g2d.py`; everything
else is under the experiment directory or ignored `build/` scratch. Working
tree clean after closeout (except explicitly documented ignored `build/`).

### Q24. What should R003.G.2E do next?

**R003.G.2E: strict DeltaNet state-update certified cascade** (priority 1),
with Conv1D+SiLU as bounded secondary. Rationale: DeltaNet is now the
third-largest modeled decode category (8.4 %) and 10.4 % prefill, with
R003.G.1 measuring an 18.3–23.4× strict-vs-native gap and existing exact
order/guard analysis; reuse the certified L1/L2/exact-cascade + device-counter
pattern and the bit-exact host-libm exp/log ports. Q8_0 GEMV decode is ~44.4 %
but already near streaming bandwidth; Q8 prefill (47.8 %) is compute/issue
bound. Conv1D+SiLU (~7.9 % decode / 6.1 % prefill) has the same fallback
straggler shape. Strict optimization still has meaningful upside before any
contract change; a faster contract remains a separate owner decision. Full
scope, reusable helpers, and secondary list are in `R003G2E-HANDOFF.md`.

## 2. Compact before/after table

| Measurement | Before (archived R003.G.2C) | After (R003.G.2D opt) | Change |
|---|---:|---:|---:|
| Isolated 27B gate/decay B=1 / B=32 | 696.5 / 692.9 µs | **215.2 / 212.8 µs** | **3.24× / 3.26×** |
| Isolated 27B gate/decay vs corrected exact | 311.4 / 309.6 µs | **215.2 / 212.8 µs** | 1.45× / 1.46× |
| Isolated 0.8B gate/decay B=1 / B=32 | 700.4 / 789.6 µs | **261.4 / 260.9 µs** | 2.68× / 3.03× |
| Isolated 27B sigmoid B=32 | 230.2 µs | **21.6 µs** | **10.67×** |
| Isolated 27B sigmoid B=1 | 8.7 µs | 21.7 µs | 0.40× (disclosed cost) |
| Isolated `decay_from_g` 27B B=1 / B=32 | 234.3 / 230.0 µs | **89.9 / 88.3 µs** | 2.60× |
| 27B paired graph=4 decode time ratio 55t / 166t | 1.000 | **0.8396 / 0.8336** | **+18.6 % / +19.8 %** |
| 27B paired graph=4 prefill time ratio 55t / 166t | 1.000 | **0.9634 / 0.9513** | **+3.7 % / +4.3 %** |
| 0.8B paired graph=4 decode / prefill 55t | 1.000 | **0.7309 / 0.9077** | +36.8 % / +7.1 % |
| Modeled recurrent-gating row decode / prefill | 18.67 % / 4.50 % share | **7.28 % / 1.33 % share** | 2.93× / 3.51× row |
| Modeled total speedup vs G2C model | 1.000 | **1.140× decode / 1.033× prefill** | +14.0 % / +3.3 % |
| Real whole-engine gate fallbacks (27B opt 55/166/547t) | n/a | **4 / 6 / 24** of 235k / 491k / 1,369k | device-side, 0 host |
| Blocking waits per graph=4 forward | 1 | **1** | unchanged |
| Strict kernel qualification | — | 59,822+6,296+5,022 elements, 0 diffs, 7/7 negatives | PASS |
| Whole-model qualification | — | 12/12 drivers, both models | PASS |
| Focused regressions | — | 32/32 targets, 76 tests | PASS |

Isolated numbers are paired same-buffer GPU times with 0 bit differences;
whole-model paired ratios are same-process archived-vs-opt with fixed
q8opt/vsum/a7; modeled profile is clearly labeled model-derived. Absolute
fresh primary throughput is in `PERFORMANCE-ANALYSIS.md` and is not used for
the before/after ratio claim due to documented shared-host contention.

## 3. Deliverables

See Q20 and `REPRODUCTION.md`. Raw evidence and recalculations are under
`evidence/`; charts are `chart-a-isolated-recurrent`, `chart-b-fastpath-fallback`,
`chart-c-whole-engine-before-after`, `chart-d-remaining-bottlenecks` (each PNG
and SVG).

## 4. Repository, commits, validation and session metadata

* Starting commit: `08f2e1348da0d486e51d9174d092ac2909ff479e` (clean `main`,
  single worktree).
* Milestone commits: `f283430` (M1–M5) and `7467e82` (M6–M10); merge to
  local `main`: `05ed243`; closeout commits on `main`: `479be0e` and this
  metadata commit (final hash in completion message). No push, tag, publish or
  deploy.
* Post-merge verification: `make metal-build` exit 0 and a bounded 0.8B
  graph=4 real-model CLI smoke with default selectors (`rec_kernel=opt`,
  `rec_gate_opt_calls=144`, `rec_gate_host_fallbacks=0`,
  `rec_gate_req_total=9216`, 0 gate/sigmoid request fallbacks, clean `/quit`,
  exit 0) — `evidence/post-merge-build.log`,
  `evidence/post-merge-smoke.log`.
* Archive integrity: **5,610** baseline files checked, **0 changed / 0
  missing** (`evidence/archive-integrity.json`); model identity verified
  (`evidence/model-identity.log`).
* Focused regressions: **32 targets / 76 tests, all pass**
  (`evidence/focused-regressions-g2d.json`); whole-model **12/12**;
  kernel qualification PASS.
* Cleanup: `build/tmp/r003g2d/` disposable scratch removed after promotion;
  owned PID records empty and no assignment-owned processes remain; no new
  worktree/clone/external project directory created.
* Session metadata: local OpenCode DB session
  `ses_d57d8c113ffetxTS6P35Cq5icv`; model
  `~deepseek/deepseek-flash-latest`, provider `openrouter`, variant `max`;
  `time_created` 2026-12-24 08:04:34 EST; recorded `time_updated`
  `2026-12-24 09:23:53 EST`; recorded cost `$0.73663783`
  (tokens input `2,240,361`, output
  `289,954`, reasoning `385,360`,
  cache read `171,261,713`, cache write
  `0`; provider billing may differ; recorded span ~79.3 min including benchmark waits; active-only time is not exposed).
  No Claude/Anthropic model, external subagent or local model advisor was used.
