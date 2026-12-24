# R003.G.2C Handoff — Next Optimization After Strict Q8_0 Projections

R003.G.2B optimized strict Q8_0 decode GEMV (`s32_r1_u16`, 16-block unroll)
and restricted 27B B=32 large-shape prefill GEMM (`t8_r4_b8`) behind the
explicit `q8opt` Metal Q8 selector, qualified both kernels strictly, preserved
the incumbent `opt` selector and fallback, validated both models bit-for-bit,
and measured isolated + whole-engine performance. Graph=2 remains the Metal
default; ordinary CPU execution defaults are unchanged. No push/tag/release was
performed.

## 1. State to inherit

- Repository: `~/dev/FORTHBrain-public` (single canonical worktree; no
  additional worktrees/clones created). Starting commit `b62c182` on `main`;
  work branch `feature/metal-q8-projection-optimization` merged into local
  `main` with an ordinary non-fast-forward merge after gates passed. Final
  commit and merge metadata are in `REPORT.md`.
- New production sources (additive; prior archives byte-for-byte unchanged):
  - `experiments/r003g2b-metal-q8-projection-optimization/metal/r003g2b-q8-kernels.metal`
    (accepted `q8_0_projection_fused2_s32_r1_u16` + archived research
    candidates; rejected candidates have no production pipelines);
  - merged shader `metal/kernels.metal` = archived R003.G.2A shader + new
    kernels (`tools/assemble_kernels.py --check`);
  - generated backend `forth/metal-backend-q8opt.fs` and graph=4 module
    `forth/metal-full-attention-q8opt.fs` (`tools/assemble_production.py --check`);
  - `forthbrain.fs` loads generated modules and exposes
    `fb-gpu-q8-decode$`, `fb-gpu-q8-gemm$`, `fb-gpu-q8-*-calls`,
    `fb-gpu-q8-fallbacks`;
  - CLI `/stats` and server banner/log-stats/health/x_fb print effective Q8
    decode/gemm strings + call/fallback counters;
  - selector `FORTHBRAIN_METAL_KERNEL=q8opt` (aliases `q8_opt`, `q8proj`; Forth
    `metal-use-q8opt`). `opt` selects the incumbent R003.F.2 dispatch; `opt_f1`,
    `b1`, `b4`, `simd_exp`, `sgmm_exp` remain accepted. Default Metal Q8
    selector is `q8opt` after gates; graph=2 default unchanged. Root Makefile
    `METAL_KERNEL` default forwards `q8opt` for `make metal-chat`
    (`METAL_KERNEL=opt` selects incumbent).
- New durable tests/evidence:
  - `tests/test_metal_q8_projection_r003g2b.py`,
    `forth/qualify-q8opt-units.fs`,
    `tools/run_kernel_qualification.py` (320 kernel-case checks, 6 negatives),
    `tools/run_whole_model_qualification.py` + `forth/qualify-q8-*.fs` (12
    whole-model drivers), `tools/run_focused_regressions_g2b.py`,
    `tools/verify_archive_integrity.py`.
  - All raw benchmark/profile/qualification logs and structured JSON are under
    `experiments/r003g2b-metal-q8-projection-optimization/evidence/`.
- Exact selector-switch rule: `mt-kernel-id` and new pipeline handles are
  hashed into `mt-exec-id` (and graph4 folds it plus vsum selector). Switching
  `opt ↔ q8opt` invalidates cached state and forces full replay even though the
  arithmetic contract is identical (validated by `selectors-08b/27b`).
- Missing optimized pipelines (`mt-pipeline-opt-mv16=0` /
  `mt-pipeline-opt-mm8=0`) fall back to `s32_r1` / `r4_b4` and increment
  `mt-q8opt-fallbacks`; `q8opt` never changes 0.8B prefill or tiny-M policy.

## 2. Measured facts to preserve/beat

- **Numerical contract preserved exactly:** projection qualification
  **320/320 kernel checks 0 bit diffs vs Metal b1**, 0 finite-pattern diffs vs
  native CPU fused2 (odd-M CPU reference padded to even M with zero row),
  24/24 independent Python binary32 FMA reference exact, 8/8 canary/offset/
  repeat exact, all 6 negative controls detected (incl. int16 sub-dot overflow).
  Whole-model qualification **12/12 drivers PASS** on 0.8B & 27B: complete
  248,320-logit/token equality, persistent conv/recurrent/KV state 0 diffs,
  graph=2/4, partial batches, incremental/edited isolation, selector switch
  invalidation, seeded/greedy, taps/SET-ADD-MUL, custom bindings, faults/
  cancellation. 27B model identity verified.
- **Isolated decode GEMV (27B B=1, real GGUF tensors, paired group, fast shared
  host state):** weighted 448 calls **309.6 → 322.1 GB/s logical (+4.05%)**,
  79.55 → 76.45 ms/token; large shapes **312–328 GB/s** (ffn_up/gate/down
  ~328/328/324 GB/s; qkv 325; ssm_out/attn_output 315); tiny M=48 38 GB/s
  (latency-limited, +14%). 0.8B B=1 weighted **229.5 → 234.3 GB/s (+2.1%)**.
  Reproduced baseline slow-state weighted was 212.1 GB/s (matches prior 211
  GB/s figure; not an intrinsic ceiling — fast-state incumbent is 309.6).
  Contextual same-host streaming read was 368.3 GB/s (R003.G.1 historical
  378.9), not a projection guarantee.
- **Isolated B=32 prefill GEMM (27B):** gated `r4_b8` improves dominant large
  shapes: qkv 1306.7→1231.5 µs (+6.3%), ffn_up 2188.5→2052.2 (+6.6%),
  ffn_down 2294.9→2194.3 (+4.7%), ssm_out 816.3→783.8 (+4.0%); tiny M=48
  unchanged by policy. B=2..19 and all 0.8B B=32 shapes keep incumbent kernels
  (measured 0.995–1.010× unchanged; broad `r4_b8` regressed 0.59–0.92× there).
- **Profile bottleneck breakdown (27B graph=4 card185, new q8opt+optimized vsum
  modeled from fast isolated timings × KPROF counts):** Q8 projections
  **3593 ms total (38.6% modeled**, projection_q8 36.0% + recurrent ssm_out
  2.6%; old model 3735 ms = 39.5% modeled, **−3.8% Q8 time / −141.8 ms**),
  recurrent gating 17.2%, BF16 Q/K/V 15.6%, DeltaNet state update 6.8%,
  Conv1D+commit 6.4%, BF16 output 4.4%, attention softmax 3.0%, RMSNorm 1.3%;
  optimized vsum ≈ 91 ms modeled ≈ 1% (previously 27.9% of long-context
  decode). New profile host session was contended: measured decode GPU active
  13,152 ms vs modeled 9,321 ms; profile subtraction valid (ratio 1.028);
  absolute profile times from shared host are not comparable across sessions
  — shares/relative deltas + same-session whole-engine table govern.
- **Whole-engine 27B/0.8B (graph=2 and graph=4 incumbent vs q8opt, graph4 with
  optimized vsum, 48 new tokens/47 steps, rotated reps):** see
  `evidence/whole-engine-bench.json`, `PERFORMANCE-ANALYSIS.md`,
  `BENCHMARK-METHODOLOGY.md`; shared-host contention caused wide absolute
  variation, contaminated runs are preserved and discussed (no outlier
  deletion). Isolated kernel gains are exact and reproducible; graph2 rotated
  medians improved decode +1.5–4.6% and prefill +1.7–4.6% across all workloads.
  The focused same-process adjacent-pair 5-rep check
  (`evidence/paired-whole-engine/`) showed all four graph/config pairs improving
  (decode time ratios 0.969–0.984 → +1.62% to +3.24% throughput; E2E ratios
  0.979–0.983; GPU-active ratios 0.983–0.986), matching the ~+1.5% conditional
  Amdahl expectation and supporting the promotion gate.

## 3. Next priority: strict BF16 Q/K/V projection optimization (R003.G.2C)

After Q8_0, the largest remaining measured/modeled decode categories are
recurrent gating (17.2%) and **BF16 Q/K/V projections (15.6% decode;
20–23% of prefill GPU active)**. BF16 Q/K/V has the strongest next-case:
- 27B decode BF16 Q/K/V isolated effective logical weight bandwidth was
  measured in R003.G.1 as only **~91 GB/s** (Q 111 GB/s, K/V ~13–14 GB/s)
  versus streaming 368 GB/s — a large gap, plus BF16 output ~4.4% decode;
- prefill BF16 Q/K/V is 20–23% of prefill GPU active (R003.G.1), while
  BF16 decode is ~15% and is strict-certified via existing EFT / DD
  primitives (`TIER-FUSED2`, certified a6/a6b4; research DD/FP32 fast paths
  are unqualified and must not be adopted without strict gates);
- Q8 is now ~322 GB/s weighted on decode (only ~12–14% below the contextual
  streaming read) with strict accumulator/order constraints, so incremental
  Q8 headroom is smaller; switching Q8 prefill `r4_b8` already captured the
  restricted large-shape win without regressing other domains.
Secondary recommendation after BF16: strict recurrent gating/DeltaNet
(exact sigmoid/gate/decay) at 17.2% decode (less prefill), then softmax/
attention at long context (~7–8% modeled at 547t). Do not start these in
R003.G.2B.

## 4. Acceptance gates to preserve for R003.G.2C

- Keep archive files byte-for-byte unchanged; additive new experiment dir.
- Preserve `q8opt` and `opt` selectors/fallback, graph=2 default, single wait/
  forward graph4, zero KV upload/download, zero fallback counters on 27B.
- Re-run strict projection qualification (native CPU + incumbent Metal +
  independent reference + negative controls) and whole-model complete-logit/
  state/selector-switch/taps-custom-faults drivers on both models.
- Report isolated logical bandwidth vs streaming separately from physical
  traffic; report rotated whole-engine reps with host conditions and
  contamination disclosures; verify llama.cpp context figures from archived
  raw logs; do not claim cross-engine bitwise equality.
- Clean workspace/process/merge discipline per AGENTS.md; no push/tag/release.

## 5. Reproduction quick start

```sh
export TMPDIR="$PWD/build/tmp/r003g2b"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_LIBDIR="$PWD/build"
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/assemble_kernels.py --check
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/assemble_production.py --check
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_focused_regressions_g2b.py
```
