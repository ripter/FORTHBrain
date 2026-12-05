# Recommended Overnight Neon Research Assignment — R002.S

A complete standalone prompt for an extended Gemini Neon session (Antigravity,
possibly quota-interrupted). Copy this document verbatim as the session prompt.

---

# FORTHBrain R002.S → Neon Assignment: BF16/FP16 Projection Acceleration on Apple M3 Max (binary64-contract-preserving)

## Research question

On the actual Apple M3 Max (12P+4E, 128 GB unified), the BF16 weight
projections of Qwen3.8-27B take **29.0% of the single-token decode step**
(254 ms/token of 875 ms; 49 calls) and run at only **21.6 GB/s single-worker**
versus **62.9 GB/s** for the Q8_0 GEMV path. The BF16 path is widened to IEEE
binary64 and accumulated with 4× v.2d FMA (the R001 precision contract). 

**Question: how can the Forth-authored ARM64 BF16 (and FP16) projection
kernels be restructured — register blocking, independent binary64 accumulator
chains, row fusion, load/convert scheduling, and/or conversion reuse across
batched tokens — to substantially raise their throughput on this specific M3
Max, while preserving the exact binary64 accumulation contract (byte-identical
outputs where the contract requires it), and by how much does that raise
complete-model decode tok/s?**

Secondary question: does the same restructuring improve the batched GEMM
(`gemm-bf16-f32-forth-neon`) path for prefill?

## Existing evidence (measured; do not re-derive)

- **27B decode profile (009I.4A, applicable at current HEAD):** op-matvec-bf16
  29.02% (254,015 µs of 875,406 µs wrapped step, 49 calls/token);
  op-matvec-q8_0 57.60% (504,239 µs, 448 calls). Total decode 3.63–3.70 tok/s
  (fresh R002.S, 6 passes) ≈ 270–276 ms/token ≈ 85% of the measured CPU DRAM
  ceiling (127.15 GB/s @ 10 threads; 29.53 GB weights/token → theoretical max
  4.31 tok/s).
- **Fresh R002.S kernel measurements (median of 3, Qwen3.5-0.8B real tensors):**
  BF16 attn_q 4096×1024: 21.6 GB/s (nw=1), 104.9 GB/s (nw=8); F16 same shape:
  21.3 / 108.9; Q8_0 ffn_gate 3584×1024: 62.9 / 100.0. The single-worker
  BF16/F16 deficit vs Q8_0 (≈3×) is the target.
- **Instruction throughput (R002.S, single-thread, register-held, 7 reps):**
  FP64 FMA (2 lanes) chain 0.542 ns / independent 0.270 ns;
  FP32 4-lane FMA 0.267 ns; BF16 FMA (2 FP32) 0.267 ns; FP16 FMA (4 FP32)
  0.255 ns; SDOT independent 0.204 ns; SMMLA independent 0.406 ns
  (4× MAC density, but FP32/BF16 paths don't use it).
- **Hardware:** FEAT_BF16 present (BF16 convert), no EBF16, no BFMMLA;
  FEAT_FP16 + FEAT_FHM present; FEAT_I8MM present. No SME/SVE. 128 B cache
  lines, 16 KiB pages. Verified by execution probe.
- **Current kernel structure (read these files):**
  - `src/arm64/generate-bf16.fs` — `gemv_bf16_f32_forth_{rowloop,fused2,fused4}`;
    fused2 default. Widening u16→f64, 4× v.2d FMA per row.
  - `src/arm64/generate-f16.fs` — FP16 analogue.
  - `src/arm64/generate-gemm.fs` — batched MR=1×NR=4, binary64 widening shared
    across 4 tokens; exact tree of fused2.
  - `src/bf16-native.fs` / `src/f16-native.fs` — pool wrappers
    (`pool-gemv-bf16`, `pool-gemv-f16`), inline M≤64 path, dispatch M>64.
  - `src/pool-state.fs` — worker pool (1..32), align4/uniform partition,
    worker-count byte-identity contract.
- **Numerical contract (R001, hard):** binary64 accumulation is the default
  precision profile; `gemv_bf16_f32_forth_fused2` and the GEMM are byte-exact
  against the portable reference and each other (0-byte diff, all B, M, K,
  worker counts 1..32). **Do not reduce accumulation precision.**
  Where a new kernel changes the arithmetic tree, it must be byte-identical to
  the incumbent for the same inputs, or satisfy the established bounded
  criteria — do not relax historical tolerances.

## Baseline (reproducible, at the current main commit)

1. **Kernel bench (fresh, small model):** `build/r002s/bench-kernels-small.fs`
   (archived in `experiments/r002s-m3-max-optimization-spike/tools/`) reports
   BF16/F16/Q8_0 GEMV GB/s at nw=1 and nw=8 on real 0.8B tensors, plus
   elementwise ns. Run `gforth-fast` from repo root with
   `FORTHBRAIN_LIBDIR=$PWD/build XDG_CACHE_HOME=$PWD/build/gforth-cache-009`.
2. **27B decode:** `build/r002s/bench-27b-decode.fs` → 3 passes, ~3.63–3.70
   tok/s (10 workers, batch 8, 13-token Hi prompt).
3. **Byte-identity gate:** `python3 -m unittest -v
   tests.test_performance_009i4a.TestPerformance009I4A.test_04_target_27b_scratch_and_1w_vs_10w_bit_identity`
   and `tests.test_batched_prefill_009i4d` (27B zero-byte-diff test).
4. **Stability precondition:** run `build/r002s-stability-probe.fs` (5×) and
   `python3 -m unittest -v tests.test_pool_safety_009i4r3` — all must pass
   before timed work; any SIGILL/identity failure means stop and record.

## Hypotheses (competing, plausible)

- **H1 — More independent binary64 accumulators + row fusion:** extend the
  4-lane FMA pattern to 6–8 independent v.2d chains (register blocking over
  rows and/or K-blocks) to saturate the FP64 pipe (independent 0.270 ns/instr
  vs 0.542 chained). Predict 1.3–1.6× isolated.
- **H2 — Load/convert scheduling:** interleave u16 loads, widening, and FMA
  to hide the widening dependency; prewiden a row once and reuse across the
  row's K blocks. Predict 1.2–1.4× isolated.
- **H3 — Conversion reuse across batched tokens (GEMM):** share widened
  binary64 weights across all B tokens in the batched path (already partially
  done at NR=4; evaluate larger NR and token blocking). Predict 1.2–1.5× on
  prefill GEMM.
- **H4 — FP32 accumulation with explicit error compensation:** rejected for
  this assignment unless it is proven byte-identical to the binary64 tree for
  the operand ranges (a "compensated" tree is still a different tree; treat
  as high-risk, low-priority; do not pursue without explicit approval).
- **H5 — Worker-level row partition tuning** for the BF16 dispatch (partition
  boundaries aligned to 128 B rows and P-core clusters). Predict smaller
  gains, useful as a control.

Measure all; keep the best; preserve losers.

## Experimental methodology

- Isolated worktree on a fresh branch from current main (see Workspace).
- New kernels are new `emit-*` words in the AOT Forth assembler files (or new
  generator files) registered under the existing op contract; **do not modify
  the incumbent** until the replacement is validated.
- Independent numerical validation: byte-identity vs incumbent fused2 (all
  B∈{1,2,4,8}, M samples including ≤64, 65–128, >4·nw, K real 27B/0.8B
  dimensions), and vs the portable reference. Use existing tests
  (`tests/gemm-native-009i4d.fs`, `tests/batched-prefill-qwen08b-009i4d.fs`).
- Microbenchmarks: kernel bench at nw=1 and nw=8 (medians of ≥5); instruction
  scheduling variants; report min/max/IQR.
- Complete-model: 27B decode (3 passes, 10 workers, B=8) and 0.8B decode +
  batched prefill (8 workers, B=8). Memory: peak RSS and batch scratch bytes
  before/after.
- Repeated measurements with warmups; verify no other load (Spotlight/other
  benchmarks) during timed passes; record host load average.

## Acceptance criteria (minimum meaningful)

- **Decode:** ≥ +5% complete-model 27B decode tok/s (3.68 → ≥3.87 tok/s,
  median of 3 passes), or a clearly documented reason why the ceiling
  (≈4.1–4.3 tok/s at 95–100% DRAM bandwidth) prevents it.
- **Numerical:** byte-identical outputs for the pool GEMV/GEMM paths across
  worker counts and batch sizes (incumbent tree preserved) or explicit
  documented bounded-difference acceptance per the established criteria —
  never a relaxation of historical tolerances.
- **Prefill:** report 0.8B/27B batched prefill before/after (no regression);
  +10% prefill is desirable but secondary.
- **Memory:** no increase in peak RSS or scratch beyond measured benefit;
  resident and scratch reported.
- **Programmability:** the replaced op must remain replaceable (Defer +
  backend registry), fall back to portable on failure, and keep hook/
  intervention and state-invalidation semantics; no mandatory external
  dependencies.
- **Reproducibility:** all commands, kernel versions, and measurements
  committed; medians and variability recorded.

## Stop conditions

Stop or move to the fallback target when any of:
- Evidence shows the BF16 path is latency/dependency-bound with no material
  headroom (record the measurement that shows it).
- The binary64 contract cannot be preserved (no byte-identity).
- Hardware feature needed is unavailable.
- Memory costs outweigh measured gains.
- Tuning produces diminishing returns (<1% per iteration over 3 iterations).
- The defined investigation boundary (see Milestones) is reached.

Do not loop indefinitely; a negative result with evidence is a valid result.

## Workspace

- Do **not** create or switch worktrees during this spike (R002.S).
  For the Neon session: `git worktree add <name> <branch>` from the latest
  committed main; keep experimental kernels isolated in the worktree until
  validated; keep `build/` artifacts ignored.
- Preserve `tests/qwen27b-exec-009i2b.fs` and
  `tests/qwen27b-generate-009i2b.fs` (untracked drafts) byte-for-byte; do not
  commit them.

## Milestones (incremental commits)

1. Reproducible baseline + hypotheses (kernel bench, decode, byte-identity
   gates, hypothesis list).
2. Initial competing kernel implementations + correctness evidence
   (byte-identity vs incumbent, bounded tests).
3. Comparative hardware measurements (kernel benches, scheduling variants).
4. Refined strongest candidate (registers/chains/fusion, as warranted).
5. Complete-model validation + memory measurements (27B/0.8B decode,
   batched prefill, RSS/scratch, stability precondition re-run).
6. Final conclusions + integration recommendation (keep or reject; record
   negative results).

## Resumability (Antigravity may pause)

- Commit after every milestone; keep an `investigation-log.md` in the
  worktree with: date/time, session start/end, what was tried, measured
  numbers, rejected candidates with reasons, and exact next steps.
- Record rejected candidates (H1–H5 outcomes) so no work is repeated.
- At each resume, run the stability precondition (5 min) and re-verify the
  baseline before new timed measurements; if the incumbent numbers drift
  >3%, re-establish the baseline first.
- End every session with a concise restart summary (≤20 lines): current
  hypothesis, best kernel variant, open questions, next command to run.

## Boundaries

- No AMX, no SME, no undocumented instructions.
- No changes to quantization formats, model weights, numerical profiles,
  default contracts, worker scheduler design, or neural architecture.
- No mandatory C/Python/GGML/BLAS/Accelerate dependencies; reference and
  measurement tools may use other languages.
- No GPU. No Brainware/API/vision/Qwen4 work. No unrelated refactoring.
- Small diagnostic kernels and microbenchmarks are permitted.

---

# Fallback research target

If the BF16/FP16 projection work is blocked (contract cannot be preserved,
hardware unavailable, or evidence shows no headroom), fall back to:

**Q8_0 GEMV decode optimization with SMMLA evaluation on M3 Max.** Use the
same methodology/milestones. Investigate: current SDOT fused2 (57.6% of
decode step; 63→100 GB/s at 1→8 workers; decode at ~85% of DRAM ceiling);
whether SMMLA (0.406 ns/instr independent, 4× MAC density) or improved
SDOT scheduling/row-fusion/prefetch/128-B alignment raises the achieved % of
the DRAM ceiling (target 90–95% → 3.9–4.1 tok/s); measure packing and layout
costs before adopting SMMLA. Byte-identity across worker counts and batch
sizes must be preserved (009I.4D contract) or bounded criteria documented.

Primary target and fallback share the same baseline, stability gates,
milestones, and acceptance discipline.
