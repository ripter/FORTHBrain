# R003.F.4C.3 → R003.F.4D Handoff

## State delivered

- Production graph=3 (`FORTHBRAIN_METAL_GRAPH=3` / `METAL_GRAPH=3` / CLI
  `/graph 3` / server `--graph 3`) executes connected residual, RMSNorm,
  Conv1D+SiLU and Gated DeltaNet linear layers GPU-resident in Forth-controlled
  `gx-ctx` command buffers. Graph=2 remains the Metal default; ordinary CPU
  remains the non-Metal default.
- Strict RMSNorm FTZ repair (`R4C3_RMS_FTZ_FLOOR=2^-112`, `xe ∈ [88,174]`,
  `ve_e ≥ 48`, `he ≥ 27`) is in both production full-row and head kernels,
  with archived before/after counterexamples and 39-case qualification.
- Persistent Conv1D history + DeltaNet state have explicit per-context
  ownership/state machine (`INVALID/CPU/GPU/BOTH-CLEAN`), transition syncs,
  fault/cancellation cleanup, and full state equivalence evidence on 0.8B +
  27B (`NUMERICAL-QUALIFICATION.md`, `STATE-OWNERSHIP.md`,
  `PROGRAMMABILITY-VALIDATION.md`).
- Real 27B CLI and OpenAI-compatible server sessions are archived
  (`CLI-SERVER-DEMO.md`, `evidence/cli-server/`), including streaming,
  incremental prefix reuse, edited-history full replay, cancellation and
  recovery.
- Bounded whole-model benchmarks, independent recalculation, and chart are
  archived (`BENCHMARK-METHODOLOGY.md`, `PROFILE-ANALYSIS.md`,
  `evidence/bench-*.log`, `evidence/performance-summary.json`,
  `evidence/performance-chart.{svg,png}`).

## Recommended next work (not authorized/done here)

1. **Graph=3 performance follow-up:** profile the GPU Conv1D/DeltaNet kernels
   against the CPU NEON incumbent. The qualification gates pass numerically
   and synchronization is reduced, but measured graph=3 throughput is not
   faster than graph=2/default or CPU on the tested workloads (see
   `PROFILE-ANALYSIS.md`); a follow-up should optimize the recurrent kernels
   or pipeline before considering a default change.
2. **0.8B post-boundary fallback:** 0.8B `F16` large gate/beta/alpha/ssm_out
   projections remain CPU-resident in the incumbent scope, so graph=3 adds
   host boundaries and is slower than graph=2; keep opt-in unless those
   projections are brought into a qualified GPU path.
3. **RMSNorm acceptance instrumentation:** production `rmsnorm_f32_exact` /
   `rmsnorm_head_f32_exact` do not expose per-row Stage-1 acceptance counters;
   add low-overhead optional counters if profiling needs them (the exact
   Stage 2/3 fallback already protects correctness).
4. **Device coverage:** the arithmetic probe signature (`0x25de2457`) is
   qualified only on Apple M3 Max; an untested Apple GPU will decline the
   certified graph=2/3 fast paths until re-probed and re-qualified.
5. Keep graph=2 as the Metal default until graph=3 demonstrates a clear
   performance win without weakening exactness/lifecycle gates. Do not fold
   historical `llama.cpp` context numbers into same-configuration claims.

## Open limitations / out of scope

- CPU full attention/KV/RoPE, final logits, and model loading/tokenization
  remain CPU (or hybrid) work; no full-GPU attention/KV migration, MoE,
  approximate tier, quantization changes, or public release headline changes
  were made.
- No remote push/tag/release or external service changes were performed; local
  `main` integration is governed by the assignment completion gate.
- Historical archives (R003.F.4B, R003.F.4C, R003.F.4C.2, R003.F.3B, etc.)
  are unchanged byte-for-byte; see `evidence/archive-integrity.json`.
