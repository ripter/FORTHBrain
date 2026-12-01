# Proposed Experiment 007D — Forth-Authored Native Cached Attention & Practical Activation Research Readiness

## Readiness Assessment: Are We Ready for Practical Neural Activation Research?

**Yes — already practical at short/medium contexts (`~100–260 tok/s` up to `ctx = 64`), and one targeted optimization away from `~170–260+ tok/s` across `512–1024` tokens!**

Experiment 007C established:
- Bit-exact persistent FP32 KV caching (`0.0` vs uncached across `seq = 1..128` and vs Python across all 30 layers' K/V caches).
- Conservative neural configuration signature detecting stale caches on any neural op change while allowing zero-rebuild sampler experiments.
- Atomic mid-token rollback, seamless `cgen-continue`, and live single-session `blk.15` interventions (`repl-transcript.txt`).

## Concrete Priorities for Experiment 007D (Directly from `profiling-results.csv`)

At `ctx = 37..512`, **portable scalar Forth `causal-gqa-attn-cached-f32`** consumes **`56.2%` (`ctx=37`) → `81.2%` (`ctx=128`) → `94.6%` (`ctx=512`, `55.8 ms` out of `59.0 ms`)**, split evenly between scalar `dot-f32` (`43%`) and scalar `V`-accumulation (`54%`). Everything else combined stays flat at `~3.04 ms/tok`!

1. **Priority 1 — Forth-Authored ARM64 NEON Cached GQA Attention Kernel (`op-attn-cached`)**:
   - Emit a compact Forth-authored AOT ARM64 NEON kernel (`src/arm64/generate-attn-cached.fs`) computing the inner `QK^T` 64-element FP32 dot products (`fmla v.4s` over 4-vector unrolled 64-float heads), stable softmax, and NEON `fmla v.4s` weighted `V`-accumulation across `0..pos`!
   - Expected impact: **`~15–20×` attention speedup**, collapsing:
     - `ctx = 37` decode: `6.97 ms` (`143 tok/s`) → **`~3.3 ms` (`~300 tok/s`)** (approaching `1T` `llama.cpp` `334 tok/s`!)
     - `ctx = 512` decode: `59.0 ms` (`17 tok/s`) → **`~5.5–6.0 ms` (`~170–180 tok/s`)** (**`~10×` faster!**)
     - `256`-token prefill: `4.54 s` → **`~0.6–0.8 s`** (`~6×` faster!).
2. **Priority 2 — Forth-Authored NEON `RMSNorm` + `SwiGLU` + `RoPE` (small scalar ops totaling `~0.6 ms/tok`)**:
   - Eliminates `~0.5 ms/tok` of remaining fixed per-token overhead (`3.04 ms → ~2.5 ms/tok` = **`~350–400 tok/s`** at short contexts!).
3. **Priority 3 (Activation Research Toolkit, Experiment 008)**:
   - With `~250–350 tok/s` cached generation and live zero-restart `Defer` boundaries, FORTHBrain is ready for interactive mechanistic interpretability & activation steering experiments: residual-stream probing, head ablation (`op-attn-cached` masking individual query heads!), activation patching between two cached prompts, and reproducible logit-lens inspection across all 30 layers directly from the Forth REPL!
