# Next Research Experiment — R002 Proposal

## Title
**R002 — Fast Native Reference-Compatible Kernels & Long-Context Precision Stability**

## Motivation
Experiment R001 established two decisive results:
1. FORTHBrain's default binary64 precision-preserving kernels are mathematically superior (`1.96x–43,300x` lower local RMSE) to pinned GGML on every tested operation, while its new portable `q35m-use-reference-compatible` contract achieves **48/48 bit-identical** 27B Stage-C/D outputs and **64-layer bit-identical** 27B single-token logits (passing frozen Gate E with `0.000` error).
2. Two concrete engineering and scientific gaps remain open:
   - **Performance gap of reference-compatible Q8_0 GEMV**: Portable `gemv-q8_0-q8_0-ggml` runs 27B at `45.56 s/token` vs `2.75 s/token` for native `gemv-q8_0-q8_0-forth-fused2` (`16.5x` slower).
   - **Long-context recurrent stability**: On short contexts (`1–19` tokens), binary64 vs FP32 DeltaNet differences are dwarfed by Q8_0 activation quantization; at long contexts (`512–4,096` tokens), recurrent state decay/correction compounds across hundreds of steps where binary64 DeltaNet's `2.35x` lower per-step RMSE may produce measurable stability advantages.

## Scoped Milestones
1. **R002.1 — Forth-authored ARM64 NEON GGML-matched Q8_0 GEMV (`gemv-q8_0-q8_0-forth-ggml`)**:
   - Emit ARM64 NEON `sdot` + `vfmaq_f32` accumulation matching `ggml_gemv_q8_0_4x8_q8_0` bit-for-bit, targeting `~2.8 s/token` on 27B while preserving 64-layer single-token bit-identity and Frozen Gate E PASS.
2. **R002.2 — Multi-token FP32 RoPE & cached attention contracts**:
   - Characterize whether selectable FP32 RoPE / cached attention contracts further reduce multi-token divergence on 0.8B and 27B, separating `libm` `expf` effects from attention/RoPE effects.
3. **R002.3 — Long-context (`512–2,048` tokens) recurrent state precision study**:
   - Compare binary64 `ssm-delta-f32` vs FP32 `ssm-delta-f32-ggml` vs 60-digit exact oracle over `512+` sequential recurrent steps on 0.8B and synthetic ill-conditioned decay regimes, measuring state drift, perplexity, and retrieval accuracy.
4. **R002.4 — Statistically powered behavioral benchmark**:
   - Evaluate teacher-forced WikiText/code perplexity and a 50–100 item objective QA/arithmetic/coding set comparing precision-preserving vs reference-compatible modes.
