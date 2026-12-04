# Remaining Questions — Experiment R001

1. **Multi-token (`pos >= 1`) exact RoPE & cached attention reference compatibility**:
   - In R001.4 (0.8B) and R001.5 (27B), single-token (`pos 0`) execution under portable `q35m-use-reference-compatible` achieved **100% bit-identity (`0.000000e+00`)** across all 24 layers (0.8B) and all 64 layers (27B), passing frozen Gate E with zero error.
   - At `pos >= 1`, two remaining non-GGML-matched paths still exist:
     a. Platform-specific Apple macOS `libm` `expf` 1-ULP rounding errors (proven in R001.4 to be 1 ULP *wrong* vs 60-digit exact math; intentionally NOT emulated in `src/`).
     b. Multi-token `q35-rope-neox` (`sin`/`cos` in binary64 vs FP32 `sinf`/`cosf`) and `causal-gqa-attn-cached-f32` (binary64 QK^T dot, softmax, and weighted V sum vs GGML FP32 attention), which caused the first post-position-9 divergence in R001.4 (`L15 t10`, `2.13e-5`).
   - **Open question:** Does matching FP32 multi-token RoPE and cached attention materially improve multi-token reference metrics (`TV`, `normL2`, `max_abs`), or do host `libm` `expf` discrepancies already dominate at `pos >= 1` on 27B?

2. **Native ARM64 acceleration for the reference-compatible contract**:
   - Currently `C_r001_reference_compatible` runs Q8_0 GEMV in portable Forth (`gemv-q8_0-q8_0-ggml`, `45.56 s/token` on 27B vs `2.75 s/token` for native `gemv-q8_0-q8_0-forth-fused2`).
   - **Open question:** Can a Forth-authored ARM64 NEON `gemv-q8_0-q8_0-forth-ggml` kernel (matching `ggml_gemv_q8_0_4x8_q8_0`'s exact FP32 FMA accumulation order) deliver ~`2.8 s/token` 27B throughput AND 100% bit-identity with pinned GGML simultaneously?

3. **Statistical behavioral evaluation at larger sample sizes**:
   - R001.6 evaluates a predeclared 5-prompt suite (0.8B) and bounded 3-prompt suite (27B). That is sufficient for exploratory observation of low-margin sensitivity and objective task agreement, NOT for statistically powered perplexity or benchmark claims across diverse domains.

4. **Long-context (`> 100` to `4096` tokens) recurrent state drift**:
   - R001 tested up to 19 positions on 0.8B and 8 positions (block-level) / 3 positions (full-trunk) on 27B. Whether binary64 DeltaNet's `2.35x` lower per-step state/output RMSE accumulates into measurable stability advantages over FP32 DeltaNet at long context lengths (`1K–32K` tokens) remains an open research question.

5. **Non-Qwen35 architectures & other quantization formats (`Q4_0`, `Q4_1`, `Q6_K`, `Q8_K`)**:
   - R001 focused on Q8_0, F16, and BF16 contracts in the `qwen35` hybrid architecture. Extending the exact rational oracle and Regime A/B/C/D decomposition to `Q4_0`/`Q4_1` and K-quants remains future work.
