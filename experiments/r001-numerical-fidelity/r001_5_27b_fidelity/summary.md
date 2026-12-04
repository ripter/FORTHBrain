# Milestone R001.5 — Complete-Model Qwen3.8-27B Numerical Fidelity

## Summary
Using the actual 31.46 GB `Qwen3.8-27B-UD-Q8_K_XL.gguf` model (SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`) against pinned CPU `llama.cpp` (`fe14cad5`):
1. **Single-token `760` pos 0**: Under our selectable portable `C_r001_reference_compatible` contract (paired only with byte-identical native `gemv-bf16-f32-forth-fused2` and `quantize-f32>q8_0-forth-neon`), **the entire 64-layer text trunk, final 5,120-dim hidden state, and all 248,320 vocabulary logits are 100% bit-for-bit identical (`0.000000e+00`, 0 byte diffs) to pinned `llama.cpp`**.
   - **Frozen Gate E PASSES with zero error** (`worst_rel = 0.0000 <= 0.04` hidden, `0.0000 <= 0.05` logits, `cos = 1.000000000`, `0` breaches).
   - **Prospective 009I.2B.3A TV budget PASSES** (`TV = 0.000000 <= 0.000625`, `KL = 0.000000`).
2. **Causal discovery in full-attention blocks**: Achieving 64-layer bit-exactness also revealed that `src/qwen35-block.fs`'s `q35-sigmoid-mul` (`attn * sigmoid(gate)`) previously used binary64, causing the first full-trunk divergence at Layer 11 (`3.052e-4`). Factoring `op-sigmoid-mul` (`sigmoid-mul-f32` default, `sigmoid-mul-f32-ggml` selectable, included in `q35-sig` and `q35m-sig`) eliminated all remaining single-token discrepancies across all 64 layers.
3. **Bounded 3-token `[760, 3841, 13477]`**:
   - Position 0 is bit-identical (`0.000000e+00`, `TV = 0.000`).
   - Positions 1–2 diverge (`max_abs = 0.1169` and `0.1335`, `normL2 = 0.00546` and `0.00585`, exact top-5 order on all 3 tokens, `TV = 0.00830` at pos 1 and `0.000417` at pos 2) due to the exact mechanism proven in R001.3–R001.4: at `pos >= 1`, nonzero recurrent state multiplies `expf(g)` across 2,304 recurrent heads (exposing macOS `libm` `expf` 1-ULP discrepancies vs IEEE RNE) and multi-token RoPE/softmax runs in binary64, triggering discrete Q8_0 quantization flips across 64 layers.
4. **Public guard preserved**: `tests/qwen-guard-009hr1.fs` confirmed `GUARD_EXC=-2081 SELECTED=none`. General 27B support is not declared.

## Single-Token (`760`, pos 0) Complete-Model Comparison

| Configuration | Step Time | Frozen Gate E | Hidden `max_abs` / `normL2` / `worst_rel` | Logits `max_abs` / `normL2` / `worst_rel` | Top-1 / Top-5 Order | TV / KL(`ref‖cand`) | 009I.2B.3A TV (`<=6.25e-4`) |
|---|---:|:---:|---|---|---|---|:---:|
| Historical 009I.2B.3 recovery | ~247 s | FAIL | `0.0509` / `0.00484` / `48.84` | `0.0756` / `0.00201` / `4,129.5` | `2614` / exact | `3.46e-3` / `3.92e-5` | FAIL |
| `A_precision_preserving_fast` (binary64 + native) | **2.75 s** | FAIL | `0.0570` / `0.00491` / `37.17` | `0.0591` / `0.00195` / `3,430.9` | `2614` / exact | `4.10e-3` / `5.23e-5` | FAIL |
| `B_009i2b4_native_hybrid` (009I.2B.4 gen) | **2.75 s** | FAIL | `0.0406` / `0.00413` / `32.53` | `0.0455` / `0.00184` / `1,150.3` | `2614` / exact | `3.70e-3` / `4.44e-5` | FAIL |
| **`C_r001_reference_compatible`** | `45.56 s` | **PASS** | **`0.000` / `0.000` / `0.000` (byte-exact)** | **`0.000` / `0.000` / `0.000` (byte-exact)** | **`2614` / exact** | **`0.000` / `0.000`** | **PASS** |

## Bounded 3-Token (`[760, 3841, 13477]`) Full-Vocabulary Logits Comparison

| Configuration | Pos 0 `max_abs` / `normL2` / `TV` | Pos 1 `max_abs` / `normL2` / `TV` | Pos 2 `max_abs` / `normL2` / `TV` | Top-1 / Top-5 Order |
|---|---|---|---|---|
| `A_precision_preserving_fast` (`8.2 s`) | `0.0591` / `0.00195` / `4.10e-3` | `0.1451` / `0.00686` / `8.77e-3` | `0.1247` / `0.00535` / `4.29e-4` | 3/3 / 3/3 exact |
| `B_009i2b4_native_hybrid` (`8.2 s`) | `0.0455` / `0.00184` / `3.70e-3` | `0.1372` / `0.00646` / `8.42e-3` | `0.1285` / `0.00563` / `5.30e-4` | 3/3 / 3/3 exact |
| `C_r001_reference_compatible` (`136.7 s`) | **`0.0000` / `0.00000` / `0.000`** | `0.1169` / `0.00546` / `8.30e-3` | `0.1335` / `0.00585` / `4.17e-4` | 3/3 / 3/3 exact |
