# Milestone R001.2 — DeltaNet Execution Contracts & Stage-D Resolution

## Causal Correction to 009I.2A.2
Controlled input substitutions on actual Qwen3.8-27B Layers 30 (token 4, `blk 17`, `elem 572`) and 62 (token 7, `blk 81`, `elem 2595`) established that:
1. Substituting GGML's DeltaNet output `o_GG` into FORTHBrain's existing `q35r-gate-out` flips BOTH Stage-D trigger blocks (`0x1d4f -> 0x1d50` in L30 t4; `0x277d -> 0x277c` in L62 t7) to bit-exact agreement with pinned GGML.
2. However, replacing ONLY `op-ssm-delta` with our exact GGML-matched portable Forth `ssm-delta-f32-ggml` (while keeping FORTHBrain's binary64 `ssm-conv-f32`, `ssm-l2-f32`, `ssm-sigmoid-f32`, `ssm-gate-f32`, and `rms-norm-f32-ggml`) does **not** by itself eliminate the Stage-D breaches (`L30 t4` stays `2.383e-3`, `L62 t7` stays `1.026e-2`).
3. **Why**: upstream 1-ULP differences in `q, k, v` (from `ssm-conv-f32` binary64 conv+SiLU vs GGML unfused FP32 conv + ARM64 NEON polynomial `ggml_v_silu`, plus binary64 `q35r-l2` vs GGML's two-step `ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrtf(n))`), `beta` (binary64 vs FP32 sigmoid), and `rms-norm-f32-ggml` (binary64 `x^2` and `inv_rms` vs GGML FP32) ALSO shift `attn` and `gated` across the same razor-thin `~1e-7` binary16 midpoints!

## Implemented Selectable Portable Forth Operations
All existing binary64 defaults (and historical `rms-norm-f32-ggml`) remain preserved unchanged. New explicitly selectable portable Forth operations:
- `src/qwen35-recurrent.fs`:
  - `dot-f32-ggml-neon16` + `ssm-delta-f32-ggml` (via `op-ssm-delta`): matches pinned GGML `ggml_compute_forward_gated_delta_net_one_chunk` (`ops.cpp:11051`) — FP32 `expf`, FP32 `ggml_vec_scale_f32`, 16-lane striped FP32 FMA `ggml_vec_dot_f32` with binary-tree + pairwise reduction, FP32 `(v-sum)*beta`, FP32 FMA `ggml_vec_mad_f32`, and FP32 `1/sqrtf(s_k)`.
  - `ssm-conv-f32-ggml` (via `op-ssm-conv`): unfused FP32 4-tap conv + `silu-f32-ggml`.
  - `ssm-l2-f32-ggml` (via new `Defer op-ssm-l2`, default `ssm-l2-f32`): matches `build_gdn_l2_norm` (`models.h:17`).
  - `ssm-sigmoid-f32-ggml` / `ssm-gate-f32-ggml` (via new `Defer op-ssm-sigmoid`, `Defer op-ssm-gate`, defaults `ssm-sigmoid-f32`, `ssm-gate-f32`).
  - `q35r-gate-out` and FFN in `qwen35-recurrent.fs` / `qwen35-block.fs` now dispatch through `op-silu-mul` (bit-identical in default mode; enables `silu-mul-f32-ggml` selection).
- `src/nn-ops.fs`:
  - `rms-norm-f32-ggml-exact` (via `op-rmsnorm`): matches `ggml_compute_forward_rms_norm_f32` (`ops.cpp:4115-4137`) bit-for-bit.
  - `ggml-v-expf`, `silu-f32-ggml`, `silu-mul-f32-ggml` (via `op-silu-mul`): pure portable Forth IEEE FP32 emulation of ARM64 NEON `ggml_v_silu` (`vec.h:1190-1221`).
- `src/qwen35-model.fs`:
  - Added `op-ssm-l2`, `op-ssm-sigmoid`, `op-ssm-gate` to `q35r-sig` (15 cells) and `q35m-sig` (21 cells) so every boundary participates in state invalidation.
  - Added explicit selectors (`q35m-use-delta-ggml`, `q35m-use-conv-ggml`, `q35m-use-l2-ggml`, `q35m-use-ssm-gates-ggml`, `q35m-use-rmsnorm-ggml-exact`, `q35m-use-silu-ggml`, and `q35m-use-reference-compatible`).

## Independent Validation Results

### Isolated DeltaNet vs 60-Digit Oracle and Pinned GGML
- **Layer 62 token 7 (48 heads)**: `ssm-delta-f32-ggml` is **100% bit-identical (`0/6,144` output diffs, `0/786,432` state diffs)** to pinned GGML.
- **Layer 30 token 4 (48 heads)**: `ssm-delta-f32-ggml` is **bit-identical on 47/48 heads**; head 24 differs by `2.33e-10` due to Apple macOS `libm` `expf(-0.0068660411)` being 1 ULP off from correctly-rounded `exp`.
- **Against 60-digit exact oracle**: existing `ssm-delta-f32` (binary64) beats BOTH `ssm-delta-f32-ggml` and pinned GGML by **2.35x lower RMSE** (`1.274e-11` vs `2.992e-11` on L30 t4; `7.849e-11` vs `1.848e-10` on L62 t7).

### Actual 27B Stage-C and Stage-D Re-Evaluation (Unchanged Bounds: `max_abs <= 2e-3`, `rel <= 1e-3`, `cos >= 0.9999`)

| Layer | Kind | Baseline (`bf16-ref`) | 009I.2A.2 (`ggml-norm+q8`) | `+ssm-delta-ggml` only | **Full `reference-compatible`** | Bit-Exact Tokens |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Recurrent | `9.384e-4` | `4.101e-4` | `4.101e-4` | **`0.000e+00`** (PASS) | **8/8** |
| 3 | Full Attn | `2.153e-4` | `2.152e-4` | `2.152e-4` | **`0.000e+00`** (PASS) | **8/8** |
| 30 | Recurrent | `7.594e-3` (FAIL) | `2.383e-3` (FAIL) | `2.383e-3` (FAIL) | **`0.000e+00`** (PASS) | **8/8** |
| 31 | Full Attn | `1.626e-4` | `2.180e-3` (FAIL) | `2.180e-3` (FAIL) | **`0.000e+00`** (PASS) | **8/8** |
| 62 | Recurrent | `1.026e-2` (FAIL) | `1.026e-2` (FAIL) | `1.026e-2` (FAIL) | **`0.000e+00`** (PASS) | **8/8** |
| 63 | Full Attn | `1.129e-3` | `7.868e-5` | `7.868e-5` | **`0.000e+00`** (PASS) | **8/8** |

- **48 of 48 token-layer outputs (245,760 FP32 values) are 100% bit-identical (`0.000e+00`) to pinned `llama-capture-qwen35`!**
- **Recurrent state across 8 tokens**: `L0 = 0.000e+00` (8/8 exact), `L30 = 1.490e-8` (due to head-24 `libm` `expf` 1-ULP diff), `L62 = 5.960e-8` — all `>80,000x` below the `5e-3` bound!
- **Convolution SiLU outputs across 8 tokens**: **24/24 bit-identical (`0.000e+00`)** across Layers 0, 30, 62!
- **Stage D is RESOLVED under unchanged acceptance criteria** when selecting the portable reference-compatible execution contract, while preserving the mathematically superior binary64 default!

### Performance Cost (Portable Forth, 8 Tokens on 27B)
- `ssm-delta-f32` -> `ssm-delta-f32-ggml`: `76.7 ms -> 101 ms` (`1.31x`, `+3.0 ms/token`).
- `ssm-conv-f32` -> `ssm-conv-f32-ggml`: `2.8 ms -> 10.9 ms` (`3.9x`, `+1.0 ms/token`).
- Full portable recurrent block wall time: `~5.15 s -> ~6.07 s` (`1.18x`).

### State Validity, Hooks, and Regressions
- `tests/r001-2-state-validity.fs`: `R001_2_STATE_FAILS=0` (all 7 deferred boundaries invalidate state, reject step until reset, replay bit-identically, preserve hooks and interventions, and restore bit-exact defaults).
- Focused regressions: `test_r001_2_deltanet_contracts.py` (3/3), `test_qwen_recurrent_009f.py` (11/11), `test_qwen_ssm_009h1.py` (8/8) — **22/22 passed**.
