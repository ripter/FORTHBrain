# Target Qwen3.8-27B Compatibility Audit and Implementation Plan (for Experiment 009I)

Read-only inspection target:

- File: `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`
- Size: `31,457,991,680` bytes (`29.30 GiB`), `866` tensors, `32`-byte aligned
- SHA256: `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`
- Complete 27B inference was **not** executed in Experiment 009H.

## 1. Demonstrated Numerical Support vs Unverified Structural Compatibility

| Capability / Requirement | 27B Tensor / Metadata | Status after 009H | Notes |
|---|---|---|---|
| **Untied BF16 vocabulary projection** | `output.weight` `bf16:[5120, 248320]` (`2.54 GB`) | **Demonstrated numerically** | `gemv-bf16-f32-forth-fused2` validated on actual 27B `output.weight` (`0.0` diff vs portable, `2.66e-7` vs Python FP64; `148 ms` 1w, `54.3 ms` 4w, `37.9 ms` 8w vs `943.6 ms` pinned GGML 1w). |
| **BF16 full-attention projections** | `attn_q` `bf16:[5120, 12288]`, `attn_k/v` `bf16:[5120, 1024]` | **Demonstrated numerically** | Validated directly on 27B `blk.3.attn_q.weight` (`7.25 ms` 1w) and `blk.3.attn_k.weight` (`0.53 ms` 1w). |
| **Q8_0 trunk & FFN projections** | `452` matrices (`K in {5120, 6144, 17408}`) | **Demonstrated numerically** | Existing `gemv-q8_0-q8_0-forth-fused2` and `quantize-f32>q8_0-forth-neon` support any `K % 32 == 0` (`5120, 6144, 17408` are all multiples of `128`). |
| **Exact 27B chat-template identity** | `tokenizer.chat_template` (`UnSloth` developer/reasoning/tools template) | **Demonstrated (009G.1)** | `chat/qwen38-27b.fs` already registered in `chat/catalog.txt` and verified byte-for-byte against `Qwen3.8-27B`'s GGUF template in `test_chat_sessions_009g1.py`. |
| **Q8_0 token embedding** | `token_embd.weight` `q8_0:[5120, 248320]` (`1.35 GB`) | **Structural gap (unverified in `q35m`)** | `q35m-type-embeddable?` (`src/qwen35-model.fs:131`) currently accepts only F32 (`0`), F16 (`1`), and BF16 (`30`), rejecting type `8` (`Q8_0`). `dequant-q8_0-row` already exists in `src/quantize.fs`! |
| **64 trunk blocks + 1 MTP block** | `qwen35.block_count = 65`, `qwen35.nextn_predict_layers = 1` | **Structural gap (fail-closed)** | `q35-init` checks `block_count mod full_attention_interval == 0` (`65 mod 4 = 1` throws!) and `blk.64` contains `nextn.*` tensors without `post_attention_norm.weight`. Trunk execution must derive `n_trunk = block_count - nextn_predict_layers = 64` while keeping MTP disabled/ignored. |
| **CRITICAL scratch sizing bug for 27B** | `blk.*.ffn_down.weight` `q8_0:[17408, 5120]` | **Structural bug caught in 009H audit** | `src/qwen35-recurrent.fs:321` computes `q35r-b-q8-len` as `max(d_model, conv_dim) / 32 * 34`. On 0.8B `conv_dim=6144 > d_ff=3584`, hiding the omission; on 27B `max(5120, 10240) = 10240 < d_ff = 17408`, which would under-allocate `q35r-b-q8` (`10,880 B` vs required `18,496 B`)! Must change to `max(d_model, conv_dim, d_ff)`. |
| **3:1 recurrent head expansion** | `n_k = 16`, `n_v = 48` (`s_k = 128`, `value_dim = 6144`, `conv_dim = 10240`) | **Implemented generically, unverified end-to-end** | `q35r-init` validates `n_v mod n_k == 0` and `q35r-delta` maps `hk = h mod n_k` (`3:1`), Wait: double-check whether pinned `llama.cpp` maps Gated DeltaNet key heads grouped (`h / (n_v / n_k)`) vs strided (`h mod n_k`) when `n_v != n_k`! (On `0.8B`, `n_v = n_k = 16`, so `h / 1 == h mod 16` were identical — **must verify against `llama-capture-qwen35` on 27B `blk.0` in 009I!**) |
| **Larger full-attention GQA `6:1`** | `n_head = 24`, `n_kv = 4`, `hd = 256`, `n_rot = 64` | **Implemented generically, unverified on 27B** | `q35-block-token` and `causal-gqa-attn-cached-neon-stages` parameterize `nh`, `nkv`, `hd` dynamically (`24 / 4 = 6`). |
| **Architecture registration guard** | `architectures/qwen35/arch.fs` | **Intentionally fail-closed to 0.8B** | Must add validated 27B configuration entry only after 27B trunk validation passes in 009I. |

## 2. Memory, State, and Performance Projections for 27B on Apple M3 Max (128 GB RAM)

- **Mapped GGUF weights:** `31.46 GB` (`29.30 GiB`) — fits comfortably in `128 GB` unified memory (`< 25%` of system RAM).
- **Persistent hybrid state (`48` linear layers + `16` full-attention layers):**
  - Recurrent DeltaNet matrices: `48 layers * 48 heads * 128 * 128 * 4 B` = **`150,994,944` bytes (`144.0 MiB`)** (constant with sequence length!).
  - Causal convolution history: `48 layers * 10240 * 3 * 4 B` = **`5,898,240` bytes (`5.625 MiB`)**.
  - Full-attention FP32 KV state (`16` full layers, `n_kv = 4`, `hd = 256` -> `4,096 B/layer/slot` K + `4,096 B/layer/slot` V = `131,072 B/token`):
    - At `cap = 64`: **`8,388,608` bytes (`8.0 MiB`)** -> total state = **`165.3 MiB`**.
    - At `cap = 2048`: **`268,435,456` bytes (`256.0 MiB`)** -> total state = **`405.6 MiB`**.
- **Per-block scratch:** `< 2 MiB` (`d_ff = 17,408` floats = `69.6 KB` per buffer; fix `q35r-b-q8-len` to `18,496` bytes!).
- **Projected 27B CPU latency bottleneck:**
  - Logical weight bytes per decode step (64 trunk layers + `2.54 GB` BF16 `output.weight`, excluding `1.35 GB` `token_embd` and `~0.57 GB` `blk.64` MTP): **`~29.5 GB`**.
  - At `8` workers (`~100–120 GB/s` achieved GEMV bandwidth), the 64-layer GEMVs + BF16 vocabulary projection will take **`~260–320 ms/token` (`~3–3.8 tok/s`)**, **PROVIDED** `q35r-delta` (`48 * 48 = 2,304` `[128x128]` heads = `8x` the 0.8B's `64 ms` = **`~512 ms/token` in scalar Forth!**) is also given a small reusable native `op-deltanet-step` NEON kernel (`~512 ms -> ~5 ms`)!

## 3. Focused Implementation Plan for Experiment 009I

1. **Verify 3:1 Gated DeltaNet head mapping (`h / 3` vs `h mod 16`) against pinned `llama.cpp` `fe14cad5` (`src/models/delta-net-base.cpp` + single-block `blk.0` capture on 27B)** BEFORE running multi-layer 27B passes.
2. **Fix `q35r-b-q8-len` in `src/qwen35-recurrent.fs`** to `max(d_model, max(conv_dim, d_ff)) / 32 * 34`.
3. **Add `Q8_0` row embedding (`type = 8`) to `q35m-type-embeddable?`, `q35m-row-bytes` (`d_model / 32 * 34`), and `q35m-embedding` (`dequant-q8_0-row`)** in `src/qwen35-model.fs`.
4. **Handle `qwen35.nextn_predict_layers` in `q35-init` / `q35r-init` / `q35m-init`:** read optional `qwen35.nextn_predict_layers` (default `0`), set `q35-n-layer` to `block_count - nextn_predict_layers` (`65 - 1 = 64`), validate that `n_trunk mod full_attention_interval == 0`, and leave `blk.64` unexecuted (no speculative MTP).
5. **(Recommended numerical kernel)** Add a generic replaceable `Defer op-deltanet-head` + Forth-authored ARM64 NEON candidate in `backends/apple-arm64/` so 27B recurrent state updates take `~5 ms/tok` instead of `~512 ms/tok`.
6. **Validate single-block (`blk.0`, `blk.3`, `blk.63`) and bounded complete-trunk (`1` and `5` tokens) 27B execution** against pinned `llama.cpp` CPU captures (accounting for GGML's BF16 activation rounding in `ggml_mul_mat`), then register `qwen38-27b` in `architectures/catalog.txt` and demonstrate CLI chat with `chat/qwen38-27b.fs`.
