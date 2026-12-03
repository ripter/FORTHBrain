# Target reference-capture contract — actual 27B blocks

This contract fixes the independent llama.cpp reference workload and boundaries
**before** the FORTHBrain target blocks were scored. The capture tool is the
existing pinned `reference/llama-capture-qwen35.c`; no modification was needed.
Captures are generated evidence in ignored `build/009i2a/` storage and are not
model weights or committed binaries.

## 1. Identity

| Field | Value |
|---|---|
| Target model | `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` |
| Size | `31,457,991,680` bytes |
| SHA-256 | `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377` |
| Architecture | `qwen35`, GGUF v3 |
| Trunk / MTP | 64 / 1 trailing block (`blk.64`, 15 NextN tensors) |
| Reference source | llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` |
| Capture binary | `build/llama-capture-qwen35` (unmodified pinned tool) |

The capture tool is independent of FORTHBrain: it uses only the public
`llama.h` / `cb_eval` callback and is never linked into the Forth program.

## 2. Execution settings

| Setting | Value |
|---|---|
| Backend | CPU only (`n_gpu_layers=0`) |
| Threads | `n_threads = n_threads_batch = 1` |
| Flash attention | `LLAMA_FLASH_ATTN_TYPE_DISABLED` |
| KV types | `GGML_TYPE_F32` for K and V |
| Context | `n_ctx = 512` |
| Batch | `n_batch = n_ubatch = 1` in step mode |
| Step mode | `LLAMA_CAP_STEP=1` |
| Explicit positions | default `POS0=0`; token `t` gets position `t` |
| Logits | every token requested (`batch.logits[i]=1`) |
| Capture layers | `0,3,30,31,62,63` |

Step mode performs one decode per token, so every captured tensor is the exact
per-token state at that position. The recurrent state is reset by the pinned
runner at the start of the sequence; the reference does not substitute token
embeddings for any intermediate layer.

## 3. Fixed token sequence

Teacher-forced token IDs (Experiment 009D Qwen3.5 tokenizer):

```text
760 3841 13477 37550 33075 888 279 15217 5388
```

The first eight tokens are scored. The ninth (`5388`, position 8) exists only to
expose the **final committed convolution history** after the eighth token through
the pre-step `conv_states-<layer>` tensor, matching the 009F/009E capture
convention.

Absolute positions are `0,1,2,3,4,5,6,7,8`. Positive nonzero positions are
covered by the standalone lifecycle probes with `pos0=100` and gapped positions
`0,1,2,5,9,20,21,40,...`.

## 4. Capture boundaries

For every requested block `il`, the pinned runner writes F32 tensors under
`<capture>/t<t>/`:

### Recurrent (gated DeltaNet) layers `0,30,62`

`attn_norm-<il>`, `linear_attn_qkv_mixed-<il>`, `z-<il>`,
`beta_sigmoid-<il>`, `alpha-<il>`, `gate-<il>`, `conv_output_silu-<il>`,
`q_conv_predelta-<il>`, `k_conv_predelta-<il>`, `v_conv_predelta-<il>`,
`attn_output-<il>`, `final_output-<il>`, `linear_attn_out-<il>`,
`attn_residual-<il>`, `attn_post_norm-<il>`, `ffn_up-<il>`, `ffn_gate-<il>`,
`ffn_swiglu-<il>`, `ffn_out-<il>`, `conv_states-<il>`,
`conv_states_reshaped-<il>`, `new_state-<il>`.

`conv_states-<il>` is the pre-update rolling history at position `t`;
`conv_state` after token `t` is therefore compared against
`conv_states` at position `t+1`. `new_state-<il>` is the committed DeltaNet
state after token `t`.

### Full-attention layers `3,31,63`

`attn_norm-<il>`, `Qcur_full-<il>` (joint Q/gate projection before norm),
`Qcur_reshaped-<il>`, `Qcur_normed-<il>`, `Qcur-<il>` (post-RoPE),
`Kcur-<il>` (pre-norm), `Kcur_normed-<il>`, `Kcur-<il>_post` (post-RoPE),
`Vcur-<il>`, `gate_reshaped-<il>`, `attn_pregate-<il>` (scaled dot-product
scores), `gate_sigmoid-<il>`, `attn_gated-<il>`, `attn_output-<il>`,
`attn_residual-<il>`, `attn_post_norm-<il>`, `ffn_up-<il>`, `ffn_gate-<il>`,
`ffn_swiglu-<il>`, `ffn_out-<il>`.

The pre-RoPE `Kcur-<il>` and post-RoPE `Kcur-<il>_post` names are distinct and
were not conflated. The full-attention K/V cache is not exposed by `cb_eval`;
K/V slot bytes are verified against the block's own post-RoPE buffers and by
reset/replay/capacity lifecycle probes.

### Block inputs

The actual predecessor activation for each selected block is:

| Block | Input tensor |
|---:|---|
| 0 | `model.input_embed` |
| 3 | `l_out-2` |
| 30 | `l_out-29` |
| 31 | `l_out-30` |
| 62 | `l_out-61` |
| 63 | `l_out-62` |

No token embedding is substituted at a later layer.

## 5. Reproduction

```sh
mkdir -p build/009i2a/cap9
LLAMA_CAP_STEP=1 ./build/llama-capture-qwen35 \
  /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  build/009i2a/cap9 0 0,3,30,31,62,63 \
  760 3841 13477 37550 33075 888 279 15217 5388
```

Measured: `DECODE_RC=0`, `CAPTURED_TOTAL=1755`, eight scored tokens plus the
extra history token, approximately 25 s wall time on the Apple M3 Max.

Concatenated capture SHA-256 values (tokens `t0..t8`), used as raw evidence
fingerprints:

| Tensor | Bytes/token | SHA-256 of concatenation |
|---|---:|---|
| `model.input_embed` | 20,480 | `0c483f0139958284ef4d830a7921cb1c15c3aa8df479dfe0b7b08987025e603d` |
| `l_out-0` | 20,480 | `67f7b921692069574cee8daea7ae7d88494f8597e26cee4c1a64e348664306b4` |
| `l_out-2` | 20,480 | `2580e887581990550fa0ebeee2f350ea3ee4a723b44597431b8f7dc247ef586e` |
| `l_out-3` | 20,480 | `ab268d9e3d100c2d795ffefedadb2f48deb7065b02429c4604cb83623a6ca06f` |
| `l_out-29` | 20,480 | `dbae6aec9541a94d64fb768c31eb8db5b641063310dda40c2cb9dfb1d1aaaed9` |
| `l_out-30` | 20,480 | `30f7e7a7fbbb08b36175a914affab0c7f7acae96a1cae864e01f1db91e334f58` |
| `l_out-31` | 20,480 | `9c99177363af08409b1b25ab005ff7bfbeafe806b16720ff2630facd47b54940` |
| `l_out-61` | 20,480 | `5812fdb81ecf97ac85552d2eaf98e976190c454ab42aa4aeb700672965fb5238` |
| `l_out-62` | 20,480 | `27e6b151df0396170dab6e039996f75555c2b3a1994ef2597486eead53a631f5` |
| `l_out-63` | 20,480 | `120b75ea945e269d6d0f1bd852c1c88709107e949ef119df4ecc1747be73010b` |

## 6. Boundaries and non-claims

- Captures are used only as independent reference data for selected blocks.
- No complete 64-layer FORTHBrain text-trunk execution is performed.
- `blk.64` and its 15 NextN tensors are excluded from execution and state.
- No target model weights are modified; the GGUF is mounted read-only.
- The capture does not establish complete-model 27B agreement.
- F03 remains unresolved and is not reinterpreted by this capture.
