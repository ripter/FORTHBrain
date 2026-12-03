# Target compatibility contract — Qwen3.8-27B UD-Q8_K_XL

This contract is derived from the actual GGUF and the pinned llama.cpp source
`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`. It is an **experimental target
contract**, not public support. The public architecture guard in
`architectures/qwen35/arch.fs` still rejects this model.

## 1. Identity

| Field | Value |
|---|---|
| Path | `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` |
| Bytes | `31,457,991,680` |
| SHA-256 | `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377` |
| GGUF version | 3 |
| Alignment | 32 |
| Data offset | `10,996,736` |
| KV entries | 51 |
| Tensors | 866 |

The full-file SHA-256 was recomputed independently and matches. The 0.8B
reference SHA-256 was also recomputed and matches.

## 2. Text trunk and auxiliary MTP block

| Field | Value |
|---|---|
| `qwen35.block_count` | 65 |
| `qwen35.nextn_predict_layers` | 1 |
| Executable text-trunk layers | **64** |
| Full-attention layers | `3,7,11,...,63` (16) |
| Recurrent (gated DeltaNet) layers | the other 48 trunk layers |
| `qwen35.full_attention_interval` | 4 |
| MTP block | `blk.64`, 15 tensors, dense full attention + NextN tensors |

The trunk count is not assumed: it is read from
`block_count - nextn_predict_layers`, and the implementation additionally
verifies that `blk.64` has the NextN tensors, that no NextN tensor appears
inside the trunk, and that every declared trailing MTP block has
`nextn.eh_proj.weight`. Pinned source agrees:
`llama_hparams::n_layer()` returns `n_layer_all - n_layer_nextn`
(`src/llama-hparams.cpp:347-348`), the main pass loops `il < n_layer`
(`src/models/qwen35.cpp:163`), and recurrent flags are restricted to
`i < n_layer()` (`src/models/qwen35.cpp:20-21`).

The 15 MTP tensors are:
`attn_k`, `attn_k_norm`, `attn_norm`, `attn_output`, `attn_q`, `attn_q_norm`,
`attn_v`, `ffn_down`, `ffn_gate`, `ffn_up`, `nextn.eh_proj`,
`nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`,
`post_attention_norm`.

MTP is not executed, not included in trunk tensor validation, not included in
KV/recurrent state allocation, and not reachable through the block execution
guards.

## 3. Dimensions

| Field | Value |
|---|---|
| Hidden size | 5,120 |
| Feed-forward size | 17,408 |
| Query heads | 24 |
| KV heads | 4 |
| Key/value head length | 256 / 256 |
| Attention scale | `1/sqrt(256)` |
| Vocabulary | 248,320 |
| Advertised context | 262,144 (not a validated runtime capacity) |
| RMS epsilon | `9.999999974752427e-07` |

## 4. Recurrent geometry

| Field | Value |
|---|---|
| State size `s_k` | 128 |
| Key heads `n_k` (`ssm.group_count`) | 16 |
| Value heads `n_v` (`ssm.time_step_rank`) | 48 |
| `ssm.inner_size` | 6,144 = `s_k * n_v` |
| Conv kernel | 4 |
| Key dimension | 2,048 = `s_k * n_k` |
| Value dimension | 6,144 = `s_k * n_v` |
| Conv dimension | 10,240 = `2*key + value` |
| Head mapping | `key_head = value_head mod 16` |

Pinned source uses the same modulo mapping in the CPU gated DeltaNet kernel:
`iq1 = iv1 % neq1` and `ik1 = iv1 % nek1`
(`ggml/src/ggml-cpu/ops.cpp:11124-11128`).

## 5. Rotary and text positions

- `rope.dimension_count = 64`
- `rope.dimension_sections = [11, 11, 10, 0]`, summing to `dimension_count/2`
- `rope.freq_base = 10,000,000`
- With one text axis all sections carry the same position, reducing text-only
  M-RoPE to NEOX RoPE over the first 64 dimensions of each head.

## 6. Tensor contracts

| Tensor | Type | Dimensions | Bytes | Row bytes |
|---|---|---|---:|---:|
| `token_embd.weight` | Q8_0 | `[5120, 248320]` | 1,350,860,800 | 5,440 |
| `output.weight` | BF16 | `[5120, 248320]` | 2,542,796,800 | 10,240 |
| `output_norm.weight` | F32 | `[5120]` | 20,480 | — |
| `blk.0.ssm_conv1d.weight` | F32 | `[4, 10240]` | 163,840 | 16 |
| `blk.0.ffn_down.weight` | Q8_0 | `[17408, 5120]` | 94,699,520 | 18,496 |
| `blk.3.attn_q.weight` | BF16 | `[5120, 12288]` | 125,829,120 | 10,240 |
| `blk.63.attn_q.weight` | BF16 | `[5120, 12288]` | 125,829,120 | 10,240 |
| `blk.64.nextn.eh_proj.weight` | BF16 | `[10240, 5120]` | 104,857,600 | 10,240 |

Embedding and output weights are distinct tensors (`out_tid=0`, `tok_tid=2`,
`tied=0`). Embedding rows are addressed as `token_id * 5440`; Q8_0 rows are
34-byte blocks with an FP16 scale and 32 signed int8 values. The output matrix
is row-major BF16 with `ne0=K=5120` contiguous elements and `ne1=M=248320`
rows. Full vocabulary logits are `248320 * 4 = 993,280` bytes.

## 7. Tokenizer and chat template

| Field | Value |
|---|---|
| Tokenizer model | `gpt2` |
| Pre-tokenizer | `qwen35` |
| Tokens | 248,320 |
| Merges | 247,587 |
| Token-type entries | 248,320 (INT32) |
| BOS | id 248044, `<|endoftext|>`, type 3 |
| EOS | id 248046, `<|im_end|>`, type 3 |
| Padding | id 248055, `<|vision_pad|>`, type 3 |
| `add_bos_token` | false |
| Chat template | 9,993 bytes, SHA-256 `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce` |
| Template match | byte-identical to `chat/templates/qwen38-27b.txt` |

## 8. Size reconciliation

| Quantity | Bytes | Decimal GB | GiB |
|---|---:|---:|---:|
| File | 31,457,991,680 | 31.458 | 29.298 |
| Tensor payload | 31,446,994,944 | 31.447 | 29.287 |
| Header + alignment | 10,996,736 | 0.011 | 0.010 |
| 64-layer trunk payload | 26,984,032,256 | 26.984 | 25.131 |
| Q8_0 tensors (all) | 26,293,043,200 | 26.293 | 24.487 |
| BF16 tensors (all) | 5,143,265,280 | 5.143 | 4.790 |
| F32 tensors (all) | 10,686,464 | 0.0107 | 0.010 |

The historical "26.29 GB" refers to decimal GB of all Q8_0 tensors; the
historical "32 GiB" KV figure is binary and refers to the advertised 262,144
context, not to a validated runtime capacity. `data_offset + sum(aligned
tensor bytes) = file bytes`, so there is no unexplained file gap.

## 9. Validation entry points

- `q35m-target-27b-profile?` — exact opt-in profile predicate; reads metadata
  and tensor directory only, never payloads or allocations.
- `q35m-validate-target-27b` — throws unless the exact profile matches.
- `q35m-init` / `q35m-alloc` — existing model path; now accepts Q8_0
  embedding rows and separates the 64-layer trunk from the MTP block.
- Public guard: `qwen35-arch-supported?` remains the 0.8B-only check and still
  rejects this target.

## 10. Out of scope

No complete 27B execution, no target transformer-layer execution, no public
registration, no MTP or speculative decoding, no vision, no GPU, no training,
and no new native performance kernel.
