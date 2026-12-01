# Experiment 007C — Persistent FP32 KV Cache Layout & Memory Analysis

## 1. Verified Reference Attention & Cache Semantics (`SmolLM2-135M`)

Verified against `SmolLM2-135M-Instruct-Q4_0.gguf` and pinned `llama.cpp` (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`):
- Layers: `30` (`blk.0 .. blk.29`)
- Query heads: `9` (`head_dim = 64`, `d_model = 576`); Key/Value heads: `3` (`kv_dim = 192`, GQA ratio `3:1`: query head `h` maps to KV head `h_kv = h / 3`)
- Stored Keys: **post-RoPE** `K_rope` (Llama `LLAMA_ROPE_TYPE_NORM`, consecutive pairs `(2i, 2i+1)`, `freq_base = 100000.0`, evaluated at absolute position `pos`)
- Stored Values: **raw `V = W_v · attn_norm`** (no RoPE or additional transformation)
- Attention scale: `1 / sqrt(64) = 0.125`; strictly causal range `s in [0..pos]` (`n_valid = pos + 1`)

## 2. Exact Contiguous Memory Layout

Two contiguous IEEE binary32 heap buffers allocated once by `kv-alloc`:

```
kv-k-base : [n_layer=30][kv_cap][n_head_kv=3][head_dim=64] float32   (post-RoPE K)
kv-v-base : [n_layer=30][kv_cap][n_head_kv=3][head_dim=64] float32   (raw V)
```

- **Element size**: `4` bytes (IEEE binary32)
- **Head stride**: `head_dim * 4 = 256` bytes
- **Position stride (`kv-pos-stride`)**: `n_head_kv * head_dim * 4 = 3 * 64 * 4 = 768` bytes (identical to `tb-k`/`tb-v` row stride in Experiment 006, enabling direct single-token writes and bit-identical attention arithmetic!)
- **Layer stride (`kv-layer-stride`)**: `kv_cap * 768` bytes
- **Logical K + V cost per token**: `30 * 2 * 768 = 46,080` bytes/token (`45.0 KiB/token`)

## 3. Measured Memory & Allocation Latency (`summary-results.csv`, `environment.json`)

| Capacity (`kv_cap`) | Logical K+V Bytes (`46,080 * cap`) | Actual `kv-mem-bytes` (incl. scores, hist, 1-tok step bufs) | Median `kv-alloc` |
|---:|---:|---:|---:|
| `128` | `5,898,240` B (`5.63 MiB`) | `5,906,688` B (`5.63 MiB`) | `25 µs` |
| `256` | `11,796,480` B (`11.25 MiB`) | `11,806,464` B (`11.26 MiB`) | `46 µs` |
| `512` | `23,592,960` B (`22.50 MiB`) | `23,606,016` B (`22.51 MiB`) | `91 µs` |
| `1024` | `47,185,920` B (`45.00 MiB`) | `47,205,120` B (`45.02 MiB`) | `183 µs` |

*Total cached-generation scratch at `cap = 1024` (including `1`-token model scratch `48.4 KiB`, tokenizer hash indexes `3.10 MB`, logits/fmt buffers): `50,583,656` B (`48.24 MiB`); measured Gforth peak RSS during full `cap = 1024` benchmark suite (including `87.6 MiB` `mmap`'d Brain): `198.5 MB`.*
