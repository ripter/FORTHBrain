# Experiment 007D — Native Cached Attention Operation Contract

## 1. Unified Deferred Boundary (`op-attn-cached`)

All cached attention implementations share the exact Experiment 007C contract in `src/kv-cache.fs`:

```forth
Defer op-attn-cached ( Q K-layer V-layer out pos nh nkv hd sbuf -- )
```

- **`Q`**: `[nh * hd]` contiguous IEEE binary32 post-RoPE query vector for the single new token (`576` floats = `2,304` B for SmolLM2-135M). Read-only.
- **`K-layer`**, **`V-layer`**: `[kv_cap, nkv * hd]` contiguous IEEE binary32 per-layer cache buffers (`kv-pos-stride = 768` B; positions `0..pos` valid, `n_valid = pos + 1`). Never accesses indices `>= pos + 1`. Read-only.
- **`out`**: `[nh * hd]` contiguous IEEE binary32 attention context vector (written; non-aliasing with `Q`, `K-layer`, `V-layer`).
- **`pos`**: current token index (`0 <= pos < kv_cap`).
- **`nh`, `nkv`, `hd`**: query heads (`9`), KV heads (`3`, GQA ratio `grp = nh / nkv = 3`), head dimension (`64`); attention scale `1 / sqrt(hd) = 0.125`.
- **`sbuf`**: reusable score/probability scratch buffer. `kv-alloc` allocates **`3 * kv_cap * 4` bytes** (`12 KiB` at `cap = 1024`), supporting both single-head (`n_valid * 4` B) and shared GQA-3 (`3 * n_valid * 4` B) implementations.

## 2. Available Implementations (`src/kv-cache.fs`, `src/kv-cache-native.fs`)

| Selector | Implementation | Arithmetic & Provenance |
|---|---|---|
| `attn-use-portable` | `causal-gqa-attn-cached-f32` | Preserved Experiment 007C portable Forth (FP64 `dot-f32` + FP64 `softmax-f32` + FP64 V-sum). Bit-exact reference (`0.0` vs Python oracle under `model-use-portable`). |
| `attn-use-dotnative` | `causal-gqa-attn-cached-dotnative` | **Candidate A**: reuses Experiment 001's `dot-forth-native` for `QK^T` scoring; portable softmax & V-sum. |
| `attn-use-neon-stages` *(default)* | `causal-gqa-attn-cached-neon-stages` | **Candidate B**: Forth-authored AOT ARM64 NEON `attn-scores-1h-forth-neon` (`Q[0..63]` hot in `v16..v31`) + exact Forth `softmax-f32` + Forth-authored AOT ARM64 NEON `attn-vsum-1h-forth-neon` (`out[0..63]` hot in `v16..v31`). Includes general `hd != 64` fallback. |
| `attn-use-neon-gqa3` | `causal-gqa-attn-cached-neon-gqa3` | **Candidate C**: Forth-authored AOT ARM64 NEON shared GQA 3:1 (`attn-scores-gqa3-forth-neon` + `attn-vsum-gqa3-forth-neon`), loading each cached `K[s]`/`V[s]` once per 3 query heads; automatically delegates to Candidate B when `grp != 3` or `hd != 64`. |

## 3. Native Kernel ABI, Safety & Cache Validity

- Generated ahead-of-time by `src/arm64/generate-attn-cached.fs` → `build/libforth_attn_cached.dylib`, bound via `src/arm64/bind-attn-cached.fs`, prewarmed on the main thread at load time, verified by `objdump` (`native-code-disassembly.txt`).
- Strictly caller-saved registers (`x0–x15`, `v0–v7`, `v16–v31`), zero stack spills, safe unaligned FP32 loads (tested at `+4` byte offset), `n_valid = 0` / `NULL`-out guard, 64-byte `0xA5` sentinel bands verified.
- **Cache Validity & Monotonic Brain Identity**:
  - `op-attn-cached` is tracked in `kv-sig` (`src/kv-cache.fs`), so switching between portable, Candidate A/B/C, or user interventions immediately invalidates `kv-valid?` and rejects stale incremental steps until `kv-reset` or `kv-rebuild`.
  - Added monotonic `brain-gen-id` in `src/brain.fs` checked by `src/model-forward.fs`, `src/tokenizer.fs`, and `src/kv-cache.fs`, rejecting stale bindings across `brain-close` → `brain-open` even when macOS `mmap` reuses the identical virtual address.
