# 010C.1 — Larger-Context (`> 4096`) Readiness Assessment

## 1. Source of the `4096`-Token Restriction

Running `./tools/server/run-server.sh --model qwen38-27b --context 16384` fails immediately at startup validation with exit code `1`:

```text
server: context capacity must be in [1, 4096]
```

Source audit across the application and engine layers reveals **both** explicit 4096 application/engine caps **and** critical hidden byte-length caps that make larger contexts **more than a single constant change**:

| Component | File & Line | Hard Limit / Behavior | Impact on `16384`+ Context |
|---|---|---|---|
| **Server config validation** | `tools/server/api.fs:149–150` | `cfg-context @ 1 < cfg-context @ 4096 > or` -> `"server: context capacity must be in [1, 4096]"` | Blocks startup above `4096`. |
| **CLI `/context` validation** | `tools/cli/cli.fs:638–639` | `dup 1 < over 4096 > or` -> `"/context capacity must be in [1, 4096]"` | Blocks interactive CLI above `4096`. |
| **Cached generation driver** | `src/generate-cached.fs:119, 154–156` | `4096 constant CGEN-MAX-CONTEXT`, `"cgen: max-seq must be in [1, 4096]"` | Blocks `fb-load` / `cgen-alloc` for all architectures above `4096`. |
| **Llama / SmolLM2 KV cache** | `src/kv-cache.fs:199–203` | Checks `model-ctx-len` (`8192` on SmolLM2) AND `dup 4096 >` (`"kv: capacity exceeds experiment 007C safe ceiling (4096)"`) | Must stay capped at `model-ctx-len` (and `8192` max on SmolLM2), separate from Qwen3.5/3.8 (`262144`). |
| **Qwen3.5/3.8 model & hybrid state** | `src/qwen35-model.fs:543–549`, `src/qwen35-block.fs:551–588`, `src/qwen35-recurrent.fs:378–419` | **No 4096 cap.** Checks `cap > 0` and runtime positions against `q35m-context-v` (`262144` from GGUF). RoPE (`q35-rope-neox`) is computed dynamically (`f**`), not via a fixed precomputed table. Recurrent SSM/conv state (`q35r`) is **O(1)** w.r.t. context. | Allocates and indexes cleanly up to `q35m-context-v` (`262144`), **except** `q35-kv-reset` (see §2). |
| **Tokenizer input buffer** | `src/tokenizer.fs:20, 360–363, 575, 626` & `src/tokenizer-qwen35.fs:121` | `16384 constant TOK-MAX-INPUT` (max UTF-8 bytes per `tok-encode` call; allocates static `pt-cp`, `pt-off`, `pt-end`, `pt-fl` arrays sized to `TOK-MAX-INPUT`). | **Critical engine blocker:** At ~3.5–4 bytes/token, `16,384` bytes only holds **~4,000–4,600 tokens**! A 16K-token prompt (`~56–72 KiB`) immediately throws `"tok: input exceeds TOK-MAX-INPUT"`. |
| **Server array-content buffer** | `tools/server/api.fs:607–616` | `Create qc-content 16384 allot` -> `"server: message content too long"` | Rejects single array-formatted messages `> 16 KiB`. (Plain string content uses `json.fs` dynamic strings and `chat-session.fs` dynamic buffers.) |
| **Legacy single-turn format buffer** | `src/generation-common.fs:6` | `16384 constant GEN-FMT-CAP` (`cgen-fmt-buf` in `cgen-alloc`) | Only affects legacy `generate-chat-cached` (`src/generate-cached.fs`), not `chat-build-alloc`, but limits legacy CLI/test paths above 16 KiB. |
| **Qwen3.5 KV reset cost** | `src/qwen35-block.fs:504–511` | `q35-kv-reset` zeros the **entire allocated capacity** (`q35-n-full @ q35-kv-layer-bytes * 2`) rather than only `old-len` populated slots (unlike `src/kv-cache.fs:253–260`). | At `16384` tokens on 27B (`2.00 GiB` KV), every replay (`prefix-mismatch`, `empty-state`) would `memset` **2.00 GiB** unnecessarily! |
| **Gforth `allocate` / cell arithmetic** | `src/qwen35-block.fs:498, 558`, `src/generate-cached.fs:161–164` | 64-bit Gforth cells; checked arithmetic already guards overflow in `chat-session.fs`; `q35-kv-layer-bytes` at 16K on 27B is `16384 * 1024 * 4 = 64 MiB` per layer (`1.0 GiB` K + `1.0 GiB` V = `2.0 GiB` total), well within 64-bit `allocate`. | Safe on 64-bit macOS, though `q35-alloc-inner` should ensure total-bytes accounting doesn't overflow if ever pushed to 64K+. |

---

## 2. Verified Memory Sizing Table (FP32 KV Cache + Fixed Working Set)

Derived directly from GGUF metadata and `src/qwen35-block.fs` / `src/qwen35-model.fs` / `src/kv-cache.fs` formulas (verified against measured `engine_bytes` on Qwen3.8-27B at `context=512`: `224,053,248 B` and `context=2048`: `425,410,560 B`, delta `131,092 B/tok`):

| Model | GGUF `context_length` | KV Formula (`n_full * 2 * n_kv * hd * 4`) | KV + Per-Token Overhead | Engine Working Set @ `4096` | Engine Working Set @ `8192` | Engine Working Set @ `16384` | Engine Working Set @ `32768` |
|---|---|---|---|---|---|---|---|
| **SmolLM2-135M** (`llama`) | `8,192` | `30 * 2 * 3 * 64 * 4` = **46,080 B/tok** | ~46,100 B/tok | ~180 MiB KV | ~360 MiB KV (GGUF max) | *Unsupported (> 8,192 GGUF ctx)* | *Unsupported* |
| **Qwen3.5-0.8B** (`qwen35`) | `262,144` | `6 * 2 * 2 * 256 * 4` = **24,576 B/tok** | 24,596 B/tok (+ ~16.5 MiB fixed) | ~112 MiB | ~208 MiB | ~401 MiB | ~787 MiB |
| **Qwen3.8-27B** (`qwen35`) | `262,144` | `16 * 2 * 4 * 256 * 4` = **131,072 B/tok** | 131,092 B/tok (+ ~156.9 MiB fixed) | ~681 MiB | ~1,194 MiB (~1.17 GiB) | **~2,218 MiB (~2.17 GiB)** | **~4,266 MiB (~4.17 GiB)** |

*(Note: On Qwen3.8-27B, total process RSS also includes ~28 GiB of mmap'd GGUF weights. On a 64 GiB+ Apple Silicon host, 16K–32K FP32 KV fits comfortably in RAM; however, attention compute is still O(L) per decode step and O(L^2) across full prefill.)*

---

## 3. Conclusion: Can We Just Raise `4096`?

**No.** Simply increasing `4096` in `api.fs` and `CGEN-MAX-CONTEXT` would fail immediately on real `> 4096`-token SillyTavern prompts because:
1. **`src/tokenizer.fs` (`TOK-MAX-INPUT = 16384` bytes)** rejects any prompt larger than 16 KiB (~4,200 tokens), making a 16K context unusable for text conversations.
2. **`src/kv-cache.fs`** hard-caps Llama models at 4096 while SmolLM2's GGUF metadata caps at 8192 (`cgen-alloc` must respect `arch-model-context` / per-architecture ceilings rather than sharing one 4096 constant).
3. **`q35-kv-reset`** would memset multiple GiB on every replay unless narrowed to populated slots (`old-len`), degrading interactive TTFT even more.
4. **Prompt-processing latency** on `Qwen3.8-27B` is currently `~5–6 tok/s` (`~53–70 s` for ~350 tokens). At 8K–16K tokens without faster prefill (GEMM tiling / SIMD / Metal), initial character-card prefill would take tens of minutes.

---

## 4. Recommended Next Assignment (`010C.2` / Larger-Context & Tokenizer Scaling)

1. **Dynamic / growable tokenizer scratch in `src/tokenizer.fs` & `src/tokenizer-qwen35.fs`**: Replace fixed `16384`-byte `TOK-MAX-INPUT` buffers (`pt-cp`, `pt-off`, `pt-end`, `pt-fl`) with bounded growable or chunk-encoded span buffers (or configurable cap up to e.g. `1 MiB` on demand, freeing cleanly in `tok-free`), plus dynamic `qc-content` in `tools/server/api.fs` and `GEN-FMT-CAP` review.
2. **Per-architecture context ceiling in `cgen-alloc`, `api.fs`, `cli.fs`**: Replace hardcoded `4096` with `min(model_metadata_context, configured_safe_ceiling)` (e.g., up to `16384` or `32768` for `qwen35`, `8192` for `llama` bounded by `model-ctx-len`), while retaining `--context` default at `2048` so small-RAM setups stay safe.
3. **Narrow `q35-kv-reset` to populated slots (`old-len`)**: Match `kv-reset` in `src/kv-cache.fs` (`q35-kv-len-v @` before zeroing) so replays at 16K–32K do not zero gigabytes of unused KV slots.
4. **Add bounded 8K/16K allocation, tokenization, and numerical equivalence tests** (and pair with prefill acceleration work in the performance track so 8K–16K prompts prefill at practical speeds on 27B).
