# Recommended Runtime Configuration — Post-009I.4D (Apple M3 Max, 128 GB)

## 1. Validated Fastest Configuration

Across all tested candidate batch sizes (`1, 2, 4, 8, 16`), **batch size `8` (`/batch 8` or `FORTHBRAIN_BATCH_SIZE=8`)** paired with incremental conversation reuse (`state_reuse=on`, default) and the Experiment 009I.4A optimal worker counts (`10` workers on `Qwen3.8-27B`, `8` workers on `Qwen3.5-0.8B`) provides the best latency, throughput, and scratch efficiency:
- **`Qwen3.8-27B` (`10` workers, `B = 8`):**
  - Prompt prefill improves from **`3.98–3.99 tok/s`** (`B = 1`) to **`13.11–14.05 tok/s` (`3.29x–3.52x` faster)** — **`1.73x` faster than pinned 10-thread `llama.cpp` CPU repacked (`8.12 tok/s`)** and **`2.02x` faster than `llama.cpp` zero-copy `mmap` (`6.95 tok/s`)**.
  - Sustained single-token decode remains **`3.65–3.69 tok/s`** (`0%` regression, **`1.46x` faster** than 10-thread `llama.cpp` CPU `2.51 tok/s`).
  - Batch scratch allocation is **`2,477,568` bytes (`2.36 MiB`, `< 0.01%` of `29.77 GB` RSS)**. (`B = 16` adds less than `2.4%` prefill throughput while doubling batch scratch to `4.73 MiB`.)
- **`Qwen3.5-0.8B` (`8` workers, `B = 8`):**
  - Prompt prefill improves from **`109.51–114.74 tok/s`** (`B = 1`) to **`172.34–183.36 tok/s` (`1.57x–1.63x` faster)** with **`610,304` bytes (`596 KiB`)** of batch scratch and unchanged **`68.5–72.5 tok/s`** decode.
- **Conservative Fallback:**
  - Out-of-the-box default remains sequential (`batch_size = 1`, `0` bytes extra batch scratch) when `FORTHBRAIN_BATCH_SIZE` is unset. Switch dynamically at any time via `/batch 8` vs `/batch seq` (`/batch 1`).

---

## 2. Exact Interactive CLI Launch Instructions

### A. `Qwen3.8-27B` (`10` workers + `B = 8` batched prefill + incremental reuse)

```sh
sh tools/cli/ensure-gforth-libcc.sh
FORTHBRAIN_LIBDIR="$PWD/build" \
XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
FORTHBRAIN_WORKERS=10 \
FORTHBRAIN_BATCH_SIZE=8 \
gforth-fast cli.fs
```

Inside the CLI session:
```text
/context 2048
/load-experimental-27b /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
/thinking off
/stats on
```

To compare batched vs sequential prefill interactively in the same session:
```text
/batch 8      # batched prefill (8 tokens per weight pass)
/batch seq    # conservative sequential prefill fallback (batch_size = 1)
/reuse on     # exact-prefix incremental conversation reuse (default)
```

### B. `Qwen3.5-0.8B` (`8` workers + `B = 8` batched prefill)

```sh
sh tools/cli/ensure-gforth-libcc.sh
FORTHBRAIN_LIBDIR="$PWD/build" \
XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
FORTHBRAIN_WORKERS=8 \
FORTHBRAIN_BATCH_SIZE=8 \
gforth-fast cli.fs
```

Inside the CLI session:
```text
/load qwen35-0.8b
/thinking off
/stats on
```

---

## 3. Programmatic Forth Engine Configuration (`forthbrain.fs`)

```forth
require forthbrain.fs

fb-use-native
10 fb-set-workers
8  fb-set-batch-size          \ 1 = sequential, 8 = recommended batched prefill
true fb-set-state-reuse

s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
2048 fb-open-experimental-27b
```
