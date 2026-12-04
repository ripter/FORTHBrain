# Recommended Runtime Configuration — Experiment 009I.4A

## 1. Fastest Validated Configuration for `Qwen3.8-27B` on Apple M3 Max

- **Forth runtime:** **`gforth-fast`** (`Gforth 1.0.2 arm64` — `3.5x–4.7x` faster than `gforth` on remaining portable elementwise/norm/sampling loops).
- **Numerical profile:** **`precision`** (default IEEE binary64-accumulated native precision).
- **Hardware backend:** **`native`** (`backends/apple-arm64`, Forth-authored ARM64 NEON + SDOT kernels + worker-pool SSM DeltaNet & causal conv).
- **Worker count:** **`10` workers** (`/workers 10` or `FORTHBRAIN_WORKERS=10`).
  - *Why 10 instead of 12 or 16:* Apple M3 Max has **12 Performance cores** (two 6-core L2 clusters) and **4 Efficiency cores**. `10` workers saturate ~92% of the CPU's physical `127.15 GB/s` DRAM read port while leaving **2 Performance cores** free for macOS WindowServer/terminal/background threads, avoiding barrier straggler stalls (`277.1 ms/tok` at `10w` vs `283.2 ms/tok` at `12w` and `304.5 ms/tok` at `16w`).
- **Context capacity:** **`128`–`512`** for short multi-turn chat (`~29.75 GB` RSS), or **`2048`** (default, `~30.00 GB` RSS) for longer conversations.
- **Chat thinking mode:** **`/thinking off`** for responsive direct answers (`<think>\n\n</think>\n\n`), or `/thinking on` with higher `/max-tokens` when explicit chain-of-thought reasoning is desired.

### Exact Interactive CLI Launch Commands (`Qwen3.8-27B`)

Run from the repository root (`/Users/<user>/dev/FORTHBrain`):

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export FORTHBRAIN_WORKERS=10

gforth-fast cli.fs
```

Then at the `fb>` prompt:

```text
/context 256
/load-experimental-27b /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
/thinking off
/max-tokens 64
Hi
```

*(You can also omit `FORTHBRAIN_WORKERS=10` in the shell and type `/workers 10` directly inside the CLI before or after loading the Brain; `/workers` supports Tab/Enter autocomplete and persists across `/profile` switches and reloads.)*

### Measured Experience (`Qwen3.8-27B`, Warm Unified Memory)

- **Model load time:** **`~0.07–0.08 s`** (`72–80 ms`; note the very first forward pass of a fresh process incurs a one-time `~0.6 s` soft page-table fault warmup at 10 workers).
- **Prompt processing throughput:** **`3.88–3.94 tokens/s`** (`~3.33 s` TTFT for a 13-token `"Hi"` turn; `~13.95 s` TTFT for a 55-token technical prompt).
- **Sustained decode throughput:** **`3.61–3.63 tokens/s`** (`275–277 ms/token`).
- **Process memory:** **`29.75 GB` (`27.71 GiB`) max RSS** (`cap=128`) to **`30.00 GB` (`27.94 GiB`)** (`cap=2048`); macOS peak dirty memory footprint **`~225 MB`** (`cap=128`) to **`~475 MB`** (`cap=2048`).

---

## 2. Fastest Validated Configuration for `Qwen3.5-0.8B` on Apple M3 Max

- **Forth runtime:** **`gforth-fast`**
- **Numerical profile:** **`precision`**
- **Hardware backend:** **`native`**
- **Worker count:** **`8` workers** (`/workers 8` or `FORTHBRAIN_WORKERS=8`; `6` workers is within `~8%` if keeping execution confined to a single 6-P-core L2 cluster is preferred).

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export FORTHBRAIN_WORKERS=8

gforth-fast cli.fs
```

At `fb>`:

```text
/load qwen35-0.8b
/max-tokens 64
Hi
```

### Measured Experience (`Qwen3.5-0.8B`, Warm Unified Memory)

- **Model load time:** **`~0.06 s`** (`63 ms`).
- **Prompt processing throughput:** **`108.6–111.4 tokens/s`** (`~0.12 s` TTFT for `"Hi"`, `~0.49 s` TTFT for 55 tokens).
- **Sustained decode throughput:** **`71.2 tokens/s`** (`14.05 ms/token` including sampling; `76.5 tokens/s` / `13.07 ms/token` forward-only).
- **Process memory:** **`1.25 GB` max RSS** (`cap=128`) to **`1.29 GB`** (`cap=2048`).

---

## 3. Embeddable Engine Configuration (`forthbrain.fs` without CLI)

Applications embedding `forthbrain.fs` directly can select the exact same configuration in three lines of Forth:

```forth
require forthbrain.fs
fb-use-native
10 fb-set-workers
s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 256 fb-open-experimental-27b
```
