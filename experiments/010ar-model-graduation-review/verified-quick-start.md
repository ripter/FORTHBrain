# 010A.R — Verified quick start

Every command sequence below was **executed and verified** during this review on
an Apple M3 Max (macOS, Gforth 1.0.2 arm64, existing native `build/` dylibs).
No experimental model-loading command is required anywhere.

## 0. Prerequisites and environment

### Build preparation

The native backend must already be built. `build/` in this checkout contains 30
dylibs including `libforth_r002_strict_bf16.dylib` and
`libforth_r002_strict_f16.dylib`, so **no rebuild was needed for this review**.
If `build/` is empty or stale, build the full native set from the repository
root:

```sh
cd ~/dev/FORTHBrain
sh bench/build-all.sh
```

(`backends/apple-arm64/build.sh` builds only the FP16/BF16/recurrent subset; the
full quantized and cached-attention set requires `bench/build-all.sh`.)

### Required environment

```sh
cd ~/dev/FORTHBrain
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1
```

- `FORTHBRAIN_LIBDIR` — where the engine looks for the native libraries. Without
  it the CLI falls back to portable execution and prints a warning.
- `XDG_CACHE_HOME` — a writable project-local Gforth `libcc` cache. Gforth may
  print a one-time `libcc` cache notice before the CLI starts; that notice comes
  from Gforth's ABI wrapper cache, not from a failed model load.
- `OPENBLAS_NUM_THREADS=1` — keeps the reference drivers single-threaded.
- `TERM` — use `xterm-256color` for the styled CLI (verified). `dumb` also works
  for scripted use.

### Model paths

| Model | Default path | Override |
|---|---|---|
| SmolLM2-135M | `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` | — |
| Qwen3.5-0.8B | `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` | `FORTHBRAIN_QWEN35_08B` |
| Qwen3.8-27B | `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` | `FORTHBRAIN_QWEN38_27B` |

Named shortcuts `/load smollm2`, `/load qwen35-0.8b` and `/load qwen35-27b`
resolve to these. A full GGUF path also works and is architecture-agnostic —
the loader reads `general.architecture` from the file, never the file name
(independently verified with a misnamed file).

## 1. Start the CLI

```sh
gforth-fast cli.fs
```

Use `gforth cli.fs` if `gforth-fast` is unavailable. The CLI starts without a
Brain and presents an `fb>` prompt. `/help` lists commands; `/quit` exits.

## 2. Qwen3.8-27B — full session through `/load`

```text
fb> /load /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
fb> /workers 10
fb> /batch 8
fb> /max-tokens 8
fb> /temperature 0
fb> /thinking off
fb> /strict 10
fb> /stats on
fb> Hi
fb> /info
fb> /quit
```

Verified output (abridged):

```text
model loaded: /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
fb_loaded=1  model=Qwen3.8-27B arch=qwen35 config=qwen35-27b class=supported
  layers=64  width=5120  vocab=248320  context=262144  cache=0 /2048  exec=0
  params=unknown  quant=f32=360 q8_0=453 bf16=53  work=425410560 B
support: supported  limitations: text trunk only (the trailing MTP block and
  vision tensors are not executed); large footprint (about 28 GiB process RSS on
  the tested host, mostly mmap); native decode about 1 token/s on the tested
  M3 Max; validated at 10 workers; keep workloads bounded
profile: precision  backend: NATIVE / NEON  workers: 1   batch: 1

fb> Hi
prompt: 13 tokens
Hello! How can I help you today
stats: prompt_tokens=13 reused=0 new_prompt=13 replay=full(empty-state) batch=8/8
  tokenize=0.0001s prefill=15.02s prefill_rate=0.87/s ttft=15.02s
  generated=8 decode=2.69s decode_rate=2.60/s engine_total=17.71s stop=max_tokens
```

Notes:

- `/strict 10` is optional. It selects the qualified strict-parity BF16/FP16
  kernels at 10 workers. Independently verified to be **byte-identical** to the
  incumbent bindings on complete logit vectors, with production batch
  eligibility preserved (`eff=8 fb=none`). Omit it to keep the stock defaults.
- `/strict` (no argument) selects the single-worker strict form.
- `/portable` or `/native` returns to the stock binding families and clears the
  strict selection.
- `/workers N` while strict is active re-applies the strict selection at the new
  count.
- The 27B is a **text trunk only** model: the trailing MTP block and the vision
  tensors are not executed. Keep workloads bounded; on this host a 13-token
  prompt plus 8 generated tokens took 17.7 s end to end.

## 3. Qwen3.5-0.8B — lightweight equivalent

```text
fb> /context 2048
fb> /load /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
fb> /workers 8
fb> /batch 8
fb> /max-tokens 8
fb> /temperature 0
fb> /stats on
fb> Hi
fb> /info
fb> /unload
fb> /quit
```

Verified output (abridged):

```text
model loaded: /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
fb_loaded=1  model=Qwen3.5-0.8B arch=qwen35 config=qwen35-0.8b class=supported
  layers=24  width=1024  vocab=248320  context=262144  cache=0 /2048  exec=0
  params=unknown  quant=f32=133 f16=94 q8_0=93  work=70582272 B
support: supported  limitations: validated on the recorded
  Qwen3.5-0.8B-UD-Q8_K_XL GGUF; the reference profile is portable-only;
  batched prefill validated to effective batch 8 at 8 workers

fb> Hi
prompt: 13 tokens
Hello! How can I help you today
stats: prompt_tokens=13 reused=0 new_prompt=13 replay=full(empty-state) batch=8/8
  tokenize=0.0000s prefill=0.11s prefill_rate=122.53/s ttft=0.11s
  generated=8 decode=0.14s decode_rate=50.87/s engine_total=0.24s stop=max_tokens
```

The 0.8B is the fast iteration model: 0.24 s engine total for the same turn.

## 4. SmolLM2-135M — smallest, sequential prefill only

```text
fb> /load smollm2
fb> /temperature 0
fb> /max-tokens 24
fb> Hello
fb> /info
fb> /unload
fb> /quit
```

`class=supported config=smollm2-135m`, 30 layers, width 576, vocab 49152,
`quant=f32=61 q4_0=207 q4_1=3 q8_0=1`, `work=188802084 B`. Requesting
`/batch N` falls back to sequential per-token prefill for this configuration
(documented limitation).

## 5. Runtime limitations to know

- **One architecture package per process.** Loading a `qwen35` model after a
  `llama` model (or vice versa) is refused with
  `arch: one architecture per process; restart to load a different Brain`, and
  the loaded model is preserved. Replacement *within* a package works
  in-process (27B → 0.8B verified). Start a fresh CLI process to switch
  packages.
- **`/context N` applies at the next `/load`.** It does not resize a loaded
  Brain.
- **Working-set figures are capacity dependent.** `fb-model-bytes` /
  `work=` is the engine-allocated state + scratch + batch scratch and excludes
  the mmap'd weight file. For the 27B it is 165,324,032 B at capacity 64 and
  425,410,560 B at capacity 2048 (the default). The 010A
  `supported-model-matrix.md` mislabels the 27B figure as a capacity-2048 value
  — see finding F3 in `REPORT.md`.
- **Parameter count is unknown** for all three recorded models
  (`general.parameter_count` is absent); `/info` prints `params=unknown`.
- **`/strict` requires native execution** and refuses while
  `/profile reference` is active.
- **`/ops` verifies the strict selection only in the single-worker form.** In
  the pooled form (`/strict N`, N>1) the contract token names are identical for
  the strict and incumbent pools (`f16=pool-gemv-f16 bf16=pool-gemv-bf16`);
  only the live pool kernel xts differ. See finding F4.
- **A file with valid metadata but unusable tensors passes the pre-flight.**
  `/load` on such a file reports `load failed: brain: metadata index out of
  range`. Loading still fails closed and leaves the CLI usable. See finding F2.
- **Historical unresolved limitations** carried forward by 010A and not
  reopened: the intermittent worker-slice mismatch, and the wider-module native
  SIGILL limitation. Both remain documented as unresolved.
- **A cold `libcc` cache** can leave ambient stack garbage at require time;
  the durable test scripts purge both stacks. This is test hygiene, not engine
  behavior.
