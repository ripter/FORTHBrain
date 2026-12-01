# Dependency Map — Experiment 009A

The map distinguishes code that is genuinely platform-independent from code that
depends on the Gforth runtime, POSIX/desktop facilities, Apple tooling, ARM64
instructions, 64-bit cells, or the SmolLM2 model shape. "Written in Forth" is not
treated as automatically portable.

## 1. Platform-independent numerical core (portable Forth)

| Component | File | Notes |
|---|---|---|
| FP32 dot product | `src/dot-product.fs` | Contiguous FP32 buffers; binary64 accumulation on the Forth FP stack. |
| Q4_0 × Q8_0 block/dot | `src/q4_0-q8_0.fs` | Block layouts, FP16 scale decode, portable dot. |
| FP16 conversion, Q8_0/Q8_1 quantization, Q4_1 × Q8_1 dot/GEMV, Q8_0 scalar GEMV | `src/quantize.fs` | Portable Forth; defines DEFER boundaries. |
| RMSNorm, RoPE, softmax, SwiGLU, residual add, portable attention | `src/nn-ops.fs` | Pure Forth numerical primitives and DEFER boundaries. |
| GGUF parsing | `src/gguf.fs` | Pure parsing over supplied memory; brain mapping is separate. |
| Tokenizer/BPE | `src/tokenizer.fs` | Pure Forth text processing, but currently requires `brain.fs` for metadata. |
| Sampler | `src/sampler.fs` | Small pure Forth sampling logic. |

These components do not require NEON, libcc, Apple dylibs, or POSIX threads. They
still assume Gforth's Forth dialect, 64-bit cells, and Gforth floating-point
behavior unless ported.

## 2. Runtime adapters (Gforth-specific)

| Dependency | Where | Impact |
|---|---|---|
| Gforth locals `{ ... }`, `Value`, `Defer`/`is`/`action-of` | throughout `src/` | Standard Forth DEFER is used where possible; locals syntax is Gforth-specific. |
| `utime`, `open-file`/`read-line`/`write-file`, `search`, `compare` | profiling, profiles, catalog | Gforth runtime facilities. |
| `libcc` foreign-function bindings | `src/arm64/bind*.fs` | Gforth-specific ABI wrapper generator; not portable to zeptoforth. |
| `unix/mmap.fs` | `src/brain.fs` | Memory-maps a GGUF file. |
| `unix/pthread.fs`, mutex/cond/atomics | `src/parallel-gemv-q4_0-q8_0.fs` | POSIX threading and synchronization. |
| `set-dir`/`get-dir` | backend loader (experiment 009A) | Used to make package dependency paths deterministic; still a Gforth/POSIX assumption. |
| Command execution (`system`) | hardware/backend identity | macOS/Unix shell facilities. |

## 3. Hardware-specific implementations

| Component | Files | Requirements |
|---|---|---|
| Q4_0/Q8_0/Q4_1 GEMV and quantizers | `src/arm64/generate-*.fs`, `src/arm64/bind-*.fs` | ARM64 NEON/SDOT, Darwin ABI, `libcc`, compiled dylibs in `build/`. |
| Cached attention stages/GQA-3 | `src/arm64/generate-attn-cached.fs`, `src/kv-cache-native.fs` | ARM64 NEON, 64-byte head dimension for GQA-3, libcc. |
| Persistent worker pool | `src/parallel-gemv-q4_0-q8_0.fs` | POSIX pthreads, Gforth thread support, 64-bit atomics. |

## 4. Apple-specific build/runtime assumptions

- `bench/build*.sh` use Apple Clang, `-arch arm64`, `-dynamiclib`, `.dylib`,
  `objdump`, macOS SDK/linker conventions.
- Native libraries are located through `FORTHBRAIN_LIBDIR` and loaded by libcc.
- Apple Silicon NEON/SDOT instruction availability is assumed on the tested host;
  no runtime instruction probe is performed beyond architecture/OS checks.
- The model is memory-mapped from a local filesystem at `build/models/...`.

## 5. Cell width, floating point, and memory

- Cell width: 64-bit in the tested Gforth build; several assembly paths and
  pointer arithmetic assume 64-bit cells/addresses.
- Floating point: tensor storage is binary32; Gforth FP stack calculations are
  binary64; FP16 is encoded/decoded explicitly.
- Desktop assumptions: multi-hundred-MB mapped GGUF, large KV caches, filesystem
  access, and enough RAM for Float32 buffers. These do not transfer to
  microcontrollers.

## 6. SmolLM2/model-shape assumptions

- `model-forward`/`kv-cache` assume a Llama-family GGUF.
- Tests and tuning workloads use SmolLM2-135M dimensions: 30 blocks, d_model 576,
  d_ff 1536, 9 query / 3 KV heads, head dim 64, vocab 49,152, context 8,192.
- The autotuner's representative workload names and sizes encode these dims; the
  backend contract itself is dimension-agnostic but the current tuning policy is
  model-specific.

## 7. What modularity changed in 009A

- Added `src/backends.fs`: metadata discovery, compatibility checking, selective
  source loading, and a candidate-contract registry.
- Added declarative package metadata under `backends/` and `examples/backends/`.
- Moved candidate enumeration in `src/autotune.fs` from hardcoded word lists to
  registry discovery. Worker counts remain execution policy, not a backend.
- The neural core (`model-forward`, `kv-cache`, DEFER boundaries) was not rewritten
  or moved. Its existing Gforth/POSIX/Apple dependencies remain explicit.
- Autotuning is optional: backend catalog + Apple package can run inference with
  no `src/autotune.fs`, as demonstrated in `tests/backend-no-autotune.fs`.
