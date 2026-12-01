# Dependency Map — Experiment 009A.1

## Corrected core dependency graph

### Portable neural core (no Apple numerical libraries)

```
model-forward.fs
  -> transformer-block.fs
       -> brain.fs            (Gforth file/mmap adapter)
            -> gguf.fs
            -> interactive-gemv.fs
                 -> q4_0-q8_0.fs (portable dot)
                 -> pool-state.fs (zero placeholders only)
       -> quantize.fs          (portable Q8/Q4_1 math)
       -> nn-ops.fs            (portable RMSNorm/RoPE/softmax/SwiGLU/attention)
  -> model-portable.fs         (portable selector defaults)
```

`kv-cache.fs` now adds the persistent FP32 cache and portable cached attention
without importing `kv-cache-native.fs`. `generate-cached.fs` / tokenizer / sampler
therefore run on the portable core.

`src/backends.fs` is independent of the model core and does not import natives.
`src/autotune.fs` is optional and is not part of the core.

### Optional native/parallel modules

```
model-native.fs
  -> model-portable.fs
  -> interactive-parallel.fs
       -> parallel-gemv-q4_0-q8_0.fs (POSIX pthreads)
       -> gemv-q4_0-q8_0.fs           (ARM64 bindings)
  -> arm64 bindings (libcc, NEON/SDOT, dylib)
kv-cache-native.fs
  -> kv-cache.fs, model-native.fs, ARM64 cached-attention bindings
```

These are loaded only when the native backend is selected/available.

### Default-backend policy

`model-forward.fs` keeps the core portable by default. If
`FORTHBRAIN_LIBDIR` is set and `FORTHBRAIN_PORTABLE_CORE` is not `1`, it
conditionally `require`s the existing `model-native.fs`. `kv-cache.fs` then
conditionally requires `kv-cache-native.fs` when `native-backend-active` is set.
This preserves historical native defaults on the tested host without making them
a dependency of the portable core. In an isolated/portable environment, neither
native module is loaded.

## Remaining dependencies

| Category | Requirement |
|---|---|
| Standalone portable numerical operations | Gforth, 64-bit cells, Gforth FP stack (binary64 reductions), binary32 tensor buffers. No native libs/threads. |
| Complete portable language-model execution | Above plus Gforth file I/O, `unix/mmap.fs` for the GGUF, tokenizer/sampler, dynamic allocation for model/KV/scratch, `utime`. |
| Native accelerated execution | Apple ARM64 NEON/SDOT, libcc, Darwin dylib ABI, optional POSIX pthread worker pool. |
| Optional autotuning/benchmarking | Native or portable registry candidates, workload preparation, timing, profiles; not required for inference. |

## What was removed from mandatory core loading

- `model-forward.fs`: removed mandatory `require model-native.fs`.
- `brain.fs`/`interactive-gemv.fs`: removed `require parallel-gemv...`; Q4 default
  is the portable scalar row loop; quiescent check is a DEFER with a no-op default.
- `kv-cache.fs`: removed mandatory `require kv-cache-native.fs`.
- `model-native.fs`: portable selector moved to `model-portable.fs`; native file is
  optional.
- `kv-cache-native.fs`: native attention is optional and loaded only for the native
  path.
- Worker-pool state variables moved to `pool-state.fs` with portable zero defaults.

## Runtime boundaries / non-claims

- Gforth-specific locals, DEFER/IS, file I/O, `utime`, `set-dir/get-dir`, libcc,
  mmap and pthread usage remain.
- 64-bit cells/pointers remain assumed.
- SmolLM2/Llama GGUF assumptions remain in model execution and tuning workloads.
- No Raspberry Pi, zeptoforth, GPU, or cross-runtime compatibility is claimed.
