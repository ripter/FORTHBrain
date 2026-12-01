# Experiment 009A.1 — Backend-Independent Neural Execution

**Starting commit:** `f0fc0b401fbd0b5dd059f01068e4d69000ee7f3e`  
**Scope:** Remove mandatory Apple numerical implementation imports from complete
portable model execution; preserve optional native execution and autotuning.

**Result: complete portable reference-model execution works without Apple native
numerical libraries.** The isolated test contains only copied Forth source, the
reference Brain symlink, Gforth, and the Python oracle—no `build/*.dylib` and no
`libforth*` artifacts—and successfully opens the GGUF, tokenizes, runs all 30
transformer blocks, populates an FP32 KV cache, incrementally decodes, samples,
observes/intervenes on activations, restores baseline behavior, and matches the
Python oracle exactly (`max_abs_error = 0.0`, argmax match).

## Dependency correction

The mandatory native chain was:

```
model-forward -> model-native -> ARM64 bindings
brain -> interactive-gemv -> parallel-gemv -> ARM64 bindings
kv-cache -> kv-cache-native -> ARM64 attention bindings
```

Changes:

- `model-forward.fs` now requires `model-portable.fs`, not `model-native.fs`.
- `interactive-gemv.fs` no longer requires the parallel/native GEMV module; it
  defines a portable Q4 row loop (`gemv-q4-q8-scalar`) and a no-op quiescent
  DEFER default.
- Parallel worker integration moved to optional `interactive-parallel.fs`; pool
  state placeholders live in `pool-state.fs`.
- Portable selectors moved to `model-portable.fs`; `model-native.fs` remains the
  optional Apple implementation.
- `kv-cache.fs` no longer requires `kv-cache-native.fs`; native attention is
  conditionally loaded only when the native path is active.
- Native/portable module loads are guarded so duplicate relative/absolute module
  inclusion cannot reset deferred words, variables, or active call sites.
- Existing native defaults are preserved by an explicit conditional policy:
  `model-forward` loads `model-native` only when `FORTHBRAIN_LIBDIR` is set and
  `FORTHBRAIN_PORTABLE_CORE` is not `1`; `kv-cache` then loads native attention.
  This is a runtime default policy, not a core dependency.

No neural execution was duplicated and no hardware branch was added to the
transformer/attention math.

## Isolated independence verification

`tests/test_backend_independent_009a1.py` creates a temporary tree with copied
`src/`, the portable test, Python oracle files, and a model symlink. It has no
native libraries, unsets `FORTHBRAIN_LIBDIR`, uses a private Gforth cache, and
asserts no `*.dylib`/`libforth*` artifacts exist.

Observed complete portable path:

- prompt token IDs `[504,3575,282,4649,314]`
- 30 transformer blocks + FP32 KV cache + incremental decode
- generated token IDs `[260,3575]`
- activation observation buffer 184,320 bytes
- intervention applied; restored baseline token sequence exactly
- oracle `max_abs_error 0.0`, argmax match, allclose true

Portable configuration: `gemv-q4-q8-scalar`, scalar Q8_0/Q4_1 GEMV, scalar
quantizers, `causal-gqa-attn-cached-f32`.

## Native preservation and backend loading

A separate session starts portable, explicitly loads `apple-arm64`, and verifies:

- registration does **not** change active Q4/attention ops;
- `forthbrain-use-native` selects fused4/fused2/NEON attention;
- native cached generation works after explicit cache reset;
- `forthbrain-use-portable` restores the portable ops and reproduces the portable
  baseline token sequence exactly.

Native operations observed: `gemv-q4-q8-forth-fused4`,
`gemv-q8_0-q8_0-forth-fused2`, `gemv-q4_1-q8_1-forth-fused2`,
`quantize-f32>q8_0-forth-neon`, `causal-gqa-attn-cached-neon-stages`.

## Tests

- Focused 009A.1: **5/5 passed**.
- Combined focused + existing regressions: **23/23 passed**, no tolerances relaxed.
  Covers isolated portable execution, oracle agreement, native/portable switching,
  backend modularity, autotuning, Q8_1 boundaries, portable selectors/cache,
  activation interventions, KV cache correctness, transformer primitives,
  Q4_1/Q8_1 kernels and native quantizers.
- All **348** previous archive files unchanged at the starting commit
  (manifest `77a75e60fd83f4d48eb96d686b52d9df201fcd51695732db1946a7eb4a23c69b`).

## Performance

Native inference after the split (16-token prompt, 8 cached decode steps):
**prefill 50,212 µs**, **decode 26,420 µs**, **total 76,632 µs**, versus the 009
baseline 51,528 / 26,866 / 78,394 µs — about 2.3% difference, consistent with run
noise. No meaningful native regression.

Portable complete execution is correctness-focused and much slower; the point is
independence, not portable speed.

## Preserved negative optimization result

Experiment 009's autotuned configuration remains **20.5% slower** than the static
native default (94,436 µs vs 78,394 µs total). 009A.1 did not rerun or rewrite it.

## Remaining dependencies and non-claims

- Gforth-specific words, 64-bit cells, binary64 Gforth FP reductions, file/mmap
  I/O, allocation, timing, and POSIX facilities remain.
- Native execution still requires Apple ARM64 NEON/SDOT, libcc, Darwin dylibs, and
  optionally POSIX pthreads.
- SmolLM2/Llama GGUF assumptions remain in model and tuning workloads.
- No Raspberry Pi, zeptoforth, GPU, or cross-runtime compatibility is claimed.
- No executable backend unloading is implemented or claimed.

**Model used:** `openrouter/deepseek/deepseek-v4.1-flash-1017`. No Anthropic models.
No push or publication.
