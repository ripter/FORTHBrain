# Architecture review

## Execution provenance

The inspected execution path is centered on Forth rather than an external inference library:

1. `src/gguf.fs` and `src/brain.fs` parse metadata and bind read-only mapped model weights. Gforth's `unix/mmap.fs` and the operating system provide the mapping; this is interoperability infrastructure, not a numerical inference kernel.
2. `src/tokenizer.fs`, `src/sampler.fs`, `src/generate.fs`, and `src/generate-cached.fs` implement tokenization, sampling and generation control in Forth, within the explicitly supported SmolLM2/GPT-2 configuration.
3. `src/model-forward.fs`, `src/transformer-block.fs`, and `src/kv-cache.fs` implement model/block order, cache writes, causal attention orchestration, and token-to-logit execution in Forth. `src/nn-ops.fs`, `src/quantize.fs`, `src/q4_0-q8_0.fs` and the GEMV words supply portable numerical operations.
4. `src/arm64/generate-*.fs` emit AArch64 assembly which Clang assembles and links. The relevant `src/arm64/bind-*.fs` call these Forth-authored libraries through Gforth libcc ABI glue. This is Forth-authored native machine code, not ordinary portable Forth execution.
5. `src/parallel-gemv-q4_0-q8_0.fs` implements partitioning and worker-pool control in Forth, using Gforth/POSIX pthreads and atomics as infrastructure. No GPU path was reviewed or used.
6. `src/act-probe.fs` wraps deferred cached-block and SwiGLU operations. It edits transient FP32 activations before the down projection; it does not edit mapped weights. The wrapper is installed only when requested.

The representative clean-built `libforth_q4q8.dylib`, `libforth_quantize.dylib`, and `libforth_attn_cached.dylib` depend on the macOS system library, not GGML/llama.cpp (`otool -L`). This is corroborating evidence, not a full call-graph or code-provenance proof. `reference/*.c`, the pinned GGML/llama.cpp libraries, and the `tests/` Python implementations are separate competitors/oracles; `bench/run-activation-research.py` is Python experimental orchestration and statistical analysis, not the Forth model implementation.

## Interactive boundaries and limits

`DEFER`/`IS` expose replacement points, including GEMV, normalization, RoPE, SwiGLU, cached attention, cached block and sampler. The existing `examples/repl-demo.fs` was checked by all three `test_interactive_gemv` tests; a caller compiled before replacement observed the replacement and later restoration. `examples/activation-research-demo.fs` ran in one Gforth session, observed layer 22 element 75, swept an intervention, and reproduced its baseline logit difference after restoring; `test_act_probe.py` independently checked full-logit identity and the Python intervention oracle.

Cache signatures track selected execution tokens and model generation. A custom word whose *internal mutable variable* changes without changing its execution token cannot be automatically detected: explicit `kv-invalidate` and reset/rebuild are required, as already documented in `experiments/007c-kv-cache/cache-validity-policy.md`. Built-in activation mutators explicitly invalidate the cache. Do not generalize that guarantee to arbitrary user-defined mutable operations.

The claim that “portable” describes the complete runtime is too broad: Gforth extensions, libcc, POSIX/macOS services and ARM64-specific assembly are dependencies of the observed native configuration. Portable Forth reference algorithms exist, but portability to another platform or Forth implementation was not tested.
