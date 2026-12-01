# Portable Execution Contract (Experiment 009A.1)

## Supported portable configuration

`forthbrain-use-portable` selects:

- `matvec-q4-q8` -> `gemv-q4-q8-scalar` (portable Forth row loop over `dot-q4-q8`)
- `op-matvec-q8_0` -> `gemv-q8_0-q8_0-scalar`
- `op-matvec-q4_1` -> `gemv-q4_1-q8_1-scalar`
- `op-quant-q8_0` / `op-quant-q8_1` -> scalar portable quantizers
- `op-attn-cached` -> `causal-gqa-attn-cached-f32`
- RMSNorm/RoPE/SwiGLU/uncached attention/block/LM head -> portable Forth words

## Complete path

1. Open the reference GGUF Brain (Gforth/POSIX mmap adapter remains required).
2. Tokenize a prompt with the pure-Forth tokenizer.
3. Execute all transformer blocks through DEFER contracts.
4. Populate the FP32 KV cache via `model-cached-prefill`.
5. Incrementally decode via `model-cached-step`.
6. Sample/generate tokens; token pieces render.
7. Enable activation observation (`act-obs-enable`), read activation values.
8. Apply an intervention (`act-int-set`), then `act-int-clear` / `act-restore`.
9. Re-run and reproduce baseline tokens exactly.

No Apple numerical shared library is loaded or required. Gforth and POSIX
facilities remain required.

## Reproduction

```sh
# Portable core in the primary tree, forcing portable defaults:
FORTHBRAIN_PORTABLE_CORE=1 \
FORTHBRAIN_LIBDIR= \
gforth-fast tests/portable-complete.fs

# Preferred independence proof: isolated tree with no build/*.dylib.
python3 -m unittest -v tests.test_backend_independent_009a1
```

The isolated test copies `src/`, the portable test, and the Python oracle, links
the reference model, unsets `FORTHBRAIN_LIBDIR`, uses a private Gforth cache, and
asserts there are no `*.dylib` / `libforth*` artifacts in the tree.

## Numerical agreement

The cached prompt logits are written to `out/forth-logits.bin` and compared with
`SmolLM2Oracle.forward_cached` for token IDs `[504,3575,282,4649,314]`. Observed
`max_abs_error = 0.0`, `argmax` match, and `allclose(rtol=1e-4, atol=1e-3)` true.

## Native switch contract

With the portable core active, explicitly loading `apple-arm64` registers native
candidates but does **not** change active operations. `forthbrain-use-native`
then selects native GEMV/quantizers/NEON attention; the KV cache is invalidated
until `kv-reset`/`kv-rebuild`. `forthbrain-use-portable` restores the portable
configuration and reproduces the portable baseline tokens exactly.

## Unloading

There is no supported executable-backend unloading operation. Loading a package
does not imply unload support; only operation selection/restoration is provided.
