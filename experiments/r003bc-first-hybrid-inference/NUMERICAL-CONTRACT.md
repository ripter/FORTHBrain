# Experimental numerical contract (fixed before whole-logit capture)

Metal is an opt-in **binary32 experimental** backend, not a strict-parity or
binary64 kernel. Existing CPU contracts and defaults are unchanged.

## Representation and ordering

- GGUF Q8_0 weights remain exact 34-byte blocks (little-endian binary16 scale +
  32 signed int8 values). Each mapped weight is copied once, without conversion,
  into a persistent shared `MTLBuffer` keyed by brain generation, address, M, K.
- Existing FORTHBrain CPU quantization produces Q8_0 activations. The Metal op
  receives those exact bytes; it does not quantize F32 activations on GPU.
- The integrated `q8_0_projection_fused2` candidate reproduces the native
  kernel's four integer SDOT lane sums, even/odd block accumulators, explicit
  binary32 FMA operations, and pairwise reduction for the supported even-M
  matrices. Output is one binary32 store per row/token, copied to the incumbent
  F32 activation only after successful command completion. Odd-M rowloop-tail
  equivalence is not claimed.
- This order differs from portable binary64 sequential accumulation. Fast math
  is disabled. MSL has no binary64 scalar type. No general strict-parity
  registration is made; bit identity is reported only for measured cases.
- Candidate history: the faster `q8_0_projection_simd` tree was evaluated first
  and **failed** the fixed whole-model scaled-relative gate (0.134925 > 0.05,
  max absolute 0.143022). It remains archived as a rejected candidate and is
  not integrated. The fused2-order replacement passed the unchanged gates with
  248,320/248,320 bitwise-equal logits in the reference comparison.
- KV, recurrent, convolution and other neural state are never uploaded. Metal
  selection disables incremental state reuse, forcing full replay per request;
  the existing operation signature also changes when switching backends.

## Correctness gates

### Projection (identical Q8_0 bytes)

For every measured shape/batch, against the independent portable binary64
reference: finite outputs; max scaled-relative difference `abs/max(1,abs(ref))`
≤ **1e-4**; max absolute difference ≤ **max(1e-4, K*1e-5)**; exact repeatability;
and an untouched 16-byte output canary. These are the R003.A gates, unrelaxed.

### Complete model (fixed before capturing the R003.B/C logits)

Against a fresh, single-worker native ARM64 CPU run with identical model bytes,
prompt, quantization path, context and greedy sampler:

- zero nonfinite values in either complete logit vector;
- max absolute logit difference ≤ **0.25**;
- max scaled-relative logit difference `abs/max(1,abs(native))` ≤ **0.05**.

Exact bits, absolute and scaled-relative differences, argmax, and complete greedy
token streams are all recorded. Token agreement is behavioral evidence, never a
substitute for the vector gates. A failed gate is reported, not relaxed.

## Failure and lifecycle rules

No GPU result is copied into neural output after a dispatch error. Initialization
failures release partial Metal resources before model-load cleanup. Invalid Q8
shapes are rejected with a clear diagnostic before output mutation; other tensor
types and all unsupported operations never enter the Metal op and stay on CPU.
Model close releases weight,
scratch, pipeline, library, queue and device handles before GGUF unmapping.
