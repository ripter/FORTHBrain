# Pinned GGML BF16 execution analysis — 009I.2A.1

Reference: llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`.
Pinned build: `build/pinned-llama-build` (defines include
`GGML_USE_LLAMAFILE`, `GGML_USE_CPU_REPACK`; `-mcpu=native+dotprod+i8mm`).
Capture runner: `build/llama-capture-qwen35`, one token per decode,
`LLAMA_CAP_STEP=1`, CPU one thread, `n_batch=1`, F32 K/V, flash attention off.

## 1. Where the activation is converted

`ggml/src/ggml-cpu/ggml-cpu.c`:

- BF16 type traits (lines 404–408):

  ```c
  [GGML_TYPE_BF16] = {
      .from_float   = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
      .vec_dot      = (ggml_vec_dot_t) ggml_vec_dot_bf16,
      .vec_dot_type = GGML_TYPE_BF16,
      .nrows        = 1,
  },
  ```

- `ggml_compute_forward_mul_mat` (line 1264) reads
  `vec_dot_type = type_traits_cpu[src0->type].vec_dot_type` (line ~1287).
- Because the activation tensor `src1` is F32 and `vec_dot_type` is BF16, the
  block at lines ~1351–1382 runs:

  ```c
  if (src1->type != vec_dot_type) {
      ...
      from_float(src1_row, wdata_row, ne10_block_size);
  }
  ```

  `from_float` is `ggml_cpu_fp32_to_bf16`, which applies
  `GGML_FP32_TO_BF16` element-wise (`ggml-cpu.c:3582`).  The conversion happens
  **once per F32 activation row**, into the work buffer, before any weight row
  is processed.
- `ggml_vec_dot_bf16` then receives BF16 weights and the BF16 activation.

## 2. Which alternative paths are actually taken on this build

- `ggml-cpu.c` lines 46–48:

  ```c
  #if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
  #undef GGML_USE_LLAMAFILE
  #endif
  ```

  The pinned build uses `+i8mm`, so the llamafile sgemm path is disabled even
  though `GGML_USE_LLAMAFILE` is defined.  In any case, the llamafile BF16
  dispatch (`ggml/src/ggml-cpu/llamafile/sgemm.cpp`, BF16 case at line 4072)
  only handles `Btype == GGML_TYPE_BF16`; an F32 activation with BF16 weights
  returns `false` on ARM NEON.
- `ggml_compute_forward_mul_mat_tiled` (line 1277) dispatches only quantized
  `src0` types (`tiled/tiled.cpp`, type switch at line 615); BF16 is not
  supported, so it falls through to the `vec_dot` path.
- With `n_batch = 1`, `nrc = 1`; the batch/multi-row dot variants are not used.
- Worker count only partitions weight rows in the outer loop.  Each row uses
  the same conversion and the same dot routine; there is no
  worker-dependent arithmetic.

## 3. Dot product and accumulation

`ggml/src/ggml-cpu/vec.cpp:139`, `ggml_vec_dot_bf16`:

- On ARM64 none of the AVX512/AVX/RISCV/POWER branches are compiled.  The
  scalar tail is:

  ```c
  for (; i < n; ++i) {
      sumf += (ggml_float)(GGML_BF16_TO_FP32(x[i]) *
                           GGML_BF16_TO_FP32(y[i]));
  }
  *s = sumf;
  ```

- `ggml_float` is `typedef double ggml_float;` (`ggml/src/ggml-cpu/vec.h:15`).
- The multiplication is binary32; the result is widened to binary64 and added
  sequentially in index order.  The final store to `*s` is binary32.
- FORTHBrain's GEMV multiplies in binary64 and accumulates sequentially in
  binary64.  This is a different expression, so the experiment tested the
  actual outputs rather than assuming equivalence (see below).

## 4. Rounding and special values

`ggml/src/ggml-impl.h:688–701`:

```c
if ((u.i & 0x7fffffff) > 0x7f800000) {
    h.bits = (u.i >> 16) | 64; /* force to quiet */
    return h;
}
h.bits = (u.i + (0x7fff + ((u.i >> 16) & 1))) >> 16;
```

This is round-to-nearest-even.  Signed zero is preserved.  Infinities are
preserved.  NaN is forced quiet by OR-ing bit 6 of the BF16 payload.  The
generic scalar implementation does not flush BF16 subnormals; the AVX512 path
has a comment about flushing subnormals, but that path is not compiled here.
Decoding is the exact upper-16-bit reinterpretation (`bf16 << 16`).

## 5. Which 27B tensors exercise the contract

From the actual GGUF inventory:

- Full-attention layers `3,31,63` (and the other full-attention layers) store
  `attn_q.weight`, `attn_k.weight`, and `attn_v.weight` as BF16.  These are the
  projections that caused the 009I.2A divergence.
- `output.weight` (248,320 × 5,120) is BF16.
- Recurrent layers `0,30,62` store `attn_qkv`, `attn_gate`, `ssm_out`, and the
  FFN tensors as Q8_0.  They do **not** exercise the BF16 activation contract,
  which is why their results are unchanged by mode B.
- `attn_output.weight` and the FFN tensors in full-attention layers are Q8_0 in
  this quantization; only Q/K/V are BF16 there.

## 6. Independent reproduction of the reported divergence

Starting from the captured `attn_norm-3` row and the real
`blk.3.attn_q.weight`:

| Probe | Max abs vs pinned `Qcur_full-3` |
|---|---:|
| float64 dot, F32 activation (mode A) | `1.683e-3` (first 64 rows), `8.114e-3` (all 12,288 rows, token 0) |
| float64 dot, BF16-rounded activation | `5.6e-8` (first 64 rows, BLAS order), `2.384e-7` (all rows) |
| exact sequential double dot, BF16 activation | **bit-identical**, first 64 and all rows |
| FORTHBrain mode B portable | **bit-identical** to capture |
| pinned `ggml_mul_mat` graph | **bit-identical** to capture |
| pinned `ggml_vec_dot_bf16` after conversion | **bit-identical** to capture |

The reported `1.68e-3` and `2.38e-7` values are therefore reproduced.  The
remaining `2.38e-7` in the BLAS/Python probe is a summation-order artifact of
that probe, not a contract difference: the exact sequential double dot and the
pinned execution are bit-identical.

The same test was repeated for `attn_k`, `attn_v` and 4,096 real
`output.weight` rows.  Mode B is bit-identical to pinned GGML and to the
capture in every case; mode A differs by `3.3e-3` to `9.9e-3` on the same
buffers.

## 7. Consequence for FORTHBrain

The historical FORTHBrain BF16 contract is retained as mode A.  The new mode B
performs the activation conversion once per matrix call and reuses the
existing weight decode and GEMV.  It does not introduce a GGML dependency and
does not change the Q8_0 or F16 paths.
