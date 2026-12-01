# BF16 Numerical Contract (Experiment 009D)

Implementation: `src/bf16.fs` (portable Forth, no Apple numerical library).
Validation helper: `reference/bf16-check.c` linked against the pinned GGML
`libggml-base` at `build/pinned-llama-build`.

## Representation

BF16 is the high 16 bits of IEEE binary32:

```text
f32_bits = (uint32)bf16_bits << 16
```

The stored value is the binary32 value with the low 16 mantissa bits zero. BF16
therefore has the same exponent range as FP32 and 8 explicit mantissa bits.

## Operations

| Word | Stack | Contract |
|---|---|---|
| `bf16>f32` | `( u16 -- )` | Push the exact binary32 value on the FP stack. |
| `f>bf16` | `( -- u16 )` | Round the value through binary32 to nearest-even BF16; NaN is quiet. |
| `bf16-row>f32` | `( src-u16 dst-f32 n -- )` | Decode `n` contiguous BF16 values to binary32. |
| `bf16-embed-row` | `( src-u16 dst-f32 n -- )` | Alias of row decode for embedding-style access. |
| `dot-bf16-f32` | `( x-u16 y-f32 n -- ) ( F: -- r )` | Decode BF16 `x`, multiply by binary32 `y`, accumulate on the Gforth FP stack in IEEE binary64. |
| `gemv-bf16-f32` | `( W-u16 x-f32 y-f32 M K -- )` | Row-major `M x K` BF16 weight matrix times F32 vector, F32 output. |

Matrix convention is the existing FORTHBrain convention: `ne[0]=K` contiguous
elements per row, `ne[1]=M` rows. The result word stores binary32.

## Rounding and special values

`f>bf16` follows the pinned GGML/Google Brain rule:

```c
if ((bits & 0x7fffffff) > 0x7f800000)
    bf16 = (bits >> 16) | 64;       // quiet NaN
else
    bf16 = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
```

Covered explicitly:

- `+0` and `-0` preserve sign.
- Normal values and exact powers of two.
- Smallest/largest BF16 subnormal (`0x0001`, `0x007f`).
- Smallest normal (`0x0080`).
- `+Inf`, `-Inf`, quiet NaN.
- FP32 values immediately around the maximum finite BF16 boundary.
- NaN payload is not preserved beyond the quiet bit, matching GGML.

## Precision and tolerances

- BF16 decode is **bit-exact** versus pinned GGML (including NaN bits after
  canonicalization).
- F32-to-BF16 rounding is bit-exact versus pinned GGML for the tested boundary
  vectors.
- Real `Qwen3.8-27B-UD-Q8_K_XL` `output.weight` BF16 row decode is bit-exact
  versus an independent Python decode.
- `dot-bf16-f32` uses binary64 accumulation on the Gforth FP stack and stores
  binary32. Against pinned GGML/FP64 reference on the real row: observed absolute
  difference `7.45e-09`.
- `gemv-bf16-f32` on the first 8 real rows (`K=5120`) observed maximum absolute
  difference `2.79e-08` versus the pinned reference.

No native BF16 kernel was added. A native candidate can be added later against the
same contract and independently timed; it must not become a correctness dependency.

## Evidence

- `evidence/bf16-qwen.log`
- `numerical-correctness-results.json`
- `reference/bf16-check.c`
