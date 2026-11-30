# Experiment 002 — Verified GGML `Q4_0` and `Q8_0` Block Formats

All layout facts below are verified directly against the pinned `llama.cpp` source archive at commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`build/pinned-ggml-source/ggml/src/`), compiled into `build/pinned-llama-build/bin/libggml-cpu.dylib` (SHA256 `7a2ea1e18989d1770382c22ade17e06b4ed9ff2246a0712e4a0f54841e74ec8d`).

## 1. `block_q4_0`

Source: `ggml/src/ggml-common.h` lines 6, 194–199.

```c
typedef uint16_t ggml_half;

#define QK4_0 32
typedef struct {
    ggml_half d;           // delta (IEEE 754 binary16 scale)
    uint8_t qs[QK4_0 / 2]; // 16 bytes of packed 4-bit unsigned nibbles
} block_q4_0;
static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0 / 2,
              "wrong q4_0 block size/padding");
```

- **Logical elements per block (`QK4_0`)**: 32.
- **Total block size & array stride**: 18 bytes (`sizeof(block_q4_0) == 18`).
- **Field offsets**:
  - `d`: offset `0`, 2 bytes, little-endian IEEE 754 binary16 (`ggml_half` / `uint16_t`).
  - `qs[0..15]`: offset `2`, 16 bytes (`uint8_t`).
- **Padding and alignment**: 0 bytes of internal or trailing padding. Struct alignment is `alignof(uint16_t) == 2`. Consecutive blocks sit at `18 * ib` bytes, so odd-indexed blocks (`ib = 1, 3, ...`) have `d` at `18*ib` (2-byte aligned, not 4/8/16-byte aligned) and `qs` at `18*ib + 2` (2-byte aligned, not 16-byte aligned).
- **Nibble ordering (split halves, NOT adjacent elements)**:
  Verified from `dequantize_row_q4_0` (`ggml/src/ggml-quants.c` lines 472–477) and `ggml_vec_dot_q4_0_q8_0_generic` (`ggml/src/ggml-cpu/quants.c` lines 251–257):
  - For byte index `j` in `0..15`:
    - **Low nibble** `(qs[j] & 0x0F)` encodes logical element **`j`** (first half: elements `0..15`).
    - **High nibble** `(qs[j] >> 4)` encodes logical element **`j + 16`** (second half: elements `16..31`).
- **Signed integer decoding**:
  - Unsigned nibble `u` in `0..15` maps to signed integer `q = u - 8` in **`[-8, +7]`**.
  - Dequantized logical value: `x_decoded[i] = q_i * fp32(d)`.
- **Scale sign (`d` can be negative!)**:
  - Verified from `quantize_row_q4_0_ref` (`ggml/src/ggml-quants.c` lines 118–132): GGML finds `max` = the signed element with maximum `|v|`, then sets `d = max / -8`. Whenever the largest-magnitude value in a block is positive, `d` is **negative**. Roughly half of blocks quantized from zero-mean data have `d < 0`. Any kernel assuming `d >= 0` is wrong.

## 2. `block_q8_0`

Source: `ggml/src/ggml-common.h` lines 6, 251–256.

```c
#define QK8_0 32
typedef struct {
    ggml_half d;       // delta (IEEE 754 binary16 scale)
    int8_t  qs[QK8_0]; // 32 signed 8-bit two's-complement quants
} block_q8_0;
static_assert(sizeof(block_q8_0) == sizeof(ggml_half) + QK8_0,
              "wrong q8_0 block size/padding");
```

- **Logical elements per block (`QK8_0`)**: 32.
- **Total block size & array stride**: 34 bytes (`sizeof(block_q8_0) == 34`).
- **Field offsets**:
  - `d`: offset `0`, 2 bytes, little-endian IEEE 754 binary16 (`ggml_half` / `uint16_t`).
  - `qs[0..31]`: offset `2`, 32 bytes (`int8_t`, signed two's complement in `[-128, +127]`).
- **Padding and alignment**: 0 bytes of internal or trailing padding. Struct alignment is `alignof(uint16_t) == 2`. Consecutive blocks sit at `34 * ib` bytes (`qs` is at `34*ib + 2`, never guaranteed 16-byte aligned).
- **Element ordering**: contiguous logical order `j = 0..31`, so `qs[0..15]` pairs with `block_q4_0` low nibbles and `qs[16..31]` pairs with `block_q4_0` high nibbles.
- **Dequantized logical value**: `y_decoded[j] = qs[j] * fp32(d)`.

## 3. Byte Order and FP16 Scale Interpretation

- Target platform is little-endian ARM64 (`arm64-apple-darwin`).
- `d` is stored as little-endian IEEE 754 binary16 (`1` sign bit, `5` exponent bits with bias `15`, `10` significand bits):
  - `exp == 0, frac == 0`: `±0.0`.
  - `exp == 0, frac != 0`: subnormal `(-1)^s * frac * 2^-24` (range `±5.960464477539063e-8` to `±6.097555160522461e-5`). Every binary16 subnormal converts **exactly** to a normal IEEE binary32 value.
  - `1 <= exp <= 30`: normal `(-1)^s * (1 + frac / 1024) * 2^(exp - 15)` (max finite `±65504.0`). Every finite binary16 value converts **exactly** to IEEE binary32 and binary64.
  - `exp == 31, frac == 0`: `±Inf`.
  - `exp == 31, frac != 0`: `NaN`.
- On ARM64 macOS with `__ARM_NEON` and `__ARM_FP16_FORMAT_IEEE`, GGML's `GGML_CPU_FP16_TO_FP32` converts via C `__fp16` cast (`simd-mappings.h` lines 42–53), which compiles to hardware `fcvt s, h`.

## 4. Integer Range and Overflow Analysis

- For one block of 32 elements:
  - Raw `q4` in `[-8, +7]`, raw `q8` in `[-128, +127]`.
  - Single product `q4 * q8` lies in `[-1016, +1024]` (`(-8) * (-128) = +1024`, `(-8) * (+127) = -1016`).
  - Block integer dot product `sumi = sum_{j=0}^{31} q4_j * q8_j` lies in **`[-32512, +32768]`**.
  - **Critical overflow hazard**: `+32768` overflows signed 16-bit (`int16_t` max is `+32767`). Accumulating a full block's integer dot product in `int16_t` wraps `+32768` to `-32768`. Accumulating in `int32_t` (including ARM64 `sdot.4s` into four 32-bit lanes) cannot overflow for a single block (and every value in `[-32512, +32768]` converts **exact** to IEEE binary32 via `scvtf`).
  - Even for a single 4-element `sdot` lane, max magnitude is `4 * 1024 = 4096`, and summing both halves into one `int32x4_t` has max lane value `8 * 1024 = 8192`, well inside `int32_t`.

## 5. Raw Valid Representations vs. GGML Quantizer Outputs

| Property | Raw valid block bytes | `quantize_row_q4_0_ref` / `quantize_row_q8_0(_ref)` |
|---|---|---|
| `block_q4_0.d` | Any binary16 (`±finite`, subnormal, `±0`, `±Inf`, `NaN`) | Finite binary16 (`max / -8`); negative when `max > 0`, `0` for all-zero block |
| `block_q4_0.qs` nibbles | `0..15` (`-8..+7`) | `0..15` (`-8..+7`) |
| `block_q8_0.d` | Any binary16 (`±finite`, subnormal, `±0`, `±Inf`, `NaN`) | Non-negative finite binary16 (`amax / 127`) |
| `block_q8_0.qs` | Full `int8_t` `[-128, +127]` | `[-127, +127]` (symmetric around 0; `-128` is not emitted for normal finite inputs, though `quantize_row_q8_0` ARM NEON uses round-to-even `vcvtnq_s32_f32` while `_ref` uses `roundf`) |

Tests in Experiment 002 explicitly separate **synthetic raw-representation fixtures** (including `-128`, negative Q8 scales, subnormal scales, and `+32768` block sums) from **GGML quantizer-produced fixtures**.

## 6. Vector-Length Constraints, Interface, and Unsupported Inputs

- **Length constraint**: `n >= 0` and **`n % 32 == 0`** (`nb = n / 32`).
  - GGML enforces `assert(n % QK8_0 == 0)` (`arch/arm/quants.c` line 304 and `quants.c` line 234). Because the pinned Release build compiles with `-DNDEBUG`, `assert` is compiled out and calling GGML with `n % 32 != 0` silently truncates `nb = n / 32`! Our harness and native kernels must **only** be invoked on valid `n >= 0, n % 32 == 0` inputs; non-multiples of 32 and negative lengths are documented as unsupported/invalid inputs and rejected by our Python/test validation layer rather than passed to native kernels.
- **`n == 0` (`nb == 0`)**: valid empty dot product; returns `+0.0`.
- **GGML `ggml_vec_dot_q4_0_q8_0` signature and `nrc` behavior**:
  ```c
  void ggml_vec_dot_q4_0_q8_0(int n, float *s, size_t bs,
                              const void *vx, size_t bx,
                              const void *vy, size_t by, int nrc);
  ```
  - Compiled in `build/pinned-llama-build/bin/libggml-cpu.dylib` with `-O3 -DNDEBUG -std=gnu11 -arch arm64 -U__ARM_FEATURE_SVE -U__ARM_FEATURE_SME -mcpu=native+dotprod+i8mm+nosve+nosme`.
  - When `nrc == 1` (single dot product, matching this experiment): executes the `__ARM_NEON` branch processing 2 blocks per loop iteration using `sdot.4s`, `fcvt s, h`, `scvtf.4s`, and two `float32x4_t` accumulators (`fmla.4s`), followed by a compiler-vectorized (`tbl.16b` + `smull`/`smlal`) 1-block tail for odd `nb` (including `n == 32`).
  - When `nrc == 2`: executes the `__ARM_FEATURE_MATMUL_INT8` (`smmla`) 2×2 multi-row tile computing 4 dot products across 2 rows of `x` and 2 rows of `y`. This is a multi-row operation and is **not** compared as equivalent to single-row `nrc == 1`.
- **Non-finite scales (`NaN`, `±Inf`)**:
  - In IEEE 754, `0 * Inf = NaN` and `0 * NaN = NaN`. Because `sdot` produces a 4-lane vector `p_0` whose individual lanes can be `0` even when `sumi != 0` (or vice versa), SIMD `vmlaq_n_f32(sumv, vcvtq_f32_s32(p), d_x * d_y)` can produce `NaN` on `±Inf` scales whenever ANY of the 4 partial-sum lanes is `0`, whereas a scalar sum of all 32 elements `sumi * (d_x * d_y)` only produces `NaN` if the total `sumi == 0`! Furthermore, `sumi * d_x * d_y` vs `sumi * (d_x * d_y)` can overflow/underflow differently at extreme finite scales (`d_x = d_y = 65504`, `d_x * d_y = 4.29e9`, `32768 * 4.29e9 = 1.4e14`, still finite in FP32!).
  - Therefore, finite-scale accuracy tests apply to finite scales (`d_x, d_y` finite), while `NaN` and `±Inf` scales are investigated and documented separately.
