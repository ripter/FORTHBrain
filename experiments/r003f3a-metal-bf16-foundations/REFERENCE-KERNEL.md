# R003.F.3A Milestone 3 — Metal BF16 Reference Implementation

All files in this milestone live only under `experiments/r003f3a-metal-bf16-foundations/`. No CPU or R003.F.2 Metal production binding/default is changed.

## 1. Files and Provenance

| File | Role |
|---|---|
| [`metal/bf16-ref-kernels.metal`](metal/bf16-ref-kernels.metal) | Three inspectable MSL projection kernels: `bf16_projection_f32_seq_ref`, `bf16_projection_f32_tree_ref`, `bf16_projection_binary64_emu_ref`. No Objective-C numerical logic. |
| [`metal/bridge.m`](metal/bridge.m) | Byte-identical copy of R003.F.2's minimal platform bridge (`sha256 fb299c1799bd75a1e1449daf7e95a69a3e4b5ecafebf6a5ddd45cb7237c0d298`; differs only in build output library name). Contains no numerical kernels or scheduling policy; compiled to `build/tmp/r003f3a/lib/libforthbrain_metal_r003f3a.dylib`. |
| [`forth/metal.fs`](forth/metal.fs) | Forth-owned c-library bindings and dispatch wrappers (no kernels/policy). |
| [`forth/metal-bf16-ref.fs`](forth/metal-bf16-ref.fs) | Explicit module API: open/close, kernel selection, host-wrapper GEMV/GEMM, low-level caller-buffer dispatch with offsets/`ldy`, and explicit `op-matvec-bf16`/`op-matmul-bf16` overlay/restore. |
| [`forth/smoke.fs`](forth/smoke.fs) | Small bounded module smoke test. |
| [`Makefile`](Makefile) | `metal-build`, `smoke`, `probe`, `qual`, `focused` targets; temp outputs only under `build/tmp/r003f3a/`. |

Kernel source compiles with `compile_flags = 0`, i.e. `MTLCompileOptions.fastMathEnabled = NO`. The kernels use explicit `fma()`/adds; the MSL compiler version/platform is whatever is installed with Xcode on the host. Runtime compilation is performed once by Forth (`bf16ref-open`), and all pipeline handles are owned and released by Forth.

## 2. Kernel Contracts

Common parameter struct (16 bytes):
```
struct Bf16RefParams { uint batch; uint rows; uint cols; uint ldy; };
```
Buffers:
- `buffer(0)`: BF16 weights `W[M, K]` row-major `uint16` bits (2 bytes/element; row bytes `K*2`), may be zero-copy mmap storage.
- `buffer(1)`: F32 activations `X[B, K]` token-major, read as `float` for FP32 kernels or `uint` bit patterns for the integer emulator.
- `buffer(2)`: F32 outputs `Y[B, ldy]` token-major; output element `(b, row)` at `Y[b*ldy + row]`. Standard operations pass `ldy = M`; `ldy > M` leaves gap bytes untouched.
- `buffer(3)`: `Bf16RefParams` (set via `metal-dispatch-offsets`/`metal-dispatch` parameter bytes).
- Thread mapping: one thread per output element; grid `(roundup(M,64), B, 1)`, threadgroup `(64,1,1)`. Rows `>= M` and tokens `>= B` return before any memory access. Supports `B = 1` GEMV and `B > 1` batched GEMM with the same kernel, odd/partial `M`, `K`, `B`, `K = 0` (writes +0.0), and `ldy >= M`. Negative dimensions and `ldy < M` are rejected by the Forth API before dispatch.

### 2.1 `bf16_projection_f32_seq_ref` — straightforward approximate reference

- One thread/output; sequential ascending `K` loop: `acc = fma(bf16_to_f32(W[row,k]), X[b,k], acc)`, starting `+0.0f`, stored as F32.
- BF16 decode via `as_type<float>((uint)w << 16)` preserves all patterns; arithmetic is GPU FP32 (M3 Max FTZ applies).
- **Status:** approximate research reference only; not byte-parity qualified.

### 2.2 `bf16_projection_f32_tree_ref` — order-matched approximate reference

- Mirrors the CPU FUSED2 tree structure in FP32 with explicit `fma`/`+` and no reassociation: four two-lane accumulators, 16-element main loop in two 8-element halves, optional 8-element tail, lane-wise `((a0+a1)+(a2+a3))` tree, horizontal add, scalar tail; trailing odd row (`row == M-1 && M odd`, i.e. `M=1` single-row path) reduces the tree **before** sequentially folding the 8-element tail into one two-lane accumulator, matching the generated ARM64 single-row body.
- **Status:** isolates reduction order from precision; still approximate because FP32 mantissa/FTZ/overflow/NaN behavior differs from binary64. Not strict-parity qualified.

### 2.3 `bf16_projection_binary64_emu_ref` — exact software binary64 tree

Integer-only reference performing **no GPU floating-point arithmetic**, so it is immune to Apple GPU FP32/FTZ behavior:

- `Sd` value: `{cls (zero/finite/inf/nan), sign, unbiased MSB exponent, 53-bit normalized significand (bit 52 set)}`. NaN payload/quiet bits are stored in the low 32 bits of `sig` when `cls == nan`.
- `sd_product(wbits, xbits)`: exact BF16 (`exp == 0` subnormal `mw*2^-133`; normal `(0x80|mw)*2^(ew-134)`) × F32 (subnormal `mx*2^-149`; normal `(0x800000|mx)*2^(ex-150)`) product (≤32-bit significand, exponent down to −282, up to ~2^256) normalized to a 53-bit `Sd` with trailing zeros. Special values: NaN payload/quieting, `Inf*0 -> 0x7fc00000`, `±Inf` sign XOR.
- `sd_fma_bf16_f32(wbits, xbits, acc)`: IEEE binary64 FMA emulation of `acc + w_d*x_d` with exact alignment to a 64-bit fixed grid, sticky capture for exponent-separated terms, subtraction sticky handling, RNE rounding to 53-bit binary64 after every FMA. NaN priority matched to the observed ARM64 CPU behavior: existing accumulator NaN > weight NaN > activation NaN; `Inf + (−Inf)` returns ARM default quiet NaN.
- `sd_add(a, b)`: exact binary64 add with the same alignment/RNE and left-operand NaN priority (used for the FADD tree reductions).
- `sd_to_f32_bits(sd)`: exact binary64 → binary32 RNE integer conversion, including F32 normal/subnormal rounding, overflow to ±Inf, underflow to signed zero, and zero sign behavior (CPU FUSED2 zero results are +0 except negative tiny finite products that underflow to −0, which is preserved).
- Tree driver `soft_dot_binary64_tree`: exactly mirrors the paired-row and trailing-odd single-row paths described in `NUMERICAL-FEASIBILITY.md`, including the single-row tree-before-8-tail order and scalar tail.

**Validation status:** `emu64` matched the production CPU boundary (`gemm-bf16-f32-forth-neon` / `gemv-bf16-f32-forth-fused2`) bit-for-bit on **all 41 bounded qualification cases** (0 differing bytes/elements/nonfinite bits) and on the standalone exhaustive/metal probes (all 65,536 BF16 bit patterns K=1 × 3 x values, subnormal weights/activations, signed-zero underflow, extreme finite/overflow, crafted order fixture M=1/2/3). It is a correctness reference, not a performance candidate; no performance claim is made.

## 3. Forth Module API (`forth/metal-bf16-ref.fs`)

```
bf16ref-open            ( -- )
bf16ref-close           ( -- )
bf16ref-ready?          ( -- flag )
bf16ref-select-seq      ( -- )       \ explicit selector 0
bf16ref-select-tree     ( -- )       \ explicit selector 1
bf16ref-select-emu64    ( -- )       \ explicit selector 2
bf16ref-select          ( n -- )     \ 0/1/2; unknown throws
bf16ref-selected        ( -- n )
bf16ref-kernel$         ( -- a u )   \ "seq" / "tree" / "emu64"
bf16ref-gemv            ( W X Y M K -- )
bf16ref-gemm            ( W X Y B M K -- )
bf16ref-dispatch        ( wbuf woff xbuf xoff ybuf yoff ldy B M K -- )
bf16ref-activate        ( -- )       \ explicit overlay of op-matvec-bf16 / op-matmul-bf16
bf16ref-restore         ( -- )       \ restore saved original bindings
```

- **Explicit selection:** no word is called automatically by ordinary CPU/Q8_0 startup. `bf16ref-open` creates the device/queue/library/pipelines; the caller must select a kernel explicitly (`bf16ref-select-*` or `bf16ref-select n`). `bf16ref-activate` is the only operation-binding mutation and saves/restores the original xts; production defaults require an explicit call by an experimental harness only. The qualification harness verifies both selector changes and `op-matvec-bf16`/`op-matmul-bf16` overlay/restore.
- **No persistent weight copies:** `bf16ref-dispatch` takes caller-owned Metal buffers/byte offsets so zero-copy mmap-backed weight buffers can be used directly (the qualification harness passes offsets into guard buffers; the same path works with `metal-buffer-wrap-nocopy`). The convenience `bf16ref-gemv`/`bf16ref-gemm` wrappers use three grow-on-demand scratch buffers (weights/input/output) only for bounded host-buffer testing; there is no persistent weight cache and `bf16ref-close` releases all scratch buffers, pipelines, library, source string, queue and device.
- **Ownership/exception behavior:** `bf16ref-open` catches failures and releases partial runtime state; `bf16ref-close` restores any active overlay, releases buffers/pipelines/library/source, closes queue/device, and resets readiness. `bf16ref-dispatch` validates ready state, non-negative bounded dimensions (`BATCH-MAX-DIM`), and `ldy >= M`; `B=0` or `M=0` is a no-op; `K=0` writes +0.0; `W/X/Y` buffers are supplied by caller to `bf16ref-dispatch` and are not released by it. `bf16ref-gemv`/`gemm` validate shapes and use exact byte moves (`M*K*2`, `B*K*4`, `B*M*4`) so host output guards are preserved.
- **Stack balance:** all module words balance data and FP stacks; qualification harness verifies `/fdepth`/`depth` around every case, stride, wrapper-canary, overlay, lifecycle and exception test (`stack=1` throughout, final `stack_balanced=1`).

## 4. Build and Commands

```sh
# From ~/dev/FORTHBrain-public
make -C experiments/r003f3a-metal-bf16-foundations metal-build
make -C experiments/r003f3a-metal-bf16-foundations smoke
make -C experiments/r003f3a-metal-bf16-foundations qual
make -C experiments/r003f3a-metal-bf16-foundations focused
```

`metal-build` compiles only the experimental bridge copy into `build/tmp/r003f3a/lib/`. `smoke` writes no files; `qual` archives `evidence/qualification-raw.log`, `evidence/qualification-summary.json` and run metadata; `focused` runs bounded synthetic CPU/Metal regression scripts and writes `evidence/focused-regressions.json`.

## 5. Known Limitations / Boundaries

- `emu64` NaN payload propagation was implemented from observed ARM64 FMA/FADD behavior and matches all tested patterns including multiple-NaN fixtures; exotic signaling-NaN priority combinations outside the tested set remain a carried risk until a larger differential campaign is run (see `QUALIFICATION-PLAN.md`).
- The straightforward FP32 kernels are approximate only; they must never be default-qualified without a new contract tier and whole-model gates.
- The reference module has not been activated in any model execution path. Whole-model 27B complete-logit validation and integration into the Metal backend are intentionally deferred to R003.F.3B (see `INTEGRATION-DESIGN.md` and `QUALIFICATION-PLAN.md`).
