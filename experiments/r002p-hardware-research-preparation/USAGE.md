# R002.P Harness Usage — parametric BF16/FP16 kernel comparison

## 1. Files

| File | Purpose |
|---|---|
| `r002p-common.fs` | registry, deterministic fills, comparison/timing primitives, selection state |
| `r002p-harness.fs` | driver: registers incumbents, loads experimental file, runs the case matrix |
| `r002p-wrong-candidates.fs` | deliberately incorrect demonstration kernels (never used in production) |

Working copies live in `build/r002p/`; archived copies in
`experiments/r002p-hardware-research-preparation/tools/`.

## 2. Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `FB_R002P_KERNEL_FILE` | optional Forth file to `include` before registration; defines experimental kernels and calls `r002p-register` | none |
| `FB_R002P_REF` | incumbent GEMV kernel name | `bf16.fused2` |
| `FB_R002P_CANDIDATE` | candidate GEMV kernel name | same as REF (self-check) |
| `FB_R002P_REF_GEMM` | incumbent raw GEMM kernel name | `bf16.gemm.raw` |
| `FB_R002P_CAND_GEMM` | candidate raw GEMM kernel name | same as REF_GEMM |
| `FB_R002P_GATE` | `byte` (0) \| `oracle` (1, maxabs ≤ 1e-5) \| `none` (2) | `byte` |
| `FORTHBRAIN_LIBDIR` | must point at `$PWD/build` | — |
| `XDG_CACHE_HOME` | gforth libcc cache (use `$PWD/build/gforth-cache-009`) | — |

## 3. Registering an experimental kernel

An experimental kernel is any Forth word with the matching stack contract:

- GEMV: `( W u16 x f32 y f32 M K -- )` (row-major W, y = M f32)
- raw GEMM: `( W u16 X f32 Y f32 B M K ldy -- )`

Write a file (e.g. `my-kernel.fs`) that defines the kernel and registers it:

```forth
\ my-kernel.fs — experimental BF16 GEMV (contract: W x y M K --)
: my-gemv-bf16 ( W x y M K -- )
  ... ;
' my-gemv-bf16 s" my.bf16.gemv" 0 r002p-register
```

Then run:

```sh
FB_R002P_KERNEL_FILE=$PWD/my-kernel.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=my.bf16.gemv \
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs
```

The kernel can be portable Forth, or a libcc-bound native kernel via its own
`c-library ... end-c-library` block inside the experimental file (mirroring
`src/arm64/bind-bf16.fs`). No production file needs to change.

## 4. Reading the output

Each case emits one `R002P <verdict> GEMV|GEMM label=... M=... K=... B=...
nw=... special=... ref=... cand=... bytes_differ=... maxabs=... nan=...
ref_us=... cand_us=... ref_gbs=... cand_gbs=... scratch=...` line.

- Verdict is `PASS`/`FAIL` under the active gate, or `INFO` under `none`.
- `bytes_differ=0` + `maxabs=0` ⇒ byte-identical outputs.
- `nan=N` counts output elements where either buffer holds NaN (special fills).
- Bandwidth is logical weight GB/s (bytes moved / median time).
- `scratch` is the working buffer total (W + x + y), in bytes.

## 5. Gate semantics

- `byte`: PASS iff `bytes_differ == 0`. Use where the contract requires byte
  identity (the established fused2 pool contract; worker-count identity).
- `oracle`: PASS iff max-abs FP32 difference ≤ 1e-5. Use to compare a
  candidate against the portable binary64 reference (`bf16.portable`) or an
  independent oracle when bounded difference is the contract.
- `none`: informational only (no pass/fail).

## 6. Case matrix (built into the driver)

GEMV: real-attn-q (4096×1024), real-ffn (3584×1024), tail-M65, tail-M128,
tail-K33 (K not a multiple of 32), tail-M1, small-M8, special (NaN/Inf/±0/
subnormal) — each at nw=1 and nw=8 (nw=8 via `pool-gemv-rowbytes`).
GEMM: gemm-real (4096×1024, B=2/4/8), gemm-ffn (3584×1024, B=4), gemm-B1 —
at nw=1 and nw=8.

To run a different case matrix, copy the driver and edit `run-cases` (or call
`run-gemv-case` / `run-gemm-case` directly with explicit M K [B] nw special
reps label).

## 7. Caveats

- Wrong/demonstration kernels are portable Forth and are only run at nw=1
  (they are not pool-dispatch safe); documented in the driver.
- All timed measurements assume the R002.S stability precondition (see
  REPORT.md section 4).
- Timing: warmup + 3 reps per case; `ref_us`/`cand_us` are the mean elapsed
  microseconds per case (tic/toc accumulate per rep, divided by rep count);
  `ref_gbs`/`cand_gbs` are the corresponding logical weight bandwidth.
  Per-rep median/variability reporting is a documented enhancement.
