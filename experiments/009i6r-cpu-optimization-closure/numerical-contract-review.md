# 009I.6.R — Independent Numerical-Contract Review of the Native Elementwise and Normalization Kernels

**Reviewed commits:** `6b75dfbe5e9b3b91a8fc4659c9965b7ef8ba5c35` (kernels, wrappers, selection) and
`b986f5661a6c65921f27caec1127ef951031f41b` (durable tests, final report).
**Model used:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no Claude/Anthropic model or subagent was used.

## 1. Scope

Four Forth-authored ARM64 kernels and their Forth wrappers were reviewed against the portable
references in `src/nn-ops.fs`:

| Operation | Portable reference | Native word(s) | Generator |
|---|---|---|---|
| RMS normalization | `rms-norm-f32` (`src/nn-ops.fs:20`) | `rms-norm-f32-forth-neon` (serial only) | `src/arm64/generate-elementwise.fs:39` |
| SiLU-gated multiply | `silu-mul-f32` (`src/nn-ops.fs:190`) | `silu-mul-f32-forth-neon`, `pool-silu-mul` | `generate-elementwise.fs:167` |
| Sigmoid-gated multiply | `sigmoid-mul-f32` (`src/nn-ops.fs:131`) | `sigmoid-mul-f32-forth-neon`, `pool-sigmoid-mul` | `generate-elementwise.fs:209` |
| Vector addition | `vec-add-f32` (`src/nn-ops.fs:199`) | `vec-add-f32-forth-neon` (serial), `pool-vec-add` (available, not bound) | `generate-elementwise.fs:252` |

Wrappers and pooled dispatch: `src/elementwise-native.fs`; libcc ABI glue only:
`src/arm64/bind-elementwise.fs`; selection: `backends/apple-arm64/backend.fs` (`forthbrain-elem-on` /
`forthbrain-elem-off`), `tools/cli/cli.fs` (`/elem`), `tools/server/api.fs` (`--elem`, `FORTHBRAIN_ELEM`).

## 2. Source-level review

### 2.1 Mathematical definition, ordering and precision

| Property | RMS norm | SiLU-mul | Sigmoid-mul | Vec-add |
|---|---|---|---|---|
| Definition | `inv = 1.0 / sqrt((Σ x[i]²)/n + eps)`; `y[i] = (x[i]·inv)·w[i]` | `dst[i] = (g / (exp(−g) + 1.0)) · u` | `dst[i] = x · (1.0 / (exp(−g) + 1.0))` | `dst[i] = a[i] + b[i]` |
| Portable evaluation | binary64 on the Gforth FP stack; `sf@` widens, `sf!` narrows once | same | same | same |
| Native evaluation | Pass 1: `fcvtl`/`fcvtl2` widen 4 floats, `fmul.2d` squares, four **scalar** `fadd d0,d0,…` in index order; `scvtf` n; `fdiv`; `fadd` eps; `fsqrt`; `1.0/x` by `fdiv`. Pass 2: `(x·inv)·w` in binary64, `fcvtn`/`fcvtn2` single narrowing | `fneg`; `bl _exp` (platform libm binary64 `exp`); `fadd 1.0`; `fdiv g/(…)`; `fmul ·u`; `fcvt s,d` | `fneg`; `bl _exp`; `fadd 1.0`; `fdiv 1.0/(…)`; `fmul x·(…)`; `fcvt s,d` | 8-wide `fcvtl`/`fcvtl2` → `fadd.2d` → `fcvtn`/`fcvtn2` |
| Order matches portable | **Yes** — strictly left-to-right `i = 0..n−1` even inside the 4-wide block (`d3`, `ext`→lane 1, `d4`, `ext`→lane 1 of the high pair) | Yes (division, not reciprocal-multiply) | Yes (reciprocal of the sum, then multiply by `x`) | Yes |
| Fused multiply-add risk | None: only `fmul`/`fadd` are emitted; no `fmadd`/`fmsub` | None | None | None |
| Rounding boundaries | One binary64→binary32 rounding per output (Pass 2); no `frsqrte` | one | one | one |
| Tails | 4-wide + 1-wide (Pass 1); 8-wide, 4-wide, 1-wide (Pass 2) | 1-wide only | 1-wide only | 8-wide, 4-wide, 1-wide |
| `n ≤ 0` | Wrapper drops `x w y n` and `eps`; raw kernel `cbz x3` | Wrapper no-op | Wrapper no-op | Wrapper no-op |
| Aliasing | `x==y`, `w==y`, `x==w==y` safe (Pass 1 completes before any write; Pass 2 reads `x[i]`,`w[i]` before writing `y[i]`) | `dst==gate`, `dst==up` safe | `dst==x`, `dst==gate` safe | `dst==a`, `dst==b` safe |
| ABI | Leaf function; uses only caller-saved `x9–x12`, `v2–v7`, `v16–v22` | Saves `x19–x22`, `d8–d9`, `x29/x30` (64 B, 16-byte aligned), calls `_exp` | same | leaf, caller-saved only |

The vector-add double-rounding question does not arise: the portable reference itself adds in
binary64 and narrows once (`sf@ sf@ f+ sf!`), so the native kernel implements the identical
contract rather than a double-rounded approximation of a single-precision add.

The SiLU and sigmoid kernels are **scalar** loops around the platform `exp`; they are
Forth-authored ARM64 assembly but not SIMD `exp` implementations. The RMS-norm and vector-add
kernels are genuinely SIMD (`.2d` lanes). Public wording should say "Forth-authored ARM64
kernels" for all four and must not describe SiLU/sigmoid as vectorized exponentials.

### 2.2 Worker partitioning and pooled wrappers

`pool-silu-mul`, `pool-sigmoid-mul` and `pool-vec-add` (`src/elementwise-native.fs:100,134,168`):

* `pool-active @ 0=` or `n < threshold` → serial raw kernel (bit-identical path).
* Partial overlap (`src != dst` with overlapping byte ranges, `elem-partial-overlap?`) → serial.
* Otherwise `pool-acquire` (non-reentrant CAS lock, throws on re-entry), job parameters in
  module-level variables, `['] slice-xt ['] (pool-run-slices-acquired) catch` with
  `pool-release` guaranteed before re-throw, then `pool-release`.
* Each worker computes `partition-uniform ( tid nw n -- i0 cnt )` (remainder distributed to the
  first `rem` workers) and calls the raw kernel on the disjoint slice. Elementwise independence
  means the partitioned result is identical to the serial result by construction.

`ELEM-EXP-POOL-MIN = 2048` (SiLU, sigmoid) and `ELEM-ADD-POOL-MIN = 16384` (vec-add, not bound
in production).

### 2.3 Production invocation (source)

* `op-vec-add` is a new `Defer` (`src/nn-ops.fs:254`) replacing the hard-coded `vec-add-f32`
  calls in `src/qwen35-block.fs`, `src/qwen35-recurrent.fs`, `src/kv-cache.fs` and
  `src/transformer-block.fs`.
* Batched blocks now issue one contiguous `B·d` `op-vec-add` and one contiguous `B·ff`
  `op-silu-mul` instead of `B` per-row calls.
* `action-of op-vec-add` was added to the four persistent-state signatures
  (`q35-sig` 10→11 cells, `q35r-sig` 15→16, `q35m-sig` 34→35 pairs, `KV-SIG-LEN` 13→14), so a
  selection change invalidates cached KV/SSM state.
* `forthbrain-elem-on` binds `op-rmsnorm` and `op-vec-add` to the serial native words and
  `op-silu-mul`/`op-sigmoid-mul` to the pooled wrappers when the pool is active, otherwise to
  the serial words. `forthbrain-elem-off` restores the portable words.

## 3. Independent reproduction

All runs from the repository root with `FORTHBRAIN_LIBDIR=$PWD/build`,
`XDG_CACHE_HOME=$PWD/build/tmp/009i6r/gforth-cache`, `OPENBLAS_NUM_THREADS=1`.

| Evidence | Command | Result | Log |
|---|---|---|---|
| Archived operation-level probe (positive) | `gforth-fast experiments/009i6-native-elementwise/probes/009i6-elem-numerical-probe.fs` | **598 cases, 0 fails**, `apre=apost=bpre=bpost=dpre=dpost=0`, `bytes_differ=0`, `stack_fail=0`, PASS, rc=0 | `logs/elem-numerical-main.log` |
| Negative self-tests | `TEST_INJECT=1..7` | **7/7** exit rc=1; mode 1→`apre=1`, 2→`apost=1`, 3→`bpre=1`, 4→`bpost=1`, 5→`dpre=1`, 6→`dpost=1`, 7→`bytes_differ=1`; `stack_fail=0` in all | `logs/elem-numerical-inject-{1..7}.log` |
| Adversarial RMS controls | (same run) | `f32acc_cand=0 f32acc_ctrl=512`, `f32pass2_cand=0 f32pass2_ctrl=61` | `logs/elem-numerical-main.log` |
| Archived independent Python IEEE-754 reference | `python3 .../009i6_independent_ref.py build/tmp/009i6/data/pyref` | **0 mismatches** over 2,053 elements × 4 ops | `logs/python-independent-ref.log` |
| Durable contract test (positive) | `gforth-fast tests/elem-contract-009i6.fs` | `ELEM_CONTRACT_009I6_PASS`, rc=0 | `logs/elem-contract-main.log` |
| Durable contract test (negative) | `TEST_INJECT=1..7` | **7/7** `ELEM_CONTRACT_009I6_FAIL fails=1`, rc=1 | `logs/elem-contract-inject-{1..7}.log` |
| **New independent adversarial differential check** | `python3 experiments/009i6r-cpu-optimization-closure/probes/009i6r_adv_check.py` | **106 cases, 225,218 elements per worker count; serial and pooled mismatches = 0; guard violations = 0** at `nw ∈ {1, 4, 8, 10}` | `logs/adv-independent-check.log`, `probes/009i6r-adv-runner.fs`, `probes/009i6r_adv_check.py` |

### 3.1 What the new adversarial check adds

The archived sweep and Python reference were produced by the same agent that wrote the kernels.
For this review a separate fixture generator, runner and reference were written
(`probes/009i6r_adv_check.py`, `probes/009i6r-adv-runner.fs`). They do not reuse the 009I.6
fixtures. Inputs include:

* lengths around every loop boundary (`1,2,3,4,5,7,8,9,11,12,13,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,1023,1024,1025,4096,5120,5121`);
* order-sensitive RMS inputs (`1e10` followed by `n−1` values of `1e5`, and the reverse order)
  that distinguish left-to-right accumulation from a tree reduction;
* `1e20`, float32 max finite (300 elements), subnormal, all-zero with `eps = 0` and `eps = 1e-6`,
  `eps = 1e-12`, and a 37-element mix of `±0`, subnormals, `±88.7`, `±100`, `±709.78`, `±710`,
  `±1e20`, `±1e30`, `±max`, `±Inf`, quiet NaN and signaling NaN;
* SiLU/sigmoid lengths bracketing `ELEM-EXP-POOL-MIN` (`2047, 2048, 2049, 2050, 4095, 4096, 4097, 6144, 17408`)
  and values straddling the binary64 `exp` overflow threshold;
* vec-add lengths bracketing `ELEM-ADD-POOL-MIN` (`16383, 16384, 16385, 40960`), signed-zero
  cases (`−0 + +0`, `−0 + −0`), overflow to `+Inf`, and a wide-exponent case.

The reference uses Python binary64 arithmetic and `math.exp` (the same platform libm symbol the
kernels call). Comparison is exact `uint32` equality, except that where the reference is NaN the
kernel output is required only to be NaN; NaN payload propagation is covered bit-exactly by the
portable-versus-native probes. Every output buffer is surrounded by 64-byte `$A5` guards and the
runner asserts data-stack, floating-point-stack and guard integrity per case.

Result: **0 mismatches** in all four worker configurations for both the serial and the pooled
variants. This independently confirms the left-to-right binary64 RMS reduction, the single
binary64→binary32 rounding in Pass 2, the exp/division ordering of SiLU and sigmoid, the
`ELEM-EXP-POOL-MIN` boundary behaviour, tail handling at every loop boundary, and disjoint
worker partitioning at `nw ∈ {4, 8, 10}`.

## 4. Findings

### N1 (minor, test semantics) — the archived "partial overlap" case covers less than its name suggests

`009i6-elem-numerical-probe.fs` alias mode 4 tests RMS norm and vec-add with a **backward**
overlap (`src = A+4`, `dst = A`), which is the one direction in which both the serial loop and
the 8-wide loop read before they write; for SiLU/sigmoid it tests a **forward** overlap
(`dst = A+4`), where the pooled wrapper correctly falls back to the serial kernel and the serial
loop's read-after-write recurrence is evaluated identically by the reference and the candidate.
The case therefore demonstrates "no data race and identical semantics", not a mathematical
result for overlapping buffers. No production call site passes partially overlapping buffers
(checked in `src/qwen35-block.fs`, `src/qwen35-recurrent.fs`, `src/kv-cache.fs`,
`src/transformer-block.fs`), so this is a wording issue in the 009I.6 report ("partial overlap
`dst=a+4`"), not a defect. The wrapper comments correctly say in-place only.

### N2 (minor, evidence granularity) — `ELEM-EXP-POOL-MIN` is bracketed, not located

The archived microbenchmarks (`operation-performance-results.json`) show pooled ≈ serial at
`n = 1024` (2.246 vs 2.241 µs) and pooled 26 % faster at `n = 2048` (3.328 vs 4.512 µs, `nw = 8`)
for SiLU; the same shape holds for sigmoid at `n = 2048`. No measurement between 1024 and 2048
is archived, and the `n = 2048` point is `nw = 8` only. At `nw = 10` a 2048-element call gives
205 elements per worker (≈0.45 µs of work) against a ≈1 µs barrier, so the threshold may be
slightly low for ten workers. Production sizes are far above the threshold (`6144`, `17408`,
`22528`, `139264` on 27B; `22528` contiguous `B·ff` and `2048` GDN on 0.8B), so the impact is
negligible; it is recorded here so that the threshold is not presented as a measured optimum.

### N3 (informational) — `pool-vec-add` is faster in cache but is not bound

At `n = 40960` the archived microbenchmark shows pooled 2.92–3.18 µs versus serial 5.16–5.28 µs
(an in-cache figure: 491 KB of traffic in 2.92 µs exceeds the measured DRAM ceiling). Production
binds the serial NEON `vec-add`, which is the conservative choice; the modeled 27B share of
vec-add after 009I.6 is ≈0.2 % of a batch, so there is no reason to change it.

### N4 (informational) — pooled wrappers are not reentrant by design

The pooled wrappers publish their job parameters through module-level variables under the
non-reentrant `pool-acquire` lock (which throws on concurrent re-entry). The engine executes one
generation at a time, so this is safe today; it is a constraint for any future concurrent
multi-Brain or multi-stream execution.

### N5 (informational) — SiLU/sigmoid speedups come from removing interpreter overhead and from partitioning

The scalar `_exp` loop costs ≈2.2 ns/element versus ≈5.5 ns/element for the portable Forth loop;
the larger pooled speedups (5.7–16.6×) come from splitting the contiguous `B·ff` range across
workers. Any public description should attribute the gain accordingly.

### N6 (informational, reproduction) — the archived probe does not create its fixture directory

`009i6-elem-numerical-probe.fs` (`dump-py-fixtures`) writes to
`build/tmp/009i6/data/pyref/{rmsnorm,silu_mul,sigmoid_mul,vec_add}/` and does not create those
directories, so a re-runner must `mkdir -p` first (the archived reproduction script
`probes/run_correctness.sh` does). The fixtures produced by this review are preserved under
`data/python-ref-fixtures/`.

## 5. Assessment

The four native implementations are **bit-identical to the portable references** under every
test performed in this review: 598 archived cases, 14 archived negative injections, 2,053
independent Python elements per operation, the durable contract suite with its 7 negative
self-tests, and a new 106-case / 225,218-element adversarial differential check at four worker
counts. No numerical contract was weakened; the portable words remain the default and the
portable fallback reproduces the same logits (0.8B and SmolLM2). The findings above are
documentation or evidence-granularity items, not correctness defects.
