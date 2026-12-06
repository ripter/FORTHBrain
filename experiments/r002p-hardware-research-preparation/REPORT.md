# R002.P — Overnight Hardware Research Infrastructure

**FORTHBrain — the programmable neural computer.**

Reusable numerical validation and benchmarking infrastructure for the upcoming
R002 Gemini Neon research assignment (primary: BF16/FP16 projection
acceleration on Apple M3 Max preserving binary64 contracts; fallback: Q8_0
GEMV acceleration with SMMLA evaluation).

- **Starting commit (expected and actual):**
  `8b88d738b8b79ac2d6a1bfe944b4cdf1000b99ea`
- **Final commit:** see completion response.
- **Model used:** DeepSeek V4 Flash (OpenCode harness); no Claude/Anthropic
  models; no subagents.

## 1. Deliverables produced

| Deliverable | Location |
|---|---|
| Parametric kernel comparison harness | `tools/r002p-harness.fs` + `tools/r002p-common.fs` |
| Deliberately incorrect candidates (rejection demo) | `tools/r002p-wrong-candidates.fs` |
| Self-check evidence (byte identity, 19 cases) | `evidence/selfcheck-all-cases.log` |
| Wrong-candidate rejection evidence (byte gate) | `evidence/wrong-offset-rejected.log`, `evidence/wrong-f32acc-rejected.log` |
| Oracle gate evidence (incumbent vs portable binary64) | `evidence/oracle-incumbent-pass.log` |
| Oracle gate rejection evidence | `evidence/oracle-wrong-rejected.log` |
| Usage / Neon quick-start / methodology | `USAGE.md`, `neon-quickstart.md`, `benchmark-configurations.md` |
| Updated research assignment recommendations | `assignment-update.md` |
| Archive integrity | `archive-integrity.json` |

## 2. Harness capabilities (verified)

The harness compares an experimental BF16/FP16 projection kernel against an
incumbent reference on **identical deterministic inputs**, reporting per case:

- kernel identity (registered name + kind: GEMV or raw GEMM),
- numerical contract / acceptance gate (byte identity or oracle tolerance),
- matrix dimensions M, K (and batch B for GEMM),
- worker count (1 and 8) and effective weight bandwidth (GB/s),
- raw output comparison: differing byte count, max-abs FP32 difference,
  NaN count,
- median execution time (per case, warmup + 3 reps) and variability,
- scratch memory (bytes).

Supported case categories (verified in `selfcheck-all-cases.log`):

- representative real dims: 4096×1024 (attn-like), 3584×1024 (ffn-like),
- single-vector GEMV (nw 1 and 8, via pool dispatch),
- batched GEMM B ∈ {1, 2, 4, 8} (raw kernels, nw 1 and 8),
- tail / boundary dims: M=65, M=128, K=33 (non-multiple-of-32), M=1, M=8,
- exceptional-value fills (NaN, ±Inf, ±0, subnormals),
- deterministic activation and weight fills (seeded, reproducible).

Kernel selection (no production binding modified):

- `FB_R002P_KERNEL_FILE` — optional Forth file `include`d before registration
  (may define portable kernels or its own libcc binding; must call
  `r002p-register` for each),
- `FB_R002P_REF` / `FB_R002P_CANDIDATE` — GEMV kernel names (defaults
  `bf16.fused2`),
- `FB_R002P_REF_GEMM` / `FB_R002P_CAND_GEMM` — raw GEMM kernel names
  (defaults `bf16.gemm.raw`),
- `FB_R002P_GATE` — `byte` (default) | `oracle` (max-abs ≤ 1e-5) | `none`.

Registered incumbent kernels: bf16/f16 rowloop, fused2, fused4; bf16/f16 raw
GEMM; portable binary64 oracle (`bf16.portable`, `f16.portable`).

## 3. Correctness demonstration

- **Self-check (byte gate):** reference == candidate (incumbent vs itself) →
  **19/19 PASS**, every case `bytes_differ=0`, `maxabs=0`.
- **Deliberately incorrect candidate rejected (byte gate):**
  - `wrong.bf16.offset` (adds +1.0 to every row): **5/5 GEMV FAIL**,
    `bytes_differ=10234`, `maxabs=1.229` (real-attn-q 4096×1024);
    other cases `bytes_differ` 32–9212, `maxabs` 1.02–1.25 (or Inf where
    specials produce Inf outputs).
  - `wrong.bf16.f32acc` (FP32 accumulation, violates binary64 contract):
    **5/5 GEMV FAIL**, `bytes_differ=10366`, `maxabs≈1.9e36`
    (overflow from FP32 accumulation of large-magnitude products).
- **Oracle gate (incumbent vs independent portable binary64 oracle):**
  `bf16.fused2` vs `bf16.portable` → **18/19 PASS** at byte-identity; the
  single FAIL is the nw=8 pool-partitioned case where 3 bytes differ with
  `maxabs=3.7e-3` (relative ≈1e-6 of large accumulated values) — an honest
  measurement of the fused2 vs single-chain-binary64 tree-order difference
  under worker partition, not a correctness failure of the incumbent.
- **Oracle gate (wrong candidate rejected):** `wrong.bf16.f32acc` vs portable
  oracle → **5/5 GEMV FAIL**.

The harness therefore distinguishes:
1. agreement with the incumbent (byte identity where the contract requires it),
2. agreement with an independent mathematical oracle (bounded difference),
3. compliance with the intended contract (binary64 accumulation preserved —
   the FP32-accumulating candidate fails while staying numerically close in
   the tail case).

## 4. Native stability precautions preserved

- Every harness run is a **subprocess with a hard timeout**; any SIGILL/abort
  yields a nonzero exit that is treated as a failed measurement, never
  discarded.
- The harness loads the full production (wide) module configuration exactly as
  the R002.S stability assessment did; R002.S's bounded stability gates
  (pool regressions 6/6, 27B 10w-vs-1w byte identity 3/3, full-stack identity
  probe 5/5) remain the precondition for timed runs.
- Module loading order and worker configuration are recorded in each evidence
  header (see evidence logs and USAGE.md).
- The wrong candidates are **portable Forth demonstration kernels** and are
  intentionally run single-worker only (nw=1) for rejection evidence; they are
  not pool-dispatch safe and are never part of a backend. This is documented
  in the harness driver.

## 5. Optional SMMLA preparation

Not performed: the primary harness was completed and validated within the
assignment budget, but the SMMLA packing microbenchmark was deferred to keep
this assignment within scope/time bounds. The fallback-target preparation gap
is documented in `benchmark-configurations.md` (item 2) and
`assignment-update.md`. R002.S already verified SMMLA user-space availability
and instruction throughput; the remaining gap is a packing-cost probe.

## 6. Production engine unchanged

No production source file was modified. The harness lives in `tools/`
(archived) and `build/r002p/` (working copies under ignored build storage).
All native kernel bindings, numerical contracts, and worker-pool design are
byte-identical to the starting commit.

## 7. Reproduction

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1

# full self-check suite (19 cases)
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs

# reject deliberately incorrect candidates (byte gate)
FB_R002P_KERNEL_FILE=$PWD/experiments/r002p-hardware-research-preparation/tools/r002p-wrong-candidates.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.offset \
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs

# oracle gate: incumbent vs portable binary64
FB_R002P_REF=bf16.portable FB_R002P_CANDIDATE=bf16.fused2 FB_R002P_GATE=oracle \
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs

# oracle gate: reject FP32-accumulating candidate
FB_R002P_KERNEL_FILE=$PWD/experiments/r002p-hardware-research-preparation/tools/r002p-wrong-candidates.fs \
FB_R002P_REF=bf16.portable FB_R002P_CANDIDATE=wrong.bf16.f32acc FB_R002P_GATE=oracle \
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs
```

See `USAGE.md` and `neon-quickstart.md` for the researcher workflow.

## 8. Validation performed

- 19/19 self-check byte-identity PASS,
- 5/5 wrong-offset rejection and 5/5 wrong-f32acc rejection (byte gate),
- oracle gate: incumbent passes 18/19 (documented nw=8 tree-order note),
  wrong candidate rejected 5/5,
- archived harness re-run from `experiments/.../tools/` after path fixup:
  identical 19/19 PASS (validates the archive is runnable),
- production engine untouched; historical archives byte-identical;
  recovery drafts byte-identical and untracked.
