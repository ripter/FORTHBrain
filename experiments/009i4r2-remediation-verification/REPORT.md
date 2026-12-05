# 009I.4R.2 — Independent remediation verification

**Assessment: B — specific corrections required before proceeding.**

The 009I.4R.1 remediation does resolve the eleven 009I.4R findings as
demonstrated: every finding's corrected behaviour was re-verified at the
remediation commit, and all five 009I.4R.1 regression probes reproduce.
Two bounded residuals remain, both inside the class of an original finding and
both contradicting a claim made by the remediation itself. Neither produces a
silent numerical error, and neither affects the three validated models as they
are loaded today. Both sit directly on the path of hardware optimization work
(new shapes, new worker counts, installed custom kernels), so they are
recommended for correction first.

- **Starting commit (expected and actual):** `0f08785983212242b38380831013fee47e98cafb`
- **Verified archives (read-only):** `experiments/009i4r-performance-review/`,
  `experiments/009i4r1-performance-remediation/`
- **Model used:** MiniMax-M4 (`openrouter/minimax/minimax-m4`). No subagents; no
  Claude or Anthropic models.
- **Nothing was pushed.**

## 1. Method

1. Read `AGENTS.md`, the 009I.4R findings, the 009I.4R.1 disposition/report, and
   every source hunk changed by `0f08785` (`git show` per file).
2. Re-ran the previous independent reproductions: the five 009I.4R.1 regression
   probes, plus the R8-cited `tests.test_parallel_gemv` suite.
3. Ran one focused existing subset for the replaceable-operation and intervention
   confirmation (`tests.test_batched_prefill_009i4d` tests 01, 03, 04).
4. Added three targeted probes where the remediation's own claims needed
   independent evidence (R4 partition window, R4 model matrix window, R8 pool
   exception/live-worker ordering), and ran one pre-existing untracked R9 draft
   probe.
5. The complete broad suite (267/267 baseline) was **not** re-run, as instructed.

## 2. Checks run and results

| Check | Command | Result |
|---|---|---|
| R1/R6/R9/R11 regression | `gforth-fast tests/performance-remediation-model-free-009i4r1.fs` | `009I4R1_MODEL_FREE_OK`; 4096/4096, 5120/5120, 20480/20480, UTF-8 at 4094, OOM safe, formatter transient released, size overflow rejected, empty serializer OK |
| R2/R3 regression | `gforth-fast tests/performance-remediation-smollm2-009i4r1.fs` | `009I4R1_SMOLLM2_OK`; changed hook rejected, rebuilt continuation equals replay, failed rebuild restored boundary and history |
| R10 regression | `gforth-fast tests/performance-remediation-cli-rollback-009i4r1.fs` | `009I4R1_CLI_ROLLBACK_OK`; prior text intact, `CACHE_VALID=0`, retry full replay |
| R4/R7/R8 regression | `gforth-fast tests/performance-remediation-qwen08b-009i4r1.fs` | `009I4R1_QWEN08B_OK`; output identical to the archived after-capture |
| R5 regression | `gforth-fast tests/performance-remediation-qwen27b-009i4r1.fs` | `009I4R1_QWEN27B_OK`; 49 sequential custom prepare calls, effective B=1 `custom-op`, exact; restored built-in B=3 |
| R8 pool suite | `python3 -m unittest -v tests.test_parallel_gemv` | 4/4 OK; 55,857 output-row checks, `all_passed: true` |
| Replaceable ops / interventions | `python3 -m unittest -v` (batched-prefill tests 01, 03, 04) | 3/3 OK in 78.1 s (`tests/batched-prefill-qwen08b-009i4d.fs`, SmolLM2 sequential fallback and interventions, portable batch contract) |
| R4 partition window (new) | `gforth-fast experiments/009i4r2-remediation-verification/r4-partition-window-probe.fs` | fallback measured; see V2 |
| R4 model matrix window (new) | `gforth-fast experiments/009i4r2-remediation-verification/r4-model-window-probe.fs` | 0 in-window matrices in all three validated models |
| R8 pool exceptions (new) | `gforth-fast experiments/009i4r2-remediation-verification/r8-pool-exception-probe.fs` | live-worker ordering verified; see V1 |
| R9 serializer bound (pre-existing draft) | `gforth-fast experiments/009i4r2-remediation-verification/serializer-bound-probe.fs` | checked add rejects overflow; see R9 note |

Raw captures are under `evidence/`.

## 3. Per-finding dispositions

| ID | Disposition | Independent evidence |
|---|---|---|
| **R1** | **Verified corrected.** `cli-assistant-grow` now copies `cli-asst` into the new allocation before freeing the old one (`move` source-first). | model-free probe: 4096/4096, 5120/5120, five expansions to 20480/20480 with cap 32768, UTF-8 split at byte 4094, injected growth-allocation failure safe. |
| **R2** | **Verified corrected.** `cgen-continue` requires the saved `on-layer-done` identity and a pending token whose recorded boundary equals `arch-context-used`; a successful rebuild re-snapshots the hook. | SmolLM2 probe: unchanged hook reuses; changed hook rejects; rebuild under the new hook then continuation matches forced replay logits exactly. |
| **R3** | **Verified corrected.** `kv-rebuild` restores `kv-hist-ids` and `kv-len` on failure and sets `kv-valid=0`; `fb-rebuild` clears logits on both paths and re-snapshots hooks only after success. Continuation is additionally blocked by `?arch-cache-valid` (`kv-valid?`) and by the pending-provenance gate. | SmolLM2 probe: failure after one replayed token restores three committed tokens and history, invalidates the cache, rejects continuation; retry plus forced replay match logits and history. |
| **R4** | **Verified corrected for the reviewed defect; one residual (V2).** The live partitioner identity and a compatibility token are now part of the Qwen signature (cells 35/36) and the SmolLM2 KV signature (cells 11/12). A custom policy captures the worker count; align4 keeps worker-count changes eligible. | qwen08b probe: align4→uniform invalidates and reuses 0; incremental replay and continuation under uniform match forced replay for logits and layer-3 keys; `PARTITION_POLICY_NUMERICS_DIFFER=1` reproduces the review's mechanism. New probes: see V2. |
| **R5** | **Verified corrected.** `bf16-prepare-batch-compatible?` requires the batch defer to be the default **and** the single-token defer to be one of the two built-ins; a custom preparation forces the existing `custom-op` sequential fallback. Source review confirms `bf16-prepare-batch-default` cannot invoke an arbitrary replacement (`bf16-act-reference?` gates it). | 27B probe: custom prepare invoked 49 times sequentially, effective B=1 with `custom-op`, logits equal sequential; restoring `bf16-act-preserve` restores effective B=3 with no fallback and exact parity. |
| **R6** | **Verified corrected.** Initialization, mirroring and serialization share one cleanup region; failure clears the transient `qchat` view before rethrowing and success clears it after capturing the length. The caller's destination buffer ownership is unchanged. | model-free probe: forced metadata-allocation failure and forced second-turn-copy failure both leave `qchat-turns=0`, capacity 0, source history intact; retry succeeds and stays cleaned. |
| **R7** | **Verified corrected.** Batch workspace allocation is transactional: `q35m-bgrab` stages bytes, `(q35m-allocate-batch)` is wrapped, failure calls `q35m-free-batch`, and `q35b-bytes`/`q35b-cap` are published only on success. | qwen08b probe: third-allocation failure reports cap 0, advertised 0, every buffer free, cache invalidated without wedging; retry matches sequential logits exactly. |
| **R8** | **Verified corrected for the reviewed defect; one residual (V1).** GEMM and SSM submitters acquire the pool before publishing any worker-visible field; dispatch under an acquired pool is separated from lock management; `pool-dispatch-and-wait` holds a caller-slice exception until workers finish; the GEMM/SSM wrappers and the public pool words release before rethrowing. | qwen08b probe (rejected submission keeps rows 111); new probe with a **live worker**: three nested submissions rejected, `gemm-j-M`/`ssm-j-nv`/`ssm-c-cd` unchanged, worker finished before the exception propagated, pool released, slice XT restored, pool reusable. `tests.test_parallel_gemv` 4/4. See V1 for the inline-path residual. |
| **R9** | **Verified corrected for the demonstrated defect.** All three turn growers reject negative counts, counts above `MAX-CELL / record-bytes`, and doubling overflow; `chat-build-bound` uses checked add/multiply. | model-free probe `SIZE_OVERFLOW_REJECTED=1`; draft probe `CHECKED_ADD_REJECTS=1`. Note below. |
| **R10** | **Verified corrected.** The assistant-text commit site marks neural state invalid (`fb-invalidate` → `arch-invalidate`, logits cleared, pending forgotten) before the outer rollback pops the user text. | CLI probe: prior user and assistant text intact, `CACHE_VALID=0`, pending dropped, retry reused 0 tokens with `state-invalidated`, four turns committed. |
| **R11** | **Verified corrected.** `qchat-build` uses a zero-trip `?do` loop, so an empty conversation no longer dereferences a null metadata store. | model-free probe `EMPTY_SERIALIZER_OK=1` (empty generic serialization and direct empty `qchat-build`). |

### Notes on dispositions

- **R9 note.** `chat-history-bytes` itself remains an unchecked raw sum of stored
  text lengths; the checked guards cover the derived bound arithmetic. The draft
  probe shows that a *synthetic* pre-wrapped length sum (two records of
  `CHAT-MAX-CELL`) yields `RAW_HISTORY_BYTES=1` and `BUILD_BOUND=5889`, i.e. the
  guard cannot see a wrap that already happened upstream. This requires about
  2^63 bytes of stored text and is unreachable through `chat-add`, so it is
  recorded as a documentation point, not a defect. The review itself labelled the
  size-sum risk "source-only".
- **R10 note.** After a failed assistant commit the public diagnostic
  `fb-context-used` still reports the advanced boundary (32 → 47 in the probe)
  until the next request. The cache is invalid, so nothing is silently reused;
  this is the "invalidate" branch of the review's recommended correction.

## 4. Residual defects and bounded corrections

### V1 — Pool lock is stranded by a throwing kernel in the M ≤ 64 GEMV inline paths (R8 class)

**Evidence** — `evidence/r8-pool-exception.log`:

```
GEMM_SINGLETON_M16_B2_THROW_POOL_BUSY=0
GEMV_Q8_DISPATCH_M65_THROW_POOL_BUSY=0  KERNEL_XT_RESTORED=1
GEMV_Q8_INLINE_M16_THROW_POOL_BUSY=1
GEMV_Q8_INLINE_SUBSEQUENT_POOL_CALL_REJECTED=1
GEMV_Q41_INLINE_M16_THROW_POOL_BUSY=1
GEMV_F16_INLINE_M16_THROW_POOL_BUSY=1
GEMV_BF16_INLINE_M16_THROW_POOL_BUSY=1
```

`pool-gemv-q8_0`, `pool-gemv-q4_1` (`src/model-native.fs`), `pool-gemv-f16`
(`src/f16-native.fs`) and `pool-gemv-bf16` (`src/bf16-native.fs`) each take the
`over 64 <=` branch as `pool-acquire … pool-q*-kernel @ execute … pool-release`
with no exception handling. If the installed kernel throws, `pool-busy` stays 1
and every later pool operation in the process throws
`concurrent reentrant pool call unsupported` (confirmed:
`GEMV_Q8_INLINE_SUBSEQUENT_POOL_CALL_REJECTED=1`).

This is the same pattern the remediation fixed in `pool-gemm-dispatch`
(`['] (gemm-dispatch-single) catch ?dup if >r pool-release r> throw then`), and
the R8 disposition's claim that "wrappers release the pool before rethrowing" is
therefore not true for these four wrappers. The trigger surface is real: the
four kernel slots are plain variables that can be replaced (`pool-q8-kernel` and
`pool-q41-kernel` are written by `src/autotune.fs`, and all four are
installation points for a custom kernel), and small matrices are common — 36 of
205 two-dimensional tensors in Qwen3.5-0.8B and 96 of 554 in Qwen3.8-27B have
M ≤ 64, so they take exactly this branch.

**Impact.** No numerical corruption and no silent reuse: the failure is loud and
the pool becomes unusable for the remainder of the process.

**Bounded correction.** Give the four inline branches the same guard as the GEMM
singleton path:

```forth
over 64 <= if
  pool-acquire
  { W x y M K }
  M 0> if
    W x y M K pool-q8-kernel @ ['] (gemv-dispatch-single) catch ?dup if
      >r pool-release r> throw
    then
  then
  pool-release
  exit
then
```

Add a regression that installs a throwing kernel, submits M ≤ 64, and asserts
`pool-busy` is 0 and that a subsequent pool call succeeds. No other behaviour
changes; the M ≤ 64 path still publishes nothing.

### V2 — The align4 compatibility token is blind to align4's internal uniform fallback (R4 class)

`partition-align4` delegates to `partition-uniform` whenever `M < 4*nw`
(`src/parallel-gemv-q4_0-q8_0.fs`). `pool-partition-compat-nw` returns 0 for
align4 at every worker count, so a worker-count change that crosses that
boundary changes the effective row partition while the recorded identity and
compatibility token stay identical.

**Evidence** — `evidence/r4-partition-window.log` (synthetic Q8_0 GEMV,
M=65, K=128, `pool-gemv-q8_0`):

```
TAIL_ROWS nw=3 1     INTERIOR_TAIL_ROWS nw=3 0
TAIL_ROWS nw=16 1    INTERIOR_TAIL_ROWS nw=16 0
TAIL_ROWS nw=17 9    INTERIOR_TAIL_ROWS nw=17 6
IDENTITY nw=3 xt=partition-align4 compat_nw=0
IDENTITY nw=17 xt=partition-align4 compat_nw=0
ALIGN4_NW3_VS_NW16_DIFFERENT_ROWS=0
ALIGN4_NW3_VS_NW17_DIFFERENT_ROWS=2
```

Within the aligned regime the single-row path is worker-count invariant (only
the final worker carries the `M mod 4` tail), and 3 vs 16 workers are
byte-identical. At 17 workers (4·17 = 68 > 65) the fallback moves six additional
rows into odd chunk tails and two output rows change. This is the same mechanism
the review demonstrated on the real model (`PARTITION_POLICY_NUMERICS_DIFFER=1`,
reproduced at HEAD), reached without any change of partitioner identity.

**Reachability for the validated models** — `evidence/r4-model-window.log`:

| Model | 2-D tensors | min M | M ≤ 64 (unpartitioned) | 65 ≤ M < 128 (window) |
|---|---|---|---|---|
| SmolLM2-135M-Q4_0 | 211 | 192 | 0 | **0** |
| Qwen3.5-0.8B-UD-Q8_K_XL | 205 | 16 | 36 (f16) | **0** |
| Qwen3.8-27B-UD-Q8_K_XL | 554 | 48 | 96 (q8_0) | **0** |

No two-dimensional tensor of any validated model can reach the fallback for any
supported worker count (1..32), and the M ≤ 64 tensors take the unpartitioned
direct path of the same wrappers. The align4 worker-count eligibility that
009I.4R.1 kept is therefore sound for these models, and R4's reviewed defect is
corrected.

**Impact.** A latent gap for any future shape with 65 ≤ M < 4·nw: a worker-count
change could reuse state computed under a different effective partition policy.
No effect on the three validated models.

**Bounded correction (either).**

1. Make the token conditional on the fallback being impossible for the bound
   model, e.g. have the architecture publish its smallest partitioned M and let
   `pool-partition-compat-nw` return `pool-nw` unless `minM >= 4*nw`. For the
   three validated models `minM` is 192 / ≥1024 / ≥1024, so eligibility and all
   existing behaviour are preserved.
2. Or state the eligibility claim conditionally (align4 worker-count invariance
   holds only while `M >= 4*nw` for every partitioned shape) and add a guard plus
   a regression asserting the window is empty for each validated model — the
   `r4-model-window-probe.fs` in this archive already provides that check.

## 5. Optimized execution, replaceable operations and intervention policies

Confirmed at HEAD:

- Batched prefill is gated by `q35m-batch-fallback-reason`: an active
  intervention hook (`q35-attn-gate-hook`, `q35-ffn-act-hook`, `q35r-conv-hook`,
  `q35m-layer-hook`) forces `ARCH-BATCH-FB-HOOK-ACTIVE`, and any replaced
  operation forces `ARCH-BATCH-FB-CUSTOM-OP`. The known-pair rules cover Q8,
  F16, BF16 and F32 matvec/matmul pairs, the batched quantizer, and — after R5 —
  the single/batch BF16 preparation pair.
- Reusable state is invalidated by changes to kernel XTs, the partition policy
  (identity and compatibility token), the layer hook (continuation and prompt
  reuse), and by any failed rebuild or failed assistant commit.
- The re-run qwen08b and 27B probes exercise a replaced partitioner, a custom
  BF16 preparation, a mid-batch cancellation and an allocation failure, and the
  focused batched-prefill subset re-confirms the intervention and fallback
  behaviour (see `evidence/batched-prefill-subset.log`).
- V1 is the one place where an installed (replaceable) kernel is not fully
  respected in the sense of clean unwinding; it does not bypass the operation.

## 6. Observed outside the eleven findings (no disposition claimed)

- A worker-side exception is not contained by the pool: a kernel that throws
  inside a worker slice kills the worker thread and the dispatch waits forever
  (`evidence/` capture of the first `r8-pool-exception-probe.fs` revision is not
  retained; the behaviour was observed as `uncaught exception: Unknown error:
  431` followed by a hang). R8's recommended correction covers caller-slice
  exceptions only, and this verification makes no new acceptance requirement of
  it, but hardware optimization work that installs custom kernels should know it.
- `pool-gemv-q8_0`'s M ≤ 64 branch and its three siblings acquire the pool even
  though they publish nothing; this is the V1 site.

## 7. Archive integrity and Git

`archive-integrity.json` (tool: `tools/verify_archives.py`, adapted from the
009I.4R.1 tool with only the start commit changed):

- historical tracked population under `experiments/` at the verification start:
  **1,098 files**; manifest SHA-256
  `92a9351c944b61ab32f617a3b4911af4d70991196bea9fb75388c29c4bd0040f`;
- missing: 0; changed: 0;
- both recovery drafts (`tests/qwen27b-exec-009i2b.fs`,
  `tests/qwen27b-generate-009i2b.fs`) still match their recorded SHA-256 and
  remain untracked;
- 12 ignored artifacts under `experiments/` are reported separately;
- this archive's own files are listed separately and excluded from the
  historical population.

Pre-existing untracked files found in this archive directory at session start
and preserved unchanged: `partition-probe.fs`, `pool-probe.fs`,
`serializer-bound-probe.fs`, `evidence/pool-probe.log`. `pool-probe.fs` does not
load (`pool-gemm-q8_0` undefined after `require forthbrain.fs`); it was not used
as evidence. `serializer-bound-probe.fs` was run as an extra R9 check.
`partition-probe.fs` was superseded by the two R4 probes written here and was
not run.

## 8. Reproduction

```sh
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1

# previous independent reproductions
gforth-fast tests/performance-remediation-model-free-009i4r1.fs
gforth-fast tests/performance-remediation-smollm2-009i4r1.fs
gforth-fast tests/performance-remediation-cli-rollback-009i4r1.fs
gforth-fast tests/performance-remediation-qwen08b-009i4r1.fs
gforth-fast tests/performance-remediation-qwen27b-009i4r1.fs
python3 -m unittest -v tests.test_parallel_gemv

# new targeted checks
gforth-fast experiments/009i4r2-remediation-verification/r4-partition-window-probe.fs
gforth-fast experiments/009i4r2-remediation-verification/r4-model-window-probe.fs
gforth-fast experiments/009i4r2-remediation-verification/r8-pool-exception-probe.fs
gforth-fast experiments/009i4r2-remediation-verification/serializer-bound-probe.fs

# archive integrity (read-only)
python3 experiments/009i4r2-remediation-verification/tools/verify_archives.py
```

## 9. Session metadata

- Session start: `2026-12-05T18:55:26Z` (first reproduction capture); verification
  completed at `2026-12-05T19:17:05Z` — approximately **22 minutes**, including
  the five model reproductions, the parallel-GEMV suite, the batched-prefill
  subset and the four probes.
- Model: MiniMax-M4 (`openrouter/minimax/minimax-m4`); no subagents.
- No push, no remote interaction, no model downloads.
- Final commit and working-tree state are reported in the completion response.
