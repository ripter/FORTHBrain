# 009I.4R.3 — Pool exception safety, partition compatibility, worker containment

**Assignment:** bounded correction of the residual findings identified by the
independent MiniMax verification in 009I.4R.2 (V1, V2), the additionally
observed worker-side exception failure, and the R9-adjacent `chat-history-bytes`
checked-arithmetic point. Preparation for hardware-specific numerical kernel
research. Verified with the archived 009I.4R.2 reproductions and new durable
regressions with bounded timeouts.

- **Starting commit (expected and actual):** `e6a3169e7eb779647ba3d2fae4181e9cf5a9c9b8`
- **Verified archives (read-only):** `experiments/009i4r2-remediation-verification/`
  (untouched; `tools/verify_archives.py` reused with only the start commit
  changed) and both recovery drafts.
- **Model used:** local models only. SmolLM2-135M-Instruct-Q4_0
  (`build/models/`), Qwen3.5-0.8B-UD-Q8_K_XL (`../localGGUF/`);
  Qwen3.8-27B-UD-Q8_K_XL metadata via the archived window probe. No subagents;
  no Claude or Anthropic models; nothing pushed.

## 1. Disposition

| Finding | Disposition | Evidence |
|---|---|---|
| **V1** — four M ≤ 64 inline GEMV paths (`pool-gemv-q8_0`, `pool-gemv-q4_1`, `pool-gemv-f16`, `pool-gemv-bf16`) could strand `pool-busy` when a replaceable kernel throws | **Corrected.** All four inline branches run the kernel under `catch` and release the pool before rethrowing (the same pattern as `pool-gemm-dispatch`). No other behaviour changes; the M ≤ 64 path still publishes nothing. | `evidence/pool-exception-safety.log`, before/after R8 probes |
| **V2** — `pool-partition-compat-nw` returned 0 for align4 at every worker count although `partition-align4` delegates to `partition-uniform` whenever M < 4·nw | **Corrected.** The token now reflects the effective partition regime: it returns the live worker count unless the bound architecture publishes a partitioned-minimum-M bound (`pool-partition-min-m`) proving M ≥ 4·nw for every partitioned shape. Architectures publish the bound from the actual loaded tensor directory at alloc time (no hardcoded model dimensions); with no bound the rule is conservative. | `evidence/partition-compat.log`, `evidence/qwen35-worker-reuse.log` |
| **Worker-side exception** — a throwing worker kernel terminated its worker thread while the dispatcher waited forever | **Corrected (bounded).** Worker slices run under `catch`; errors are recorded and communicated to the dispatcher, completion accounting is preserved, the pool is released and reusable, and subsequent submissions succeed. Scheduler design unchanged. Corrupted memory / illegal instructions / process crashes are not recovered (out of scope). | `evidence/after-worker-side-throw.log`, `evidence/worker-exception.log`, `evidence/worker-exception-smollm2.log` |
| **R9 note** — `chat-history-bytes` remained an unchecked raw sum | **Corrected (small).** Accumulation now uses `chat-checked+`; a pre-wrapped record length throws at the accumulation site instead of returning a wrapped sum. Ordinary values are unchanged. | `evidence/chat-history-bytes.log` |

## 2. Changes (all in `src/`)

- `pool-state.fs` — `pool-partition-min-m` (published partitioned-min-M bound;
  0 = unknown → conservative); `pool-partition-compat-nw` rewritten per V2;
  `(gemv-dispatch-single)` caller-slice shim for the inline GEMV paths.
- `model-native.fs`, `f16-native.fs`, `bf16-native.fs` — the four inline GEMV
  wrappers now catch a throwing kernel, release the pool, and rethrow (V1).
- `parallel-gemv-q4_0-q8_0.fs` — `pool-worker-error`; worker slices run under
  `catch` and record the first (last-writer) error before the normal completion
  handshake; `pool-dispatch-and-wait` clears the cell at dispatch start and
  propagates the caller-slice error (precedence) or the recorded worker error
  after every worker has completed its handshake. Worker loop, barriers,
  wake/sleep protocol, and accounting otherwise unchanged.
- `brain.fs` — `brain-min-partitioned-m` (smallest 2-D row count above 64 of
  the loaded Brain tensor directory).
- `qwen35-model.fs`, `kv-cache.fs` — publish the bound at `q35m-alloc` /
  `kv-alloc`; reset it to 0 (conservative) at `q35m-free` / `kv-free`.
- `chat-session.fs` — `chat-history-bytes` uses `chat-checked+`.

During the first broad discovery the new tensor scan leaked one data-stack item
(`brain-n-tensors` pushed its count before the local binding took the zero),
shifting `depth` by one after every model allocation; nine lifecycle/depth
regressions caught it. Fixed by re-querying the count inside the loop
(commit `b280903`); the raw failing log is preserved in
`evidence/broad-unittest-leak-detection.log` and the corrected broad run is
the final regression result.

No mathematical contract, replaceable-operation, or experimental-model
restriction changed. No hardware optimization, no new kernels, no API work.

## 3. Before / after reproductions (raw captures in `evidence/`)

Reused the 009I.4R.2 independent probes unchanged at the starting commit and at
the corrected code:

| Probe (009i4r2 archive) | Before (exit 0) | After |
|---|---|---|
| `r8-pool-exception-probe.fs` | `GEMV_Q8_INLINE_M16_THROW_POOL_BUSY=1` and `...SUBSEQUENT_POOL_CALL_REJECTED=1` for all four inline formats; GEMM singleton and dispatch path already clean | all four inline paths `THROW_POOL_BUSY=0`, `SUBSEQUENT_POOL_CALL_REJECTED=0`; live-worker ordering, GEMM and dispatch markers unchanged |
| `r4-partition-window-probe.fs` | `IDENTITY nw=3 xt=partition-align4 compat_nw=0` and the same at nw=17, while `ALIGN4_NW3_VS_NW17_DIFFERENT_ROWS=2` | token now reports the worker count (`compat_nw=3`) and the probe's old assertion fails by design — see `partition-compat` regression for the corrected token table |
| `r4-model-window-probe.fs` | no validated-model matrix in the fallback window | identical (models unchanged) |
| `serializer-bound-probe.fs` | `RAW_HISTORY_BYTES=1` (wrap invisible upstream) | accumulation site now throws on the synthetic pre-wrapped lengths — the R9 raw-sum gap is closed |
| worker-side throw (new probe, bounded) | **hang**: process still alive after 25 s with no completion (pre-fix worker body) | `WORKER_THROW_ERR=-943` + `WORKER_THROW_COMPLETED`, exit 0 |

## 4. Exception recovery behaviour

- Inline throw: error code propagated unchanged (-943), pool released,
  kernel slot untouched, `pool-dispatch-empty` and further submissions succeed.
- Dispatch throw (M > 64): pool released, `job-kernel-xt` restored, retry
  byte-exact against the pre-failure reference.
- Worker-only throw (caller slice succeeds): the recorded worker error
  propagates only after all workers completed their handshake; the failing
  worker survives and the next valid dispatch is byte-exact.
- Three workers, one throwing: the remaining worker finishes; accounting
  intact; error propagates at the completion boundary.
- Model level (SmolLM2, 2 workers, throwing job kernel during a real prefill):
  the prefill fails with the kernel error instead of hanging, reusable state
  is invalidated (`fb-cache-valid? == 0`), and after restoring the kernel a
  subsequent full prefill reproduces the baseline logits byte-exactly.
- Nested-submission rejection with a live worker remains correct (three nested
  submissions rejected, worker finishes before the exception propagates, pool
  released, slice XT restored, pool reusable).

## 5. V2 behaviour (token table, `pool-partition-min-m` = β)

| partitioner | β | nw | token |
|---|---|---|---|
| align4 | none (0) | any | nw (conservative) |
| align4 | 65 | 3, 16 | 0 (aligned: 4·16 = 64 ≤ 65) |
| align4 | 65 | 17 | 17 (fallback: 4·17 = 68 > 65) |
| align4 | 192 | 3…32 | 0 (4·32 = 128 ≤ 192) |
| uniform (custom) | any | any | nw |

The synthetic M=65 K=128 reproduction: nw=3 and nw=16 outputs are byte-identical
and the token is equal; nw=17 changes two output rows and the token changes,
so a worker-count change across the boundary invalidates while changes inside
the aligned regime are reused. Published bounds from the validated models:
SmolLM2 192, Qwen3.5-0.8B 512; Qwen3.8-27B partitioned min ≥ 128 (window probe)
— all worker counts 1..32 stay token-0 (reuse preserved), verified at the model
level for SmolLM2 (published bound + token) and Qwen3.5-0.8B (3→16 worker
change keeps the cache valid and the continuation reuses the committed prefix;
a non-align4 policy still invalidates).

## 6. Numerical parity

- Qwen3.5-0.8B remediation probe (`performance-remediation-qwen08b-009i4r1.fs`,
  unchanged): `QWEN_CANCEL_RETRY_LOGITS_EXACT=1`, `BATCH_OOM_RETRY_EXACT=1`,
  `PARTITION_INVALIDATION_REPLAY_EXACT=1`, `PARTITION_CONTINUATION_MATCHES_REPLAY=1`,
  `REJECTED_GEMM_JOB_ROWS_UNCHANGED=1` — all pass.
- SmolLM2 and model-free and CLI-rollback remediation probes: all pass
  (unchanged markers).
- `tests.test_parallel_gemv` 4/4 (55,857 output-row checks).
- Batched prefill / incremental reuse / conversation usability: 16/16.
- Broad discovery: see `regression-results.json`.

## 7. Performance sanity

`tools/perf-sanity-009i4r3.fs`, run at the starting commit and after the fixes
(identical code path except the inline catch boundary), three repetitions each
(ns/op; medians):

| benchmark | before | after |
|---|---|---|
| inline q8 M=16, nw=1 | 41 / 39 / 36 ns | 41 / 37 / 37 ns |
| inline q8 M=16, nw=3 | 39 / 37 / 36 ns | 39 / 37 / 37 ns |
| dispatch q8 M=257, nw=1 | 579 / 524 / 535 ns | 536 / 500 / 515 ns |
| dispatch q8 M=257, nw=3 | 488 / 463 / 460 ns | 457 / 454 / 464 ns |
| GEMM singleton M=16 | 56 / 49 / 52 ns | 51 / 49 / 52 ns |

No material change; the inline catch boundary is within run noise.

## 8. Regression results

Focused: `tests.test_pool_safety_009i4r3` (6 tests, each probe under a hard
process timeout so a failed implementation cannot hang the suite),
`tests.test_parallel_gemv` (4), batched/incremental/usability (16), plus the
five archived remediation probes — all pass. Broad discovery after the
corrections stabilized: **273/273 passing, 0 failures, 0 errors, 0 skips** in
1,679.5 s (up from the 267/267 baseline by exactly the six new tests). The
first broad run caught a data-stack leak in the new tensor scan (nine
lifecycle/depth regressions); it was fixed (`b280903`) and the corrected run
above is the final result. See `regression-results.json` and
`evidence/broad-unittest.log`.

## 9. Remaining limitations

- Pre-existing pool instability with the wider native module set: loading the
  f16/bf16 native modules before/around the parallel pool can trigger
  nondeterministic SIGILL (illegal instruction) or, rarely, wrong values in a
  worker-parallel dispatch. This reproduces with the pre-fix code (verified by
  reverting only the worker-body change), so it is not introduced by this
  correction, and the assignment explicitly excludes illegal-instruction
  recovery. The worker-containment regression therefore runs in the minimal
  module configuration (20/20 clean runs) where the behaviour is stable; the
  model-level probes run the real stack and pass.
- The dispatcher cannot recover from memory corruption, illegal instructions,
  or process-level crashes (unchanged; excluded by scope).
- `pool-partition-min-m` is bound by the architectures that publish it
  (qwen35, kv-cache/SmolLM2). Any other architecture that binds persistent
  state must also publish its bound; the default is conservative.
- The worker-keepalive handshake records the *last* error when several workers
  throw in one job; the dispatcher propagates exactly one error code.

## 10. Archive integrity and Git

`tools/verify_archives.py` (adapted from 009I.4R.2 with only the start commit
changed), run at the completion commit:

- historical tracked population under `experiments/` at the verification start:
  **1,120 files**; manifest SHA-256
  `4cf1474675e092cf6359c5d211c4c2344d09e51d284caf228cee99a63bd2acd1`;
- missing: 0; changed: 0; both recovery drafts still match their recorded
  SHA-256 and remain untracked; 12 ignored artifacts reported separately;
- this archive's own files are listed separately and excluded from the
  historical population; the 009I.4R.2 archive is byte-for-byte untouched.
- Pre-existing untracked files in the 009I.4R.2 archive directory are untouched.

## 11. Reproduction

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1

# new regressions (bounded timeouts)
python3 -m unittest -v tests.test_pool_safety_009i4r3

# archived reproductions (after-state as documented in section 3)
gforth-fast experiments/009i4r2-remediation-verification/r8-pool-exception-probe.fs
gforth-fast experiments/009i4r2-remediation-verification/r4-model-window-probe.fs
gforth-fast experiments/009i4r3-pool-safety/evidence/worker-side-throw-probe.fs

# performance sanity
gforth-fast experiments/009i4r3-pool-safety/tools/perf-sanity-009i4r3.fs

# archive integrity (read-only)
python3 experiments/009i4r3-pool-safety/tools/verify_archives.py
```

## 12. Session metadata

- Session start: reproduction capture at
  `e6a3169e7eb779647ba3d2fae4181e9cf5a9c9b8`; corrections, regressions,
  focused validation, then one broad discovery after stabilization.
- Model: DeepSeek V4 Flash (OpenCode harness); no subagents; no Claude or
  Anthropic models.
- Final commit and working-tree state are reported in the completion response.
