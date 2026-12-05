# 009I.4R.1 — Performance review remediation

**Status: complete.** All six significant defects and all five minor defects from
the independent 009I.4R review are corrected, covered by durable regressions, and
independently reproduced as passing. No critical defect was claimed by the review.

- **Starting commit:** `345fe87fe213b10b4084ec352fe3ee86a17a3150`
- **Review archive:** `experiments/009i4r-performance-review/` (read-only)
- **Commit model:** DeepSeek V4.1 Flash 1017 (`openrouter/deepseek/deepseek-v4.1-flash-1017`)
- **Starting working tree:** only the two pre-existing untracked recovery drafts
  `tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs`.
- **Final commit:** recorded in the completion response and by `git log -1`; this
  report is part of that commit. See also [regression-results.json](regression-results.json).

## 1. Scope and architectural decision

The remediation is bounded to the review's confirmed defects. It does not add
kernels, autotuning, an API server, Brainware, vision/mmproj, Qwen4, graphical
interfaces, new architectures, or general refactoring. R001 and F03 were not
reopened.

Where an optimized path could not prove that it preserved a replaceable operation
or execution policy, the correct fallback is used:

- custom BF16 preparation forces the existing sequential prefill schedule;
- a changed layer hook or mismatched pending boundary rejects continuation;
- a partition-policy change that is not the validated built-in policy
  invalidates reusable state;
- a failed assistant-text commit invalidates the advanced neural sequence instead
  of allowing it to be silently reused.

## 2. Significant corrections

| ID | Correction | Primary sources |
|---|---|---|
| **R1** | Assistant stream growth copies the existing prefix to the new allocation before freeing the old one. | `tools/cli/cli.fs` |
| **R2** | Continuation checks the saved layer-hook identity and the committed boundary that produced the pending token. A changed hook rejects; an explicit successful rebuild re-snapshots and allows continuation. | `src/generate-cached.fs`, `forthbrain.fs` |
| **R3** | Failed SmolLM2 rebuild restores the committed token history/boundary and invalidates the numerical cache. Pending provenance prevents skipped or double-processed tokens. | `src/kv-cache.fs`, `forthbrain.fs`, `src/generate-cached.fs` |
| **R4** | Qwen and SmolLM2 signatures include the live partitioner identity and a compatibility token. Built-in `partition-align4` worker-count changes stay eligible on the validated model dimensions; other policies capture the worker count. | `src/pool-state.fs`, `src/qwen35-model.fs`, `src/kv-cache.fs` |
| **R5** | Batched preparation requires a known corresponding single/batch pair. A custom single-token BF16 preparation forces the sequential `custom-op` fallback. Restoring a built-in restores batching. | `src/batch-ops.fs`, `src/qwen35-model.fs` |
| **R6** | Qwen3.8-27B initialization, message mirroring, and serialization share one cleanup region; the transient formatter view is always released on failure and success. | `chat/qwen38-27b.fs` |

## 3. Minor corrections

| ID | Correction |
|---|---|
| **R7** | Batch workspace allocation is transactional: staging bytes are published only on complete success; partial buffers are freed on failure. |
| **R8** | GEMM/SSM submissions acquire the pool before publishing job fields; main-slice exceptions are held until workers finish; wrappers release before rethrowing. |
| **R9** | All turn-growth helpers reject negative counts, excessive counts (`MAX-CELL / record-bytes`), and doubling overflow; serializer size arithmetic is checked. |
| **R10** | A failed post-generation assistant-text commit invalidates cache/logits/pending while preserving authoritative text; the retry performs a full replay. |
| **R11** | Empty Qwen3.8 serialization uses a zero-trip `?do` loop. |

Full per-finding dispositions are in [findings-disposition.md](findings-disposition.md).

## 4. Before/after reproduction

The independent probes were preserved unchanged. Corrected descendants add stronger
success assertions and durable coverage. Raw captures are under `evidence/before/`
and `evidence/after/`; the mapping is in
[before-after-reproductions.md](before-after-reproductions.md).

Representative before → after results:

| Finding | Before | After |
|---|---|---|
| R1 | 0/4096 prefix bytes preserved; stored reply corrupt | 4096/4096, 5120/5120, 20480/20480, UTF-8 boundary exact, OOM safe |
| R2 | continuation accepted after hook change; logits differed | changed hook rejected; rebuild + continuation matches replay |
| R3 | failed rebuild left `used=1`, valid cache; two tokens skipped | boundary restored to 3, cache invalid, continuation rejected; retry matches replay |
| R4 | partition change reused 6 tokens; logits/keys differed | invalidated, reused 0; incremental replay and continuation match forced replay |
| R5 | custom prepare bypassed; B=3, 1 prepare call, logits differed | sequential fallback, custom called, logits exact; built-in restores B=3 |
| R6 | one transient turn and 8 slots survived failure | `qchat-turns=0`, capacity 0 |
| R7 | advertised 86016 B, 57344 B live after OOM | advertised 0, all buffers free |
| R8 | rejected submission changed rows 111→65 | rows remain 111 |
| R9 | `2^61+1` accepted by both growers | rejected with unchanged capacity |
| R10 | failed commit left advanced valid cache | cache invalid, pending dropped, retry full replay |
| R11 | empty serialization returned `-9` | serializes successfully |

## 5. Numerical and regression validation

Models used, without downloads:

- SmolLM2 `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` (model-free fixtures too);
- Qwen3.5-0.8B `../localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf`;
- Qwen3.8-27B `../localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` for one bounded
  four-prefill BF16 check with no decode or timing claim.

Built-in numerical parity retained:

- Qwen0.8B batched prefill and cancellation retry match sequential logits exactly
  (`QWEN_CANCEL_RETRY_LOGITS_EXACT=1`, `BATCH_OOM_RETRY_EXACT=1`).
- 27B built-in B=1 and B=3 match exactly (`BUILTIN_27B_BATCH_LOGITS_EXACT=1`).
- Custom BF16 preparation fallback matches sequential; restored built-in batching
  matches sequential and reports no fallback.
- SmolLM2 rebuilt continuation/recovery matches independent forced full replay.
- Qwen0.8B partition-changed replay and continuation match forced replay for full
  logits and layer-3 keys.
- Dynamic history, UTF-8 streaming, exact-prefix reuse, batched prompt processing,
  native workers, profiles, activation interventions, replaceable operations,
  context exhaustion, and the 27B restrictions are covered by the existing suite
  plus the new regressions.

Focused suites run during implementation: 17 incremental/batched/performance
tests, 20 conversation/KV/attention tests, and 42 Qwen/public/parallel tests, all
passing. The single final broad discovery ran after corrections stabilized:
**267/267 passing, 0 failures, 0 errors, 0 skips** in 1,691.939 s
(up from the previous 262/262 baseline, exactly the five new regressions). The
result is recorded in [regression-results.json](regression-results.json) and
`evidence/broad-unittest.log`.

## 6. Performance sanity

A bounded check reused the archived 009I.4D five-turn benchmark without modifying
it: Qwen0.8B incremental B=8, Qwen0.8B forced B=8, and SmolLM2 incremental B=8,
three repetitions each. Ratios versus the archived Qwen0.8B incremental B=8
baseline (this run / archive):

| Endpoint | Ratio |
|---|---|
| cumulative prefill | 0.9886 |
| cumulative TTFT | 0.9885 |
| cumulative decode | 0.9743 |
| cumulative total | 0.9851 |
| turn-5 TTFT | 0.9757 |

No material regression (threshold 1.35×). Normal compatible execution still uses
effective batch 8 with no fallback, and turns 2–5 reused nonzero cached prefixes.
Details are in [performance-sanity-results.json](performance-sanity-results.json).
No new optimization was attempted.

## 7. Archive integrity and Git

[archive-integrity.json](archive-integrity.json) compares all tracked historical
archive files under `experiments/` at the remediation start:

- historical tracked population: **1,076 files**;
- manifest SHA-256: `c3ff6a0de783724139bf6a612d59f51d031e7f614e2f04472f8a645837b38ef7`;
- missing: 0; changed: 0;
- both recovery drafts still match their original SHA-256 and remain untracked;
- 12 ignored artifacts under `experiments/` are reported separately and are not
  part of the historical integrity population;
- new remediation files are listed separately and excluded from the historical
  population.

Nothing was pushed. Model weights, generated binaries, private configuration, and
unrelated changes are not committed.

## 8. Remaining limitations

- R8's corrected ordering was exercised with a rejected submission under an
  externally held pool, as in the review. No live concurrent controller
  corruption was demonstrated or claimed.
- Built-in `partition-align4` worker-count compatibility remains eligible based on
  the validated model dimensions and the existing bit-identity tests (1w vs 10w,
  8w→4w, 3w→5w). Custom partitioners additionally capture the worker count.
- The 27B validation is intentionally narrow (four three-token prefills, no decode
  or timing comparison), matching the review's scope.
- No general tokenizer, terminal, or numerical-kernel research was undertaken.

## 9. Reproduction

```sh
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1

gforth-fast tests/performance-remediation-model-free-009i4r1.fs
gforth-fast tests/performance-remediation-smollm2-009i4r1.fs
gforth-fast tests/performance-remediation-cli-rollback-009i4r1.fs
gforth-fast tests/performance-remediation-qwen08b-009i4r1.fs
gforth-fast tests/performance-remediation-qwen27b-009i4r1.fs

python3 -m unittest -v tests.test_performance_remediation_009i4r1
python3 experiments/009i4r1-performance-remediation/tools/bench_sanity.py
python3 experiments/009i4r1-performance-remediation/tools/verify_archives.py
```

All five probe programs end in `009I4R1_*_OK`.

## 10. Session metadata and final Git state

- Work started at `2026-12-05T17:33:28Z` (first before-capture) and completed in
  approximately **50 minutes**, including the single 28-minute broad regression.
- Model: DeepSeek V4.1 Flash 1017 (`openrouter/deepseek/deepseek-v4.1-flash-1017`),
  no subagents, no Claude/Anthropic models.
- Final working tree after the remediation commit: clean except the two
  pre-existing untracked recovery drafts, preserved byte-for-byte and deliberately
  not committed.
- Nothing was pushed.
