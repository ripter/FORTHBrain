# 009I.4R.1 — Findings disposition

Reviewed baseline: `345fe87fe213b10b4084ec352fe3ee86a17a3150`.
Review source: `experiments/009i4r-performance-review/`.

All six significant findings and all five minor findings are corrected and covered
by durable regressions. No finding is silently omitted. The review's coverage and
documentation observations are also dispositioned at the end.

## Significant findings

| ID | Correction | Source | Regression evidence | Status |
|---|---|---|---|---|
| **R1** | `cli-assistant-grow` now copies `cli-asst` into the new allocation before freeing the old one (`move` source/destination orientation corrected). | `tools/cli/cli.fs` | `tests/performance-remediation-model-free-009i4r1.fs`: short, exactly 4096, crossing 4096, 5120, five successive expansions to 20480/32768, UTF-8 at the 4094 boundary, exact stored-text comparison, serialization/reuse, and injected growth-allocation failure. | **Corrected** |
| **R2** | `cgen-continue` now requires the saved `on-layer-done` hook identity and the pending-token provenance boundary. A changed hook rejects continuation; an explicit successful rebuild re-snapshots the hook and permits continuation. Prompt-based incremental reuse keeps its existing hook check. | `src/generate-cached.fs` | `tests/performance-remediation-smollm2-009i4r1.fs`: unchanged hook reuses; changed hook rejects; rebuild under the new hook then continuation matches forced replay logits exactly. | **Corrected** |
| **R3** | `kv-rebuild` saves and restores the committed token history and boundary on failure, then marks the numerical cache invalid. `fb-rebuild` clears logits on both paths and snapshots hooks only after success. Continuation is gated by pending provenance and cache validity, so a partial rebuild cannot skip or double-process committed tokens. | `src/kv-cache.fs`, `forthbrain.fs`, `src/generate-cached.fs` | `tests/performance-remediation-smollm2-009i4r1.fs`: failure after one replayed token restores three committed tokens, invalidates cache, rejects continuation, then a successful retry and forced full replay match logits and history exactly. | **Corrected** |
| **R4** | Qwen's numerical signature and SmolLM2's KV signature now include the live partitioner identity plus a compatibility token. The built-in `partition-align4` policy keeps worker-count changes eligible; any other policy also captures the worker count, so incompatible changes invalidate. No numerical contract was changed. | `src/pool-state.fs`, `src/qwen35-model.fs`, `src/kv-cache.fs` | `tests/performance-remediation-qwen08b-009i4r1.fs`: align4→uniform invalidates and does not reuse; incremental replay and continuation under uniform match forced replay for logits and layer-3 keys. Existing tests retain 8w→4w align4 eligibility and 3w→5w cancellation compatibility. | **Corrected** |
| **R5** | Batched eligibility now requires a known corresponding preparation pair: the batch defer must be the default and the single-token defer must be one of the two built-ins that the default handles (`bf16-prepare-f32` or `bf16-prepare-bf16`). A custom single-token preparation forces the existing sequential `custom-op` fallback. Restoring a built-in restores batching. | `src/batch-ops.fs`, `src/qwen35-model.fs` | `tests/performance-remediation-qwen27b-009i4r1.fs`: custom prepare is invoked 49 times sequentially, forces effective B=1 with `custom-op`, matches sequential logits; restoring `bf16-act-preserve` restores effective B=3 with no fallback and exact parity. | **Corrected** |
| **R6** | The Qwen3.8-27B adapter now wraps initialization, message mirroring, and serialization in one cleanup region. Any copy/serialization failure clears the transient `qchat` view before rethrowing; success also clears it after capturing the length. | `chat/qwen38-27b.fs` | `tests/performance-remediation-model-free-009i4r1.fs`: forced failure of the formatter metadata allocation and forced failure of the second copied turn each leave source history intact with `qchat-turns=0` and capacity 0; a retry succeeds and remains cleaned. | **Corrected** |

**Related eligibility checks inspected for R5.** `op-quant-q8_0-batch-default`
invokes `op-quant-q8_0` per row, so a custom single-token quantizer is not
bypassed. The Q8/F16/BF16 matmul checks already require matching matvec/matmul
pairs, and the F32 matmul check requires the built-in matvec/matmul pair. The
single-token BF16 preparation was the only directly related asymmetry of this
bypass class; it is now gated by the known-pair rule.

## Minor findings

| ID | Correction | Source | Regression evidence | Status |
|---|---|---|---|---|
| **R7** | Batch workspace allocation is transactional. A staging byte counter is published only after all allocations succeed; failure frees every partial buffer and leaves capacity, advertised bytes, and live pointers at zero. | `src/qwen35-model.fs` | `tests/performance-remediation-qwen08b-009i4r1.fs`: third-allocation failure reports capacity 0, advertised 0, all pointers free; retry matches sequential logits. | **Corrected** |
| **R8** | GEMM/SSM submissions now acquire the pool before publishing any worker-visible job field. Dispatch under an acquired pool is separated from lock management; main-slice exceptions are held until workers finish, and wrappers release the pool before rethrowing. `pool-dispatch-and-wait` still waits for workers before propagating a caller-slice failure. | `src/parallel-gemv-q4_0-q8_0.fs`, `src/gemm-native.fs`, `src/ssm-native.fs` | Existing `tests.test_parallel_gemv` lifecycle/stress/concurrency suite passes; `tests/performance-remediation-qwen08b-009i4r1.fs` confirms a rejected locked submission leaves the job row count unchanged. | **Corrected** (rejected-write case); no live concurrent corruption was demonstrated by the review, and none is claimed here. |
| **R9** | All three turn-metadata growers (`chat-session`, `qwen-chat`, optional `smollm2-chat`) check negative counts, the maximum record count (`MAX-CELL / record-bytes`), and doubling overflow before multiplying. The serializer size bound uses checked add/multiply. | `src/chat-session.fs`, `src/qwen-chat.fs`, `tools/cli/smollm2-chat.fs` | `tests/performance-remediation-model-free-009i4r1.fs`: request `2^61+1` is rejected for both stores with capacity unchanged. | **Corrected** |
| **R10** | The CLI distinguishes a post-generation assistant-text commit failure from earlier failures. The exact commit site marks neural state invalid (clearing cache/logits/pending) before the outer rollback pops the user text. A retry performs a full replay and commits. | `tools/cli/cli.fs`, `src/generate-cached.fs`, `forthbrain.fs` | `tests/performance-remediation-cli-rollback-009i4r1.fs`: prior texts survive, cache invalid, pending dropped, retry reused 0 tokens with `state-invalidated`, four turns committed. | **Corrected** |
| **R11** | `qchat-build` uses a zero-trip `?do` loop, so formatting an empty Qwen3.8 conversation after `chat-init`/`chat-clear` no longer dereferences a null metadata store. | `src/qwen-chat.fs` | `tests/performance-remediation-model-free-009i4r1.fs`: empty generic serialization and direct empty `qchat-build` both succeed. | **Corrected** |

## Review coverage and documentation notes

| ID | Disposition |
|---|---|
| **T1** | The missing real accumulator/adapter/allocation stages are now durable regressions (`performance-remediation-model-free-009i4r1.fs`, `performance-remediation-cli-rollback-009i4r1.fs`). The independent long-growth probe checks stored bytes, not only length. |
| **T2** | Added durable continuation/hook, failed-rebuild, custom BF16 preparation, partitioner, cancelled-chunk, scratch-OOM, and assistant-commit-failure probes. |
| **D1** | Archive populations are labelled explicitly. This remediation compares **tracked files under `experiments/` at the remediation start** (1,076 files) and reports ignored artifacts separately (12). |
| **D2** | The remediation performance report keeps prefill, TTFT, decode, and total endpoints separate; no end-to-end multiplier is claimed. |
| **D3** | Numeric thresholds and host metadata are reported as measured; no physical thread-placement claim is made. The bounded 27B check is explicitly a four-prefill, no-decode comparison. |

## Deferred or unresolved

None of the eleven review findings is deferred. No substantial architectural work
was required. R001 and F03 were not reopened.
