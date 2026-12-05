# Reproducing 009I.4R

Run from the repository root with Gforth 1.0.2 and the existing Apple ARM64 libraries in `build/`. The same Qwen GGUFs used in 4A–4D.1 are assumed in `../localGGUF/`; alternatively set `FORTHBRAIN_QWEN35_08B` and `FORTHBRAIN_QWEN38_27B` to their local paths. The SmolLM2 fixture uses `build/models/SmolLM2-135M-Instruct-Q4_0.gguf`. Archived and independently checked identities are listed in [independent-validation-results.json](independent-validation-results.json).

```sh
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1
r=experiments/009i4r-performance-review

for probe in conversation-probes smollm2-continuation qwen-chunk-recovery qwen27b-bf16-prep; do
  /usr/bin/time -p env MallocPreScribble=1 gforth-fast "$r/$probe.fs"
done

gforth-fast src/chat-session.fs -e \
  's" qwen38-27b" chat-select-id drop chat-init : build-empty chat-build-alloc drop free throw ; '"'"' build-empty catch . cr bye'
```

The probes exit successfully once their controls have passed and print the measured defect values. For example, a zero in `LOGITS_EQUAL_SEQ` is an observed defect, not a skipped assertion. The flags are recorded as `0`/`1`.

| Probe | Expected observations at reviewed revision | Raw capture |
|---|---|---|
| `conversation-probes.fs` | 0/4096 preserved bytes at growth; injected formatter OOM `-59` leaves one temporary turn; impossible direct metadata sizes are accepted; assistant commit OOM restores text but advances neural state; subsequent distinct prompt replays | [output](evidence/conversation-probes.log) |
| `smollm2-continuation.fs` | Old KV changes full logits vs forced replay; failed rebuild leaves one committed token; old pending token is accepted at the second position | [output](evidence/smollm2-continuation.log) |
| `qwen-chunk-recovery.fs` | Cancellation rollback and scratch-OOM retries are exact; failed scratch advertises more memory than remains allocated; rejected pool submission writes its descriptor; partition change reuses stale state | [output](evidence/qwen-chunk-recovery.log) |
| `qwen27b-bf16-prep.fs` | Built-in B=3 is byte-identical to B=1; custom activation B=3 falls through with one prepare call instead of 49 and different logits | [output](evidence/qwen27b-bf16-prep.log) |
| Empty Qwen3.8 session | `-9` error when asked to format with zero turns immediately after `chat-init` | [output](evidence/empty-serializer.log) |

`conversation-probes.first.log` preserves a fixture stack-underflow after the growth and formatter observations (the harness discarded the allocated output address before `free`); it was corrected and rerun. `qwen27b-bf16-prep.first.log` preserves the first BF16 intervention attempt: zeroing the LM-head input masked the trunk change in logits. The final probe keeps the final projection's input intact. The two other `.first.log` files contain the initial scope of those probes, before the rebuild/allocator checks were added.

## Selected existing regressions

```sh
python3 -m unittest -v \
  tests.test_performance_009i4a.TestPerformance009I4A.test_01_engine_worker_lifecycle_and_bit_exact_parallel_ssm

python3 -m unittest -v \
  tests.test_performance_009i4a.TestPerformance009I4A.test_02_env_forthbrain_workers_and_cli_workers_command \
  tests.test_incremental_conversation_009i4c.TestIncrementalConversation009I4C.test_01_smollm2_incremental_correctness_and_invalidation \
  tests.test_incremental_conversation_009i4c.TestIncrementalConversation009I4C.test_02_qwen08b_incremental_correctness_and_invalidation \
  tests.test_batched_prefill_009i4d.TestBatchedPrefill009I4D.test_01_batch_operation_contract_portable \
  tests.test_batched_prefill_009i4d.TestBatchedPrefill009I4D.test_02_native_batched_gemm_exactness \
  tests.test_batched_prefill_009i4d.TestBatchedPrefill009I4D.test_04_qwen08b_comprehensive_batched_prefill_correctness \
  tests.test_conversation_usability_009i4d1.TestConversationUsability009I4D1
```

The first command took 0.55 s wall clock (one test); the other ten tests took 139.73 s ([capture](evidence/focused-regression.log)). Neither command runs the archived 27B regression.

## Read-only evidence checks

```sh
python3 "$r/audit-evidence.py" | diff - "$r/evidence/archived-metrics.json"
python3 "$r/verify-archives.py" | diff - "$r/archive-integrity.json"
gforth src/arm64/generate-gemm.fs | cmp - build/gemm-forth-neon.s
git status --short
```

The archive script prints JSON without touching any archive. On a different checkout, the optional ignored `build/009i4c/start-manifest.json` and its ignored source artifacts may be absent; then compare the tracked counts/checksums and recovery draft entries independently of the optional local-manifest section.
