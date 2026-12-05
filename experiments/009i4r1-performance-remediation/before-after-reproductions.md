# 009I.4R.1 — Before/after reproductions

The independent review probes in `experiments/009i4r-performance-review/` are
preserved byte-for-byte. They assert the reviewed defect behaviour, so the
remediation uses corrected descendants with stricter success assertions rather
than editing the historical probes.

Environment:

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1
```

Before logs were captured at `345fe87fe213b10b4084ec352fe3ee86a17a3150` with:

```sh
r=experiments/009i4r-performance-review
/usr/bin/time -p env MallocPreScribble=1 gforth-fast "$r/conversation-probes.fs"
/usr/bin/time -p env MallocPreScribble=1 gforth-fast "$r/smollm2-continuation.fs"
/usr/bin/time -p env MallocPreScribble=1 gforth-fast "$r/qwen-chunk-recovery.fs"
/usr/bin/time -p env MallocPreScribble=1 gforth-fast "$r/qwen27b-bf16-prep.fs"
gforth-fast src/chat-session.fs -e \
  's" qwen38-27b" chat-select-id drop chat-init : build-empty chat-build-alloc drop free throw ; '"'"' build-empty catch . cr bye'
```

After logs use:

```sh
gforth-fast tests/performance-remediation-model-free-009i4r1.fs
gforth-fast tests/performance-remediation-smollm2-009i4r1.fs
gforth-fast tests/performance-remediation-cli-rollback-009i4r1.fs
gforth-fast tests/performance-remediation-qwen08b-009i4r1.fs
gforth-fast tests/performance-remediation-qwen27b-009i4r1.fs
```

Raw captures are in `evidence/before/` and `evidence/after/`.

| ID | Reviewed observation (before) | Corrected observation (after) | Marker |
|---|---|---|---|
| **R1** | `GROWTH_PREFIX_MATCHED_BYTES=0 /4096`; first retained byte 0. | Short 100/100; first boundary 4096/4096; 5120/5120; 20480/20480 at capacity 32768; UTF-8 boundary 4/4 at offset 4094; byte-exact stored reply survives serialization and a later turn; injected growth OOM preserves all 4096 bytes and recovers. | `GROWTH_FIRST_BOUNDARY_PREFIX_BYTES=4096/4096`, `GROWTH_OOM_SAFE=1` |
| **R2** | `SMOLL_CONTINUE_LOGITS_EQUAL_REPLAY=0`; a changed layer hook was accepted for continuation. | Unchanged hook reuses. Changed hook rejects continuation. An explicit rebuild under the new hook then continuation matches forced replay logits byte-for-byte. | `SMOLL_CHANGED_HOOK_CONTINUATION_REJECTED=1`, `SMOLL_REBUILT_CONTINUATION_LOGITS_EQUAL_REPLAY=1` |
| **R3** | Failed rebuild left `USED=1 CACHE_VALID=1`; continuation used 2 tokens and inserted the old pending token as token 2. | Failed rebuild restores `used=3`, invalidates cache, preserves the original three-token history, and rejects continuation. A successful retry plus continuation matches forced full replay logits and history. | `SMOLL_FAILED_REBUILD_RESTORED_BOUNDARY=1`, `SMOLL_FAILED_REBUILD_RECOVERY_MATCHES_REPLAY=1` |
| **R4** | `PARTITION_CHANGED_CACHE_VALID=1`, `REUSED=6`, logits and layer-3 keys differed on forced replay. | Changing align4→uniform invalidates the cache and reuses 0 tokens. Incremental replay under uniform matches forced replay logits and layer-3 keys. A subsequent uniform-policy continuation also matches forced replay. Restoring align4 invalidates again. | `PARTITION_INVALIDATION_REPLAY_EXACT=1`, `PARTITION_CONTINUATION_MATCHES_REPLAY=1` |
| **R5** | `CUSTOM_BF16_EFFECTIVE_BATCH=3 FALLBACK=none PREP_CALLS=1 LOGITS_EQUAL_SEQ=0`. | Custom prepare forces `effective batch=1`, `fallback=custom-op`, invokes the custom operation, and matches sequential logits. Restoring built-in preparation restores effective B=3, no fallback, and exact parity. | `CUSTOM_BF16_FALLBACK_EXACT=1`, `RESTORED_BUILTIN_BATCHING_OK=1` |
| **R6** | `FORMAT_OOM=-59 TRANSIENT_TURNS=1 TRANSIENT_CAPACITY=8`; `TRANSIENT_TURNS_AFTER_GENERIC_CLEAR=1`. | Forced second-copy failure leaves source history intact, `qchat-turns=0`, capacity 0. Generic clear does not revive it. Retry succeeds and stays cleaned. | `FORMATTER_OOM_TRANSIENT_RELEASED=1` |
| **R7** | `BATCH_OOM=-59 CAP=0 ADVERTISED_BYTES=86016 LIVE_BYTES=57344`. | `BATCH_OOM=-59 CAP=0 ADVERTISED_BYTES=0 LIVE_VALUES_FREE=1`; retry exactly matches sequential logits. | `BATCH_OOM_RETRY_EXACT=1` |
| **R8** | `REJECTED_GEMM_JOB_ROWS=65` after a locked submission. | Job row count stays 111; the submission is rejected before publishing fields. Existing worker stress/race regressions pass. | `REJECTED_GEMM_JOB_ROWS_UNCHANGED=1` |
| **R9** | `WRAPPED_GENERIC_CAP=2305843009213693953`, `WRAPPED_QWEN_CAP=2305843009213693953`. | Both growth helpers reject `2^61+1` with unchanged capacity; checked serializer arithmetic rejects overflow. | `SIZE_OVERFLOW_REJECTED=1` |
| **R10** | Assistant-commit OOM left `CONTEXT_BEFORE=32 AFTER=47 CACHE_VALID=1`; the retry happened to detect a prefix mismatch. | Prior text is restored, `CACHE_VALID=0`, pending state is dropped, and the retry reuses 0 tokens with `state-invalidated`, then commits the full exchange. | `ASSISTANT_OOM_RETRY_FULL_REPLAY=1` |
| **R11** | Empty Qwen3.8 serialization immediately after `chat-init` returned `-9`. | Empty generic serialization and direct empty `qchat-build` both return a non-empty prompt. | `EMPTY_SERIALIZER_OK=1` |
