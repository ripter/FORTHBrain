# Existing Regression Disposition

Starting commit: `06c1fa57d1a77fbe75e87a22471fbbcdb70de70e`.

Two `tests.test_kv_cache` cases failed at the start of 009D. Both were reproduced
before any 009D change.

## `test_02_four_way_cached_vs_uncached_equivalence_seq_1_to_128`

**Cause: outdated test setup, not a numerical execution defect.**

The generated test loaded the native KV/attention stack, so cached generation used
`op-attn-cached=causal-gqa-attn-cached-neon-stages`. Uncached generation used
`model-forward-last`, whose full-sequence path uses `op-attn=causal-gqa-attn-f32`.
The test required bit-identical cached vs uncached logits while comparing two
different attention implementations. The observed `seq8_real` maximum absolute
difference was `0.6063289642333984`, cosine `0.999740...`.

**Correction:** the test now selects `attn-use-portable` before both paths. This
restores the intended same-operation comparison and passes the exact `0.0`
bit-identical criterion. Native cached attention remains covered by `test_04` and
the dedicated attention suite.

## `test_03_cache_lifecycle_validity_and_failure_recovery`

**Cause: actual stack-hygiene defect in the native attention registration, not a
KV numerical defect.**

`src/kv-cache-native.fs` registered four candidates with top-level
`backend-register` calls and did not discard the returned candidate indices. The
test's final `depth 0=` correctly detected four leftover cells (`0 1 2 3`) and
reported `DEPTH=4`.

**Correction:** append `drop` to each registration. The full lifecycle test now
passes without changing any tolerance or deleting the stack-depth check.

## Result

`python3 -m unittest -v tests.test_kv_cache` now passes **4/4**. Both changes are
test/setup or stack-hygiene fixes, not numerical tolerance relaxations.
