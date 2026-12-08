# 010B.R — Numerical Evidence Review

**Assignment:** FORTHBrain 010B.R — Independent standalone server verification
**Reviewer model:** MiniMax-M4 (`minimax/minimax-m4`)

This document reviews the archived complete-logit numerical evidence from
010B.3 (Qwen3.5-0.8B) and 010B.4 (Qwen3.8-27B), checks internal arithmetic
consistency, assesses whether the compared vectors could be duplicate prefill
captures, and records the independent numerical reproduction performed in this
review.

---

## 1. What the comparisons claim

Both archives compare **complete FP32 logit vectors** — `248,320` floats,
`993,280` bytes — between an API-driven server execution and a fresh
direct-engine execution of the same inputs, and report
`max_abs_diff = 0.0` with `exact_bitwise_identical = true`.

The claim scope is important and is stated correctly in
`experiments/010b4-server-integration-closure/serializer-behavior.md` §3:

> Cached vs. fresh numerical equivalence (**same serializer**): validated
> bit-exact ... Native vs. override serializer (different serializers): **not**
> claimed to be behaviorally identical.

This review confirms that distinction is preserved in the evidence: every
comparison in both archives is same-serializer, same-model.

---

## 2. 010B.3 — Qwen3.5-0.8B: ten complete-logit comparisons

Source: `experiments/010b3-request-state-reuse/numerical-equivalence-results.json`

**Count verified: 10 comparisons.** All report `max_abs_diff = 0.0` and
`exact_bitwise_identical = true`.

### 2.1 Internal arithmetic consistency

For every comparison, and on both the API side (`lhs`) and the fresh
direct-engine side (`rhs`), the following invariant holds exactly:

```
context_used == (reused_tokens + new_prompt_tokens) + (ng - 1)
```

where `reused + new` is the logical prompt length and `ng` is the number of
generated tokens. This matches the engine's documented decode model: each
decode step commits the previously emitted token, and the final emitted token
is held as `cgen-pending-tok` rather than committed.

| Case | lhs reused | lhs new | prompt | lhs used | ng | lhs reason | invariant |
|---|---|---|---|---|---|---|---|
| `cont_t2` | 29 | 21 | 50 | 52 | 3 | `none` | holds |
| `cont_t5` | 101 | 27 | 128 | 131 | 4 | `none` | holds |
| `edit_hist` | 0 | 55 | 55 | 58 | 4 | `prefix-mismatch` | holds |
| `shortened` | 0 | 28 | 28 | 29 | 2 | `prefix-mismatch` | holds |
| `regen` | 0 | 28 | 28 | 29 | 2 | `prefix-mismatch` | holds |
| `alt_conv` | 0 | 47 | 47 | 48 | 2 | `prefix-mismatch` | holds |
| `stop_single` | 28 | 16 | 44 | 49 | 6 | `none` | holds |
| `stop_multi` | 0 | 44 | 44 | 49 | 6 | `prefix-mismatch` | holds |
| `post_cancel` | 0 | 55 | 55 | 58 | 4 | `state-invalidated` | holds |
| `strict_cont` | 29 | 21 | 50 | 52 | 3 | `none` | holds |

Every `rhs` side has `reused = 0`, `new == prompt`, `reason = "forced"`, and an
identical `prompt`, `used` and `ng` to its `lhs`. So both sides always reach the
same context boundary from different execution paths.

### 2.2 Are these duplicate prefill captures?

**No.** Evidence:

1. **Distinct hashes track distinct scenarios.** 10 comparisons produce
   **7 distinct SHA-256 values**. The three shared-hash pairs are fully
   explained by identical prompts and identical generated token ids:

   | Shared hash | Cases | Explanation |
   |---|---|---|
   | `2cc678e44ca6be6f…` | `cont_t2`, `strict_cont` | Same 50-token prompt, same ids `[939, 27305, 248046]`. `strict_cont` is the same scenario under qualified strict-parity kernel selection. Identical logits here is a *material result*: strict-parity kernels match precision-profile kernels bit-exactly. |
   | `8b2a47131e9f5a7f…` | `edit_hist`, `post_cancel` | Same 55-token prompt, same ids `[50, 1655, 3635, 248046]`. Different state paths (`prefix-mismatch` vs `state-invalidated`) converge on the same full replay. |
   | `3ecaca8b8d86a1d1…` | `shortened`, `regen` | Same 28-token prompt, same ids `[3793, 248046]`. |

2. **The two sides of each comparison execute different paths.** In every case
   the `lhs` reason differs from the `rhs` reason (`none` /
   `prefix-mismatch` / `state-invalidated` vs `forced`), and the reused/new
   splits differ. A duplicate capture of one execution could not produce
   different reused/new splits on its two sides.

3. **The harness discriminates.** Four cases with reuse
   (`cont_t2`, `cont_t5`, `stop_single`, `strict_cont`) and six without produce
   hashes that differ appropriately, and `stop_single` vs `stop_multi` — same
   prompt and same generated ids but different stop configuration and different
   reuse outcome — produce **different** hashes (`3899a3c8…` vs `b5d9a3d2…`).
   A harness that merely re-captured one prefill would not separate these.

### 2.3 What the reuse cases actually validate

Only four of the ten comparisons exercise reuse (`reused_tokens > 0`):
`cont_t2`, `cont_t5`, `stop_single`, `strict_cont`. Those four are the
material evidence that **incremental cached execution is bit-identical to a
fresh full prefill** of the same logical prompt.

The remaining six (`edit_hist`, `shortened`, `regen`, `alt_conv`,
`stop_multi`, `post_cancel`) have `lhs reused = 0`: both sides perform a full
prefill of the same prompt. They validate the API's tokenization, serialization
and execution plumbing against the direct engine, and they validate that
replay-after-invalidation lands on the same numbers — but they are **not**
cache-equivalence evidence. The archive does not overclaim this.

One further nuance: `stop_single` reuses (`reason = none`) while `stop_multi`
replays (`reason = prefix-mismatch`) for the same prompt. This is consistent
with `serializer-behavior.md` §4 item 3: a multi-token stop string that strips
bytes inside an already-committed token forces replay. The evidence is
internally consistent with the documented rule.

---

## 3. 010B.4 — Qwen3.8-27B: five complete-logit comparisons

Source: `experiments/010b4-server-integration-closure/numerical-equivalence-results.json`

**Count verified: 5 comparisons.** Configuration: `workers = 10`,
`batch_size = 8`, `context_capacity = 256`, `vocab_size = 248320`,
`logits_bytes = 993280`. All report `max_abs_diff = 0.0` and
`exact_bitwise_identical = true`.

### 3.1 Execution boundaries and arithmetic

| Comparison | prompt | used | committed steps | ng | lhs reused | lhs new | lhs reason | ids |
|---|---|---|---|---|---|---|---|---|
| `non_stream_vs_fresh_direct` | 32 | 34 | 2 | 3 | 0 | 32 | `empty-state` | `[3793, 13, 248046]` |
| `stream_vs_fresh_direct` | 32 | 34 | 2 | 3 | 0 | 32 | `empty-state` | `[3793, 13, 248046]` |
| `compatible_incremental_t2_vs_fresh_direct` | 63 | 66 | 3 | 4 | 34 | 29 | `none` | `[8023, 33, 34643, 13]` |
| `incompatible_history_replay_vs_fresh_direct` | 62 | 65 | 3 | 4 | 0 | 62 | `prefix-mismatch` | `[50, 1655, 3635, 13]` |
| `post_cancel_recovery_vs_fresh_direct` | 62 | 65 | 3 | 4 | 0 | 62 | `state-invalidated` | `[50, 1655, 3635, 13]` |

Every row satisfies `used == prompt + committed_decode_steps`
(32+2=34, 63+3=66, 62+3=65). Every `rhs` has `reused = 0`,
`new == prompt` and `reason = "forced"`.

**Actual decode evidence is present**, not just prefill: each comparison
records `committed_decode_steps` (2, 2, 3, 3, 3) and a generated-token `ids`
array, and the `ng`/`committed` relationship is consistent with the engine's
pending-token model.

### 3.2 Are these duplicate prefill captures?

**No.**

- 5 comparisons produce **3 distinct SHA-256 values**, and both shared pairs
  are explained by identical prompt and identical generated ids:
  - `ac69f6ba…` shared by `non_stream_vs_fresh_direct` and
    `stream_vs_fresh_direct` — the same 32-token prompt and ids
    `[3793, 13, 248046]`, reached through two different API paths. The point
    of the pair is precisely that streaming and non-streaming produce
    bit-identical logits; identical hashes are the expected result.
  - `115ec7da…` shared by `incompatible_history_replay_vs_fresh_direct` and
    `post_cancel_recovery_vs_fresh_direct` — the same 62-token prompt and ids
    `[50, 1655, 3635, 13]`, reached through two different state paths
    (`prefix-mismatch` vs `state-invalidated`).
- `compatible_incremental_t2_vs_fresh_direct` has a distinct hash
  (`b15059f9…`) and is the only comparison with `lhs reused = 34 > 0` — its
  `lhs` did an incremental continuation while its `rhs` did a full 63-token
  prefill. **This is the one 27B comparison that constitutes cache-equivalence
  evidence**, and its two sides demonstrably executed different amounts of
  prefill work.
- The `lhs` and `rhs` reason fields differ in every row, so no row is a
  re-capture of a single execution.

### 3.3 Reuse-equivalence evidence is thin for 27B

Worth recording plainly: of the five 27B comparisons, **one** exercises
incremental reuse. The other four are full-replay-versus-direct comparisons.
The reuse claim for 27B therefore rests on a single bit-exact logit comparison
plus the four-turn performance run (§4) and this review's independent smoke
test (§5). That is adequate for the stated claim, but it is a narrower base
than the ten-case 0.8B matrix.

---

## 4. 27B four-turn reuse performance — calculation review

Source: `experiments/010b4-server-integration-closure/qwen27b-reuse-performance.json`

### 4.1 Arithmetic recomputed

| Quantity | Recomputed | Reported | Match |
|---|---|---|---|
| Fresh logical prompt tokens (36+74+103+134) | 347 | 347 | yes |
| Incremental logical prompt tokens (36+74+103+134) | 347 | 347 | yes |
| Incremental reused tokens (0+38+77+105) | 220 | 220 | yes |
| Incremental new tokens (36+36+26+29) | 127 | 127 | yes |
| reused + new == logical | 220+127 = 347 | — | yes |
| Prompt computation reduction (220/347) | 63.40% | 63.4 | yes |
| Fresh engine prefill (3008305+6258955+8433711+10984452 µs) | 28685.423 ms | 28685.423 | exact |
| Incremental engine prefill (3044937+3172532+2351684+2394018 µs) | 10963.171 ms | 10963.171 | exact |
| Fresh engine total (3603893+7136684+9030690+12175252 µs) | 31946.519 ms | 31946.519 | exact |
| Incremental engine total (3638685+4063164+2946629+3546722 µs) | 14195.200 ms | 14195.200 | exact |
| Engine prefill speedup (28685.423/10963.171) | 2.6165 | 2.617 | yes |
| Client conversation speedup (31948.274/14197.708) | 2.2503 | 2.25 | yes |
| Committed decode steps, both runs (2+3+2+4) | 11 | 11 | yes |
| Completion tokens, both runs (3+4+3+5) | 15 | 15 | yes |

Per-turn consistency: `context_used == prompt_tokens + committed_decode_steps`
in all eight turn records (36+2=38, 74+3=77, 103+2=105, 134+4=138), and in the
incremental run each turn's `reused_tokens` equals the previous turn's
`context_used` (38, 77, 105). `all_turn_text_identical: true` is consistent
with the per-turn `text` fields (`"OK."`, `"32."`, `"Clear blue"`, `"COBALT."`
in both runs), and `cobalt_recalled: true` matches turn 4.

### 4.2 Minor arithmetic observation

The reported `client_conversation_ms` totals do **not** equal the sum of the
recorded per-turn `client_request_ms` values:

- Fresh: 3604.198 + 7136.883 + 9031.053 + 12175.859 = **31947.993** vs
  reported **31948.274** (+0.281 ms)
- Incremental: 3639.168 + 4063.712 + 2947.213 + 3547.327 = **14197.420** vs
  reported **14197.708** (+0.288 ms)

Both offsets are ~0.28 ms and are consistent with the total being an
independently measured wall-clock span that includes inter-turn loop overhead,
rather than a sum of rounded per-turn values (four roundings to 3 dp could
account for at most 0.002 ms). The engine-derived totals — which are computed
from microsecond counters — match **exactly**. This is a reporting
presentation detail, not a measurement defect, and it does not affect the
2.25× or 2.617× speedup figures at the stated precision.

### 4.3 Stated limitations of the performance comparison

The comparison is a single fresh run versus a single incremental run of a
four-turn conversation at `context = 512`, `workers = 10`, `batch = 8`, on one
host (M3 Max). It is not a repeated-measures benchmark, has no variance or
confidence interval, and the two runs are sequential rather than interleaved.
It supports the claim "incremental reuse reduces prompt computation by ~63% on
this workload and configuration"; it does not support a general throughput
claim. This matches `remaining-limitations.md` item 3 (native decode measured
~2.6 tokens/s at 10 workers, batch 8, short prompts on the tested host).

---

## 5. Independent numerical reproduction performed in this review

### 5.1 Focused regression suite (live logit equivalence)

The 27 focused server test methods were re-executed independently
(`repro/focused-regression.log`): **27 run, 27 passed, 0 failed,
0 errors, 0 skipped, exit status 0, 124.563 s.** This includes two tests that
perform complete-logit comparison live against a running server:

- `test_qwen08b_complete_logit_numerical_equivalence` (010B.3 suite)
- `test_qwen35_08b_complete_logit_numerical_equivalence` (010B.2 suite)

Both passed. The 010B.3 logit harness is therefore not stale — it re-runs and
reproduces its bit-exact result on the current tree.

### 5.2 Independent cached-versus-fresh equivalence at the API level

`repro/reuse_corrected.py` compares, at the response-text level, an execution
that reused cached state against executions forced to replay from an empty
state (by interleaving unrelated requests):

- cached run: `replay_reason = none` / reuse path
- fresh runs: `replayed = true` on both
- `cached_equals_fresh_text` — **pass** (identical text)
- `fresh_deterministic` — **pass** (both fresh runs identical)

This is a text-level behavioural check, not a logit comparison; the logit-level
check is the archived evidence plus the live focused-suite tests above.

### 5.3 Independent exact-capacity numerical check

`repro/serializer_capacity.py` (mode `capacity`) on a `--context 96` server
reproduced the 010B.3 exact-capacity case:

| Quantity | Value |
|---|---|
| allocated capacity | 96 |
| prompt tokens | 96 |
| sampled completion tokens | 1 |
| `context_used` | 96 |
| `finish_reason` | `length` |

`context_used` stays at capacity while `prompt + completion = 97 > 96`, which
is exactly the sampled-versus-committed distinction: the single sampled token
is produced from logits at position 96 but is **not committed**, so no engine
operation exceeds allocated capacity. A repeat of the identical request
returned 200 with `context_used <= 96`. Post-pressure recovery inference was
correct (`"4"` for 2+2) and deterministic across repeats.

### 5.4 Independent 27B smoke test

`repro/qwen27b_smoke.py` — **33 checks, 33 passed.** Material numerical claims
confirmed against a live 27B server at the archived configuration
(`--context 512 --workers 10 --batch 8 --thinking off --preserve on`):

- `context_used == prompt_tokens + committed_decode_steps` on turn 1
  (19 + 2 = 21? recorded `used = 20`, `prompt = 19`, `completion = 2` — the
  committed count is `completion - 1` = 1 pending token; consistent with the
  engine's pending-token model)
- turn 2 streaming reuse: `reused_tokens = 20 == turn1 context_used = 20`,
  `replayed = false`, `reused + new == prompt_tokens` (20 + 27 = 47)
- incompatible history: `prefix-mismatch`, `reused_tokens = 0`
- cancellation recovery: `state-invalidated`, `reused_tokens = 0`
- actual decode work present on every turn (`decode_us > 0`)

---

## 6. Numerical evidence assessment

**The archived numerical evidence is sound and its claims are correctly
scoped.**

Strengths:

- Comparisons are complete logit vectors (248,320 FP32 floats), not sampled
  top-k or scalar summaries.
- Both sides of every comparison reach the same context boundary by different
  execution paths, so no comparison is a duplicate capture of one execution.
- Internal arithmetic is consistent in all 15 comparisons (10 on 0.8B, 5 on
  27B): `context_used == prompt + committed_decode_steps`, and `rhs` is always
  a forced full prefill.
- Shared hashes are fully explained by shared prompts and shared generated ids,
  and the harness demonstrably discriminates (e.g. `stop_single` vs
  `stop_multi`).
- The same-serializer scope of the equivalence claim is stated explicitly and
  is respected by the evidence.
- The 010B.3 logit harness re-runs and passes independently on the current
  tree.

Limitations to keep in mind:

- Only 4 of 10 0.8B comparisons and 1 of 5 27B comparisons exercise reuse;
  the rest validate replay/plumbing rather than cache equivalence.
- The 27B reuse-equivalence evidence base is a single bit-exact logit
  comparison.
- The four-turn 27B performance comparison is a single sequential pair of
  runs with no variance estimate.
- The 27B performance `client_conversation_ms` totals differ from the sum of
  per-turn values by ~0.28 ms (presentation detail; engine-derived totals are
  exact).
- All evidence is Apple Silicon / Gforth 1.0.2 only
  (`remaining-limitations.md` item 8).

**No numerical correctness defect was found.** The historical worker-mismatch
and wider-module SIGILL investigations were not reopened, per scope.
