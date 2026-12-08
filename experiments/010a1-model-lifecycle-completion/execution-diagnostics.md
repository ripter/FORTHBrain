# 010A.1 — Execution and working-set diagnostics

## 1. Actual operation reporting (F4)

The `/ops` command (engine: `arch-ops-info` → `q35m-ops-info`) previously
published the deferred operation bindings. In the pooled strict form
(`/strict N`, N > 1) both the strict and the incumbent pools publish the same
contract token names (`f16=pool-gemv-f16 bf16=pool-gemv-bf16`), so the
selection was not verifiable from `/ops`. 010A.1 adds the **live pool kernel
xts** to `q35m-ops-info`:

```text
pool-q8-kernel   -> <q8 kernel xt>
pool-f16-kernel  -> r002-f16-f2-pw-ldnp          (strict) | gemv-f16-f32-forth-fused2 (incumbent)
pool-bf16-kernel -> r002-bf16-f2-pw-ldnp         (strict) | gemv-bf16-f32-forth-fused2 (incumbent)
```

Verified CLI sequence (`tests/test_cli_010a1.py::test_pooled_strict_selection_reported_by_ops`):

```text
fb> /load <Qwen3.5-0.8B path>
fb> /strict 4
fb> /ops
  ...
  pool-f16-kernel  -> r002-f16-f2-pw-ldnp
  pool-bf16-kernel -> r002-bf16-f2-pw-ldnp
```

The single-worker form (`/strict`) continues to publish the direct op
bindings (`op-matvec-bf16 -> r002-bf16-f2-pw-ldnp`). The contract-aware
architecture is unchanged: the contract records, batch gate and signature
machinery are untouched; only the reporting surface gained the actual
selected implementations. `/portable` and `/native` still restore the stock
families.

## 2. 27B working set (F3)

`fb-model-bytes` / `work=` is the engine-allocated working set (state +
scratch + batch scratch) and **excludes** the mmap'd weight file. It is
**capacity-dependent by design**: the context capacity (set at the next
`/load`) determines the allocated persistent state. Independently verified in
this assignment (bounded loads of the recorded 27B):

| Context capacity | `fb-model-bytes` | Configuration |
|---|---|---|
| 64 | 165,324,032 B | `qwen35-27b`, text trunk, 10-worker validation host |
| 2048 (default) | 425,410,560 B | `qwen35-27b`, text trunk |

The archived 010a figure `165,324,032 B (cap 2048)` labelled the capacity-64
value; the historical archive is preserved byte-for-byte (F7) and the
correction lives here, in the engine's limitation string and in the README:
the working set is reported with its capacity. The mmap'd weight file is
31,457,991,680 bytes and is separate from both figures.

## 3. 27B generation performance (F9)

Measured configurations, clearly identified; neither figure is a universal
throughput claim.

| Source | Configuration | Prompt | Prefill | Decode |
|---|---|---|---|---|
| 010A.R review (2026-12-07) | 10 workers, batch 8, native | 13 tokens | 0.87 tok/s (15.02 s) | 2.60 tok/s |
| This assignment (bounded CLI session, `evidence/cli-27b-f9.out`) | 10 workers, batch 8, native | 53 tokens | 12.24 tok/s (4.33 s) | 3.59 tok/s |

The historical "about 1 token/s" guidance was conservative; the documented
figure is now the verified range (~2.6–3.6 tok/s decode at 10 workers / batch
8 / short prompts on the tested M3 Max) with prefill reported separately.
Keep workloads bounded remains the operative guidance.

## 4. Batch evidence boundary (F6)

`tests/qwen27b-load-010a.fs` records the effective-batch evidence
immediately after the prefill and **before** the decode continuation. The
archived transcript (`evidence/qwen27b-f6.out`) shows:

```text
unified-load:  Hello eff=8  fb=none
```

i.e. the prefill executed at effective batch 8 with no fallback; the
continuation's post-commit state (`eff=0 fb=zero-new-tokens`) is no longer
printed as if it were prefill evidence. The in-script assertions
(`fb-last-effective-batch 1 >`, `ARCH-BATCH-FB-NONE`) were already evaluated
at the prefill boundary and remain.

## 5. Admission diagnostics surface

Pre-flight tensor rejections print the failing requirement and throw the
admission summary; the CLI renders both:

```text
model loading: required tensor token_embd.weight is missing
load failed: model loading: the candidate does not satisfy the required tensor layout of its validated configuration
```

Full per-case detail lines are in `admission-validation-results.json`.
