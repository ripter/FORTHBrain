# 010A.R — Step-2 documentation errata closure

Scope: verify that the additive 010A erratum
(`experiments/010a-unified-model-loading/step2-documentation-errata.md`)
correctly addresses N-1, P-1, D-1, D-2 and D-3 from the independent 009I.5B.R
review, and confirm that the historical archives remain unchanged. **The
hardware benchmark campaign was not repeated.**

## 1. Closure of the five findings

The erratum contains a dedicated section per finding and an explicit
disposition table. Each was checked against the 009I.5B.R finding as stated.

| Finding | 009I.5B.R severity | Erratum section | Disposition | Closure verdict |
|---|---|---|---|---|
| **N-1** — the archived 27B long32 "decode" captures exercised zero decode steps | material — evidence defect | `## N-1 (material — evidence defect)` plus `## N-1 follow-up: exactly which vectors the reported 918,256 differing bytes compare` | Corrected: the six long32 captures are prefill-only (one shared SHA-256, first sampled token EOG before any `arch-step`); the valid w2 decode evidence is identified (8 committed tokens, 918,256 differing bytes); the exact vector comparison is explained (prefill vector vs post-decode vector of the same run — prefill vs decode, not candidate vs incumbent) | **Closed.** The correction is precise, identifies the valid evidence, and does not restate the archive. Independently corroborated by this review — see §2. |
| **P-1** — noise-sensitive `min > 1.0` acceptance rule | non-blocking — methodological | `## P-1 (non-blocking — methodological)` | Qualified: per-round paired minima on the ~50 µs shape at low round counts are noise-dominated (independent c10 min 0.992 with zero byte differences); minima near 1.0 on short shapes must be read with the median and round count; the support rule is retained | **Closed.** The rule is qualified rather than weakened, which is the correct disposition for a methodological finding. |
| **D-1** — integration manifest omitted the added files | non-blocking — verification coverage | `## D-1 (non-blocking — verification coverage)` | Supplemented: the 7 added production/test files (`src/arm64/bind-r002-strict.fs`, `src/arm64/emit-r002-strict-{bf16,f16}.fs`, `src/arm64/generate-r002-strict.fs`, `src/r002-strict-native.fs`, `tests/r002-strict-state-009i5b.fs`, `tests/test_009i5b_acceptance.py`) with SHA-256s, plus the 3 modified files as recorded | **Closed.** The gap was coverage, and the erratum supplies the missing manifest entries. |
| **D-2** — dylib whole-file hashes are not reproducibility handles | non-blocking — documentation | `## D-2 (non-blocking — documentation)` | Distinguished: emitted `.s`, `__TEXT,__text` and instruction encodings are the identity; whole-file hashes vary with the linker `LC_UUID` per link | **Closed.** The guidance is corrected rather than the (correct) measurements removed. |
| **D-3** — missing working directory and prerequisites | non-blocking — reproduction | `## D-3 (non-blocking — reproduction)` | Documented: repository-root working directory, environment (`FORTHBRAIN_LIBDIR`, `XDG_CACHE_HOME`, `TERM`, `GFORTH_FAST`), native build, model files, isolated caches; the archive `probes/README.md` is preserved unchanged | **Closed.** Prerequisites are now stated; the historical file is untouched. |

The erratum's own disposition table (`## Disposition of the five findings`)
records for each finding: severity, action, and the explicit statement that the
archive text stands as the historical record with no code change and no
re-measurement. That is the correct additive form for a documentation erratum:
it corrects the record without rewriting history.

## 2. Independent corroboration of the N-1 correction

N-1 is the only *material* finding, so it was tested rather than accepted. This
review executed the 27B unified-loading script independently
(`tests/qwen27b-load-010a.fs`, 10 workers, batch 8) and compared the captures
against the archive:

| Capture | Independent SHA-256 | Archive SHA-256 | Match |
|---|---|---|---|
| `27-unified-prefill.bin` | `80a3801a57e9c795…` | `80a3801a57e9c795…` | yes |
| `27-unified-post.bin` | `4b7ab782c2b0decb…` | `4b7ab782c2b0decb…` | yes |
| `27-legacy-post.bin` | `4b7ab782c2b0decb…` | `4b7ab782c2b0decb…` | yes |

- Vector length 993,280 bytes (248,320 × 4).
- Prefill vs post-decode: **763,515 differing bytes** — exactly the figure the
  010A report cites, and a non-zero difference, which is the N-1-sensitive
  check (a zero-difference pair would mean zero decode steps).
- Unified post-decode vs legacy post-decode: byte-identical.

The durable 010A driver asserts the same property
(`test_batched_prefill_and_decode_proof`), so the N-1 defect class would be
caught by a replay of the old evidence. This review's independent run therefore
corroborates the correction: real committed decode steps occurred in the
current 010A 27B evidence, and the archived long32 defect is not reproduced.

## 3. Historical archives unchanged

```text
$ git diff --name-only 5b1fc89..HEAD -- experiments/ \
    | grep -v '^experiments/010a-unified-model-loading/'
(empty)
```

Both Step-2 archives are byte-for-byte preserved:

- `experiments/009i5b-strict-parity-kernel-integration/` — untouched
- `experiments/009i5br-strict-parity-integration-review/` — untouched

The erratum is the only new document, and it is inside the 010A archive. No
historical archive was edited, and no evidence file was regenerated.

## 4. Scope compliance

- The hardware benchmark campaign was **not** repeated. No A/B timing run, no
  round-count sweep, no independent re-measurement of the ~50 µs shape was
  performed.
- No numerical kernel was integrated or modified.
- No production code was changed by this review.
- The 009I.5B acceptance tests (`tests/test_009i5b_acceptance.py`) remain in
  the repository and in the broad regression; they were not rerun here because
  no material finding required it.

## 5. Residual observations on the erratum

- The erratum is complete and additive. No closure gap was found.
- One related evidence-precision issue in the *010A* archive (not the Step-2
  archives) is recorded separately as finding F6 in `REPORT.md`: the durable
  27B suite prints its batch evidence after the decode continuation, so the
  archived transcript shows `eff=0 fb=zero-new-tokens`. The in-script
  assertion holds; only the printed evidence is uninformative.
- One manifest issue in the 010A archive is recorded as F7:
  `evidence-manifest.txt` includes its own SHA-256, so `shasum -c` can never
  verify clean (22 of 23 entries verify).
