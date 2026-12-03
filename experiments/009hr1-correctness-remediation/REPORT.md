# Experiment 009HR.1 — Correctness and memory-safety remediation

- **Starting commit:** `c14e0469e19b8b86c3fc4c35f597ef056a38e5f5`
- **Repository-policy commit:** `e0320631ecdd6a2bfd6f1ceeedf15abbc2b5b8a8`
- **Implementation commit:** `11258d95552268f85d1ef3f65fff713b8b015bbd`
- **Archive commit:** this commit
- **Model assistant used:** DeepSeek Flash Latest (`openrouter`, `~deepseek/deepseek-flash-latest`); no Claude or Anthropic model was used
- **Reference Brain (executed):** `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B, SHA256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`)
- **Target Brain (metadata only; not executed):** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
- **Development duration:** approximately 1 hour 5 minutes (`2026-12-03T03:03Z` policy commit to the archive commit)

**Result: complete for the scoped remediation.** The two demonstrated public
state-management failures are corrected: a failed continuation no longer commits
and leaves a pending token simultaneously, and a failed rebuild retains the
committed token history. Native DeltaNet unaligned widths, the convolution ABI,
recurrent exception identity, recurrent Q8 scratch sizing, convolution weight
typing and several tightly scoped P2/P3 defects are corrected and covered by
focused regressions. The existing 009G.2, 009H and 009H.1 numerical checks pass
unchanged. The 27B execution guard remains enabled; the complete 27B model was not
executed. Extended numerical-parity work (F03), SiLU hook coverage (F09), worker
error cleanup and full 27B readiness remain deferred.

---

## 1. Baseline and reproduced failures

The review archive contains `REPORT.md`, `findings.md`,
`claim-verification-matrix.md` and `evidence-index.md`. The alternate filenames
listed in the assignment (`findings.json`, `prioritized-remediation-plan.md`,
`correctness-review.md`, `memory-safety-review.md`, `hybrid-state-review.md`,
`target-27b-readiness.md`) are not present in the saved archive. Remediation was
therefore driven by the actual `findings.md` identifiers and the saved logs,
probes and target metadata.

The starting tree was clean at `c14e046`. Running the review archive's
`evidence/state.fs` reproduced the archived observations exactly:

| Observation | Before |
|---|---:|
| Continuation projection failure | `-777` |
| Committed length after failure | `2` (should stay `1`) |
| Pending token after failure | `11` |
| Cache valid after failure | true |
| History after fault-free retry | `9419 11 11` (duplicate) |
| Length after failed rebuild | `0` (history lost) |
| Reallocation ready with null pointers | true |

The native DeltaNet probe also reproduced the scalar-tail failure: widths 1, 3, 5
and 7 produced `2.0` instead of `6.0`, while widths 4, 8 and 128 matched.

## 2. Corrected findings

| ID | Finding | Correction | Regression |
|---|---|---|---|
| F01 | Continuation retry duplicated a pending token | `q35m-step`/`q35m-prefill` are transactions; projection failure rolls back the committed boundary and invalidates state | `F01_*` in `tests/qwen-remediation-009hr1.fs` |
| F02 | Failed rebuild discarded committed history | `q35m-rebuild` restores the copied IDs, length and position base on failure and rethrows the original exception | `F02_*` |
| F04 | DeltaNet scalar tail used `row*k+delta` | Tail uses `fmadd d16, d26, d17, d16` (`row + delta*k`) | Unaligned widths 1,2,3,5,6,7,9,13,17,31,33,127,129 and multi-step references |
| F05 | Component reset left whole-model validity true | `q35m-valid?` requires subordinate length and last-position consistency | `F05_*` |
| F06 | Reallocation reported ready with null pointers | Re-bind embedding/norm pointers; `q35m-ready?` requires both | `F06_*` |
| F07 | Failed architecture lookup overwrote selected ID | Write the selected ID only after a successful load | Existing architecture fixture tests |
| F08 | Legacy archive test treated additions as modifications | Use `git diff --diff-filter=MDR`; independent byte verification | 009H and 009H.1 archive tests |
| CONV-ABI | Caller-saved `x11` used across `bl _exp` | Reconstruct `x11` from `x21` and `x27` after the call | Convolution shapes and generated-assembly guard |
| EXC-PROP | Catch cleanup dropped the original exception code; large locals frames corrupted it | Preserve the code while dropping restored arguments; reduce timing locals and move inline diagnostics to helpers | Recurrent `-888` and attention `-777`, depth 0 |
| Q8-SCRATCH | Recurrent Q8 scratch omitted `d_ff` | Shared `q35-q8-scratch-bytes`; max of `d_model`, `d_ff`, `conv_dim`, `value_dim` | 0.8B/27B and synthetic dimension cases |
| CONV-TYPE | Convolution accepted non-F32 weights read as F32 | Require F32 2D storage for `ssm_conv1d.weight` | `q35r-init` type contract |
| TOKENIZER-EXTENT | Tokenizer arrays read without type/length/extent checks | Validate array types, token-type length, string extents and special IDs | Extent and ID-bound predicates |
| ACCESSOR-BOUNDS | `fb-last-token-id` unchecked | Reject negative and `>= count` indices | `ACCESSOR_*` |
| ALLOC-CLEANUP | Partial `q35-alloc`/`q35r-alloc` failure could leak | Wrap allocation and free partial state before rethrow | Existing lifecycle tests |

Full details are in [finding-disposition.json](finding-disposition.json),
[state-transaction-contract.md](state-transaction-contract.md) and
[investigation-log.md](investigation-log.md).

## 3. Reproduced defects and regression results

### F01 — failed continuation

After the correction, the injected projection failure produces:

```
F01_EXC=-777 F01_LEN=1 F01_PENDING=11 F01_VALID=0
F01_HIST_AFTER_FAIL=9419
F01_DIRECT_RETRY_EXC=-2081 F01_DIRECT_RETRY_LEN=1 F01_DIRECT_RETRY_PENDING=11
F01_REBUILD_LEN=1 F01_REBUILD_VALID=1
F01_RETRY_HIST=9419 11
F01_RETRY_NEXT=271
```

The retry after `fb-rebuild` matches the fault-free reference continuation exactly
(history `9419 11`, next token `271`). The failed token is not committed twice.

### F02 — failed rebuild

The injected convolution-hook failure produces:

```
F02_EXC=-888 F02_LEN=3 F02_VALID=0
F02_HIST_AFTER_FAIL=9419 11 271
F02_RETRY_LEN=3 F02_RETRY_VALID=1
F02_CONT_HIST=9419 11 271 40
F02_CONT_NEXT=1044
```

The original exception is preserved, the committed history is retained, and the
retry matches the fault-free three-token reference.

### F05 / F06 / accessors

```
F05_AFTER_RRESET_LEN=3 F05_RECURRENT_LEN=0 F05_AFTER_RRESET_VALID=0
F05_CONT_REJECTED_EXC=-2082 F05_CONT_LEN=3
F05_RESTORED_LEN=3 F05_RESTORED_VALID=1
F06_READY=1 F06_TOK_PRESENT=1 F06_NORM_PRESENT=1
ACCESSOR_OOB_EXC nonzero, ACCESSOR_NEG_EXC nonzero
```

### Native recurrence and exception identity

- DeltaNet analytic state is exactly `6.0` for every tested unaligned width; the
  three-step native state/output matches an independent Python binary64 reference
  within `1e-6`.
- Convolution output matches the independent Python reference within `1e-6` and
  the new history is exact for kernels 1, 2, 3, 4, 5, 8 and `conv_dim`
  1, 3, 5, 7, 13, 17, 31, 33.
- Recurrent and full-attention injected exceptions preserve the original codes
  (`-888`, `-777`), stack depth 0, invalid state and unchanged length.

## 4. Q8 scratch and 27B prerequisites

The corrected scratch formula is `ceil(max_dim/32)*34` bytes. For the 27B metadata
(`d_model=5120`, `d_ff=17408`, `conv_dim=10240`, `value_dim=6144`), the required
scratch is `18,496` bytes. The old recurrent formula (`max(d_model,conv_dim)`)
allocated `10,880` bytes, under-allocating by `7,616` bytes for `ffn_down`.
For 0.8B (`conv_dim=6144 > d_ff=3584`) the old formula happened to be sufficient;
the 27B case is the confirmed failure. Synthetic `conv_dim > d_ff` and
`d_ff > conv_dim` cases are both checked. Zero and negative dimensions are
rejected.

The 27B guard still rejects the configuration before allocation. A metadata-only
probe returns a non-zero exception and `SELECTED=none`. No 27B model pass was
executed.

## 5. Numerical behavior

- No numerical tolerance or acceptance threshold was relaxed.
- 009G.2 complete-model tests: 12/12 passed.
- 009H native tests: 8/8 passed.
- 009H.1 native SSM tests: 8/8 passed.
- 009G.3 generation/hybrid tests: 10/10 passed.
- Public engine tests: 16/16 passed.
- Architecture tests: 6/6 passed.
- Qwen foundations/tokenizer tests: 7/7 passed.
- New 009HR.1 focused tests: 10/10 passed.
- Broad unittest discovery: 171/171 passed (0 failures, 0 errors).

The saved 19-position top-1/absolute-error/cosine analysis (F03) was not rerun or
reinterpreted; the known numerical gap remains outside this assignment.

## 6. Historical archive integrity

An independent byte check compared all 610 experiment files tracked at the
starting commit `c14e046` against the working tree, using Git blob identity, and
cross-checked the 30 SHA-256 hashes stored by Experiment 009H.1:

- blob mismatches: 0
- stored 009H.1 hash mismatches: 0
- historical manifest SHA-256: `d31cc004ed68d267758635458aaddabe8cdd6f37d1d12b5596086b4707dbbedb`

Evidence: [evidence/archive-integrity.json](evidence/archive-integrity.json).

## 7. Remaining 27B readiness blockers

- The 27B configuration guard remains enabled and no complete 27B pass was run.
- Whole-file identity, complete-model parity, runtime memory capacity, long-context
  behavior and end-to-end latency remain unestablished.
- F03 numerical attribution is unresolved.
- Worker-pool exception cleanup and mutable-hook invalidation remain deferred.
- The complete 27B model must not be executed until a validated configuration and
  numerical acceptance plan replace the guard.

## 8. Scope and deliverables

This assignment did not implement complete 27B execution, new performance
optimizations, broad autotuner work, an API server, Brainware, GPU support,
training, new hardware targets or a second comprehensive audit. Historical
experimental evidence was not rewritten.

Deliverables in this directory:

- [REPORT.md](REPORT.md)
- [environment.json](environment.json)
- [finding-disposition.json](finding-disposition.json)
- [state-transaction-contract.md](state-transaction-contract.md)
- [native-correctness-results.json](native-correctness-results.json)
- [allocation-validation-results.json](allocation-validation-results.json)
- [failure-recovery-results.json](failure-recovery-results.json)
- [regression-results.json](regression-results.json)
- [investigation-log.md](investigation-log.md)
- [remaining-findings.md](remaining-findings.md)
- [next-experiment.md](next-experiment.md)

The focused drivers are `tests/qwen-remediation-009hr1.fs`,
`tests/qwen-exception-009hr1.fs`, `tests/qwen-scratch-009hr1.fs`,
`tests/qwen-tokenizer-extent-009hr1.fs`, `tests/qwen-guard-009hr1.fs` and
`tests/test_009hr1_remediation.py`. Raw logs are in [evidence/](evidence/).

Final working tree: clean after the archive commit (no untracked or modified files).
