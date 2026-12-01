# Experiment 008E — Targeted Independent Acceptance Verification

**Recommendation: the four Experiment 008C release blockers (F10, F02, F03, F09) are satisfactorily resolved.** All focused acceptance tests and independent probes pass. This is a narrow scientific and numerical acceptance review; it is **not** a security review, production-readiness certification, legal clearance, or validation of semantic control.

**Requested starting commit:** `5b4ed389c5e27f8e46856346fe875206047b0bb0`  
**Actual HEAD at task start:** `3282759c42bfcb1fd8d789d01e7587878c34fdac`  
**Compared corrective range:** `18467d114e69aa542a6b90c690cf829e74bc0cd7` → `5b4ed389c5e27f8e46856346fe875206047b0bb0`

HEAD was one commit ahead of the requested commit. Commit `3282759` only added the three previously untracked `experiments/008a-independent-audit/*.py` scripts. Those files were left byte-for-byte untouched and no history was rewritten. The final verification commit hash is reported in the assignment response because a commit cannot contain its own hash.

## Scope and method

I read the 008C and 008D reports, `finding-disposition.json`, `acceptance-test-results.json`, the changed source, the Q8_1 addendum, the reporting erratum, and the archive inventory. I reviewed the source diff over the corrective range only and did not perform a repository-wide audit. I ran the focused acceptance suite and the affected boundary, portable-cache, Q4_1/Q8_1, transformer, cached-generation, and activation-restoration regressions. I then wrote four independent probes that re-derive the checked quantities rather than trusting stored success flags. No historical benchmark campaign was rerun and no archive-update mode was enabled.

## Finding dispositions

### F10 — Archive protection: **Verified closed**

Every one of the 13 active `bench/run*.py` runners resolves its default `OUT` under `build/` and resolves to `experiments/<slug>` only when `FORTHBRAIN_UPDATE_ARCHIVES=1`. All 15 active test suites and 8 build scripts follow the same guarded policy. The inventory enumerates and matches all **48** actual active entry points (13 runners, 8 build scripts, 15 test suites, 11 examples, 1 probe). All **280** tracked archive files present at the 008C baseline are byte-identical to their Git blobs; the sorted manifest SHA-256 is `e6ed8ae466c8a346c74e5d08f578e43ceb027ded618fbf15e741f2fcb4620b60`, matching the value recorded by 008D. Representative normal commands (`bench/build-opt-007a.sh`, a small `bench/run.py` run, and `tests.test_dot`) wrote only under `build/` and changed no archive.

Two prose-only count inaccuracies remain in 008D: it says "49 active entry points" where the inventory and filesystem contain 48, and its report/readiness prose says "279" archive files where the baseline contains 280 (279 if the 008C `.gitattributes` is excluded). The 008D inventory, `environment.json`, and `archive-protection-results.json` themselves use 48 and 280. These are documentation count slips, not archive-protection gaps, and do not leave an active writer pointed at historical evidence.

### F02 — Scientific reporting: **Verified closed**

`bench/run-activation-research.py` no longer emits `all_5_criteria_met`, and `main()` passes `multiplicity_result=None`. The new `evaluate_held_out_criteria()` was exercised across a 14-case truth table. Missing, empty, not-executed, `passed=None`, retrospective-pass, and failed-multiplicity inputs all return `all_preregistered_criteria_met = False`; missing evidence is reported as `3b_holm_bonferroni_multiplicity_and_control_superiority = "not_evaluated"` in `unevaluated_required_criteria`. Every descriptive failure (direction, magnitude, opposite reversal, CI/control superiority, label order, valid probability mass) also returns `False`. Only a fully evaluated, passed, prospectively preregistered case returns `True`, and the active runner cannot supply that result. The emitted intervention status is conditional and cannot be `validated_preregistered_causal_effect_on_held_out` without that full evidence.

The historical `experiments/008-activation-research/intervention-config.json` still contains the old `validated_causal_effect_on_held_out` status. It is immutable historical evidence; the README and the 008B/008D errata withdraw the claim. The 008D phrase "updated `intervention-config.json` status" refers to the active runner's output, not an edit of the archived file. Retrospective 008 statistics remain retrospective; no prospective preregistration is claimed.

### F03 — Q8_1 numerical contract: **Verified closed**

Independent IEEE-754 calculation confirmed the documented threshold: `amax = float32(0x02fe0003) = 3.732195236e-37` gives `d = 2^-128` and `1.0f/d = +Inf`; `0x02fe0004 = 3.732195461e-37` is the next subnormal and gives the finite reciprocal `3.402822e38`.

The 17-case probe reproduced: `±2048.0` rejected with status 3; NaN, `+Inf`, and `-Inf` rejected with status 1; the `d`-overflow case rejected with status 2; `±0.0` blocks byte-identical to GGML with canonical zero and `0.0` dots; `±1e-37`, mixed tiny/zero, and `0x02fe0003` all canonical zero with `0.0` dots; `0x02fe0004`, `±1.0`, random mixed, and `K=1536` normal activations byte-identical to GGML with matching dots. Portable Forth, native Forth, and the ctypes native entry point agreed byte-for-byte on every accepted case. The raw-byte difference from GGML for positive ultra-tiny inputs (`GGML` emits `s=0x8000`, `qs=0xff`) is explicitly documented in `q8_1-contract-addendum.md`, `README.md`, and `finding-disposition.json` as a narrowed contract with identical `0.0` decoded values and downstream products.

### F09 — Reporting accuracy: **Verified closed**

A synthetic sequence with a mismatch at index 3 followed by matching positions produced `matching_prefix_length = 3`, `positionwise_matching_tokens = 7`, `post_divergence_positionwise_matches = 4`, `exact_sequence_match = False`, and `mismatch_positions = [3]`. Identical, first-token-mismatch, and unequal-length cases also separated correctly. The 008C `chat_france_capital` replay arrays give prefix 19 and positionwise 23 with mismatch `[19]`. Teacher-forced agreement is explicitly represented as `"not_evaluated"` rather than conflated with free-running positionwise agreement.

An independent `df = 7` paired t-test and Holm recalculation from the 008A replay CSV gives adjusted `p = 5.4246605954e-8` (H1), `7.5849251825e-7` (H2), and `5.7762930816e-5` (H3). These agree with the 008B JSON and the 008D erratum to better than `1e-6` relative error. `reporting-erratum.md` separates the historical 007C archive column from the fresh 008C/008D replay column, states that historical positionwise counts were not archived, and labels teacher-forced agreement as not evaluated; `README.md` links the erratum.

The function does not compute teacher-forced agreement; it explicitly refuses to claim it. That is the correct treatment of an unmeasured quantity and an ordinary experimental limitation, not a reporting defect.

## Test outcomes

| Command | Outcome |
|---|---|
| `python3 -m unittest -v tests.test_release_blockers_008d` | **4/4 passed**, 0 failures, 0 errors (5.99 s) |
| Focused + affected regressions (12 tests: 008D, 008B, KV-cache, Q4_1/Q8_1, transformer, activation) | **12/12 passed**, 0 failures, 0 errors (42.54 s) |
| Independent F10 probe | **PASS**: 280/280 archives unchanged; 13/13 runners safe; 48/48 entry points inventoried |
| Independent F02 probe | **PASS**: 14-case truth table correct; no unsupported aggregate success |
| Independent F03 probe | **PASS**: 17 cases, portable/native/GGML/dot agreement as documented |
| Independent F09 probe | **PASS**: metric separation and p-values reproduce to <1e-6 relative error |

The acceptance tests are genuine: they load real shared libraries, run both Forth implementations, recompute Student-t/Holm values from archived CSVs, and hash the archive tree before and after representative runs. They do not merely assert precomputed success booleans. The independent probes re-derive the same quantities without using the tests' assertions. Raw logs and probe sources are in [`evidence/`](evidence/).

## Archive and Git preservation

- All 280 tracked archive files at the 008C baseline are byte-identical to their committed blobs; manifest SHA-256 `e6ed8ae466c8a346c74e5d08f578e43ceb027ded618fbf15e741f2fcb4620b60`.
- The diff from the 008C baseline to 008D contains only additions: 3 archived 008A audit scripts and 12 008D deliverables. No previous archive was modified or deleted.
- The three pre-existing `experiments/008a-independent-audit/*.py` scripts were not modified.
- `FORTHBRAIN_UPDATE_ARCHIVES` was never set for a writer; no historical evidence was regenerated.
- No push or publication was performed.

## Release-blocking defects vs ordinary limitations

**Remaining release-blocking defects in the reviewed scope: none.**

The following are ordinary experimental or documentation limitations, not blockers for these four findings:

- Historical 007C token-ID arrays were not archived, so historical positionwise agreement is unrecoverable; `55/56` is correctly fresh-replay-only.
- Teacher-forced next-token agreement was not evaluated.
- Experiment 008 statistics remain retrospective and are not prospectively preregistered.
- Historical scripts stored inside immutable `experiments/` directories must be run only in a disposable export.
- 008D prose contains minor off-by-one counts (48 vs 49 entry points; 279 vs 280 archive files); the machine-readable inventory and manifest are correct.

## Final recommendation

The four specific findings identified by Experiment 008C are satisfactorily resolved. FORTHBrain remains an experimental research preview; this review does not certify security, production readiness, legal/licensing clearance, validated semantic control, or prospective five-criterion compliance.

**Model used:** `openrouter/deepseek/deepseek-v4.1-flash-1017` (no model advisors, no Anthropic models). **No remote push performed.**
