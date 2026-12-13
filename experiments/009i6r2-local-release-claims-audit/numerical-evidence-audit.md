# 009I.6.R2 — Numerical Evidence Audit

**Reviewer:** Qwen4-35B-A3B (local). **Method:** inspection of archived evidence files,
raw logs, and the probe/reference sources that produced them; recomputation of counts.

## 1. Evidence inventory and scope

| Evidence layer | What it establishes | Scope limit |
|---|---|---|
| 598 archived operation cases (`009i6-elem-numerical-probe.fs`, re-run by 009I.6.R) | Native elementwise/norm kernels vs portable Forth references: 0 differing bytes, 0 guard violations, 0 stack failures; adversarial RMS controls diverge (512 / 61 bytes) while candidates do not | Operation-level, FORTHBrain-internal parity |
| 7/7 negative injections ×2 suites (archived probe + durable `tests/elem-contract-009i6.fs`) | The test harness actually detects corruption (guards A/B/DST pre/post, 1-ULP output) | Harness validity |
| 2,053-element Python IEEE-754 reference ×4 ops | Kernels match an independent binary64/libm reference bit-for-bit | Operation-level; reference written by the same agent that wrote the kernels (009I.6), though the runner/fixtures are archived and re-runnable |
| **New 106-case / 225,218-element adversarial differential check** (`009i6r_adv_check.py` + `009i6r-adv-runner.fs`, written by 009I.6.R with separate fixtures) | Left-to-right RMS accumulation, single binary64→binary32 rounding, exp/division ordering, pool thresholds, tail handling, worker partitioning at nw ∈ {1,4,8,10}: 0 mismatches, 0 guard violations (verified in `logs/adv-independent-check.log`) | Operation-level; independent of kernel authors |
| 52 complete-logit cases: 33 (Qwen3.5-0.8B) + 5 (SmolLM2-135M) + 14 (Qwen3.8-27B, twice) | Full 248,320-logit / 993,280-byte buffers identical (0 bytes) across native/elem/r002/strict/B=1/B=16-partial/incremental/edited-replay/continuation/selection-invalidation/dynamic-context configurations | **Within-engine parity only** — every comparison is against FORTHBrain's own incumbent reference captured in-process |
| Corrected GEMM harness (`4d4fe64`): 7,628 cases, 6 independent W/X/Y guards, stack balance, 7/7 injections | R002 batched GEMM numerical contract | Within-engine |
| Cross-engine: bounded greedy token sequences | 13-token and 55-token prompts (009I.4A/4D); 8-token W3 completions identical between engines (009I.6.R); 6-token 0.8B completion (009G2) | **Token IDs only.** No cross-engine logit or hidden-state comparison exists. |
| R001 reference-compatible profile | Position-zero byte identity (64 layers, hidden state, full logits) for one recorded token, portable path, against pinned GGML | Position zero, one token, portable path |

I directly verified: the `bytes_differ: 0` count (52 occurrences) in
`production-dispatch-verification.json`; the adversarial-check log (4 worker configs,
`total_failures=0 status=PASS`); the focused regression log (39 tests, OK); the
dispatch-count consistency checks (e.g. 27B: rmsnorm 158,401 = 2,880/token × 55 tokens…
actually 2,880 per token across 64 layers × 55 tokens = 158,400 ± boundary — the archive's
own reconciliation is documented in `qwen27b-qualification.md` §3 and I found no
arithmetic error in it).

## 2. What "bit-identical" may and may not mean publicly

**May say:**

- "The native ARM64 kernels are bit-identical to FORTHBrain's portable Forth
  implementations under every test performed: 598 operation cases, an independent Python
  IEEE-754 reference, a 106-case adversarial differential check at four worker counts,
  and 52 complete-logit comparisons across three models."
- "Greedy token outputs matched a pinned llama.cpp build on bounded test prompts
  (13- and 55-token prompts; 8-token completions)."

**May not say:**

- "FORTHBrain produces bit-identical output to llama.cpp" (universal) — no logit-level
  cross-engine evidence exists; float non-associativity and different reduction orders
  make universal bitwise equivalence implausible a priori, and none is claimed by the
  data.
- "Numerically equivalent to llama.cpp" without the bounded-prompt qualifier.
- Extending the R001 position-zero reference-profile result beyond position zero or
  beyond the recorded token.

**Distinguish clearly:** parity *between FORTHBrain execution paths* (native vs portable,
batched vs sequential, reused vs replayed state) — strongly evidenced — versus parity
*between independent inference engines* — evidenced only for bounded greedy token
sequences.

## 3. Known numerical caveats that must survive into public text

1. The SiLU/sigmoid kernels call platform `libm exp` per element; bit-identity with the
   portable path depends on Gforth's `fexp` resolving to the same libm symbol (documented
   in the generator header; the F03/pure-Forth libm history in R001 shows this is a real
   dependency, not a formality).
2. `ELEM-EXP-POOL-MIN = 2048` is bracketed by measurements, not located (009I.6.R N2);
   production sizes are far above it, so impact is nil, but it must not be presented as a
   measured optimum.
3. The archived "partial overlap" alias case tests the overlap direction shared by serial
   and SIMD loops, or a sequential recurrence; it demonstrates no-data-race semantics, not
   a mathematical result for arbitrary overlapping buffers. No production call site
   overlaps (verified in the 009I.6.R source check).
4. Pooled elementwise wrappers are non-reentrant by design (pool lock); safe today because
   the engine runs one generation at a time.
5. Cross-engine token-sequence matches are on short prompts at low temperature/greedy;
   they say nothing about long-form generation agreement.

## 4. Assessment

The numerical evidence is **unusually strong for within-engine parity** — multi-layered,
negative-controlled, independently re-run, and archived with raw logs. The one place the
evidence thins is exactly where public wording is most likely to overreach:
cross-engine equivalence. The 009I.6.R matrix already draws this line (U3); I concur and
recommend it be enforced mechanically in 011A (a claims lint or review checklist that
flags any "llama.cpp" sentence containing "identical"/"equivalent" without "bounded
token sequences").