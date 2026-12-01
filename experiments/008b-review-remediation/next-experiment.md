# Proposed Next Experiment — Prospective Specificity & Matched-Harness Verification

Do not treat this proposal as a completed result. Now that Experiment 008B has remediated the confirmed review defects for a narrowly scoped research preview, future work should address the two largest remaining scientific and benchmarking gaps cleanly and prospectively:

## Track A — Prospectively Preregistered Causal Specificity Study (Experiment 009)

1. **Two-commit prospective freeze:** Commit the frozen research protocol, exact hypothesis tests (test statistic, sidedness, `alpha`, Holm–Bonferroni family size `m`, and random-control superiority test), immutable dataset split, and analysis script in a dedicated commit *before* running any held-out evaluation.
2. **Adequately powered control distribution:** Increase layer- and scale-matched random controls from `K = 12` to at least `K >= 100` (so an empirical rank test has minimum resolution `<= 0.01`, well below `alpha / m` after Holm–Bonferroni adjustment) and record exact activation distributions.
3. **Specificity and capability batteries:** Test the frozen `blk.22/e75` intervention (both `ACT-POS-ALL` and `ACT-POS-EXACT`) on:
   - Alternate sentiment label synonyms (`good`/`bad`, `favorable`/`unfavorable`) and multi-token answers.
   - Neutral sentiment prompts vs unrelated factual/arithmetic/reasoning prompts.
   - Full-vocabulary accuracy and perplexity/cross-entropy preservation (beyond two-token `P(valid)`).
4. **Complete observation-level archiving:** Archive per-prompt token IDs, raw baseline and intervened logits (or exact paired scores), discovery activation summaries, seeds, and full analysis code into a dedicated non-destructive experiment archive.

## Track B — Matched-Buffer, Matched-Harness Benchmark Audit (Optional Follow-Up)

1. **Matched attention microbenchmark:** Time Forth-authored NEON cached attention and C NEON attention on *identical saved real-activation buffers* inside a single native timing harness with equal warmup, randomized interleaving, and independent output validation for every timed Forth and C buffer (addressing F05).
2. **Matched end-to-end generation benchmark:** Use accurately labeled prompt fixtures, teacher-force identical continuation token IDs for matched compute comparisons alongside free-running decoding, log actual emitted token counts/IDs and stop reasons, and compare matched worker counts (`1T` vs `1T` and `4T` vs `4T`) with identical timing boundaries (addressing F06).
