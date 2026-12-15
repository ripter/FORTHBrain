# 012B — Evidence-Policy Changes

**Assignment:** 012B · **Recorded:** 2026-12-15
**Change:** A new section, "Evidence verification for published claims", was added to [`AGENTS.md`](../../AGENTS.md) (inserted between "Policy-safeguard files" and "Mandatory Git policy"). No existing `AGENTS.md` rule was removed or relaxed. `CLAUDE.md` and `.claude/settings.json` were not modified.

## Motivation

The December 2026 adversarial public review preserved in [`experiments/012a-adversarial-public-review/`](../012a-adversarial-public-review/) demonstrated a recurring failure mode: individual numbers were each traceable, but the *wording around them* drifted from what the raw data supports — matched-thread implications from stage-process maxima, "100% identical outputs" from ID agreement, "zero-build" from a build-system detail, a retracted throughput pair surviving in a summary, and a ledger missing a known `$1.05` charge. The register's routing (012B correction matrix) showed these are process defects, not one-off typos.

## Policy text (as added)

1. Every performance, memory, cost, or capability claim on active public surfaces must trace to archived raw evidence under `experiments/<assignment-id>/` and be recalcable from that raw data by an independent script. Derived summary JSON is for reconciliation, not a substitute for raw rows.
2. Memory and resource figures must name the exact metric and scope (observed whole-process peak RSS vs minimum RAM, private footprint, steady-state, model size) and the thread/prompt scope of each compared process; per-process maxima from different sweep ranges are not matched comparisons.
3. Cross-engine comparisons must state the timing class (warm internal timings vs client latency), which engine's phase winner is compared, and the source configuration; per-phase extrema must not imply a single configuration.
4. Wording corrections are additive: historical archives are never rewritten; errata and correction matrices govern over stale archived text.
5. External review conclusions are inputs, not authority: later or independent evidence governs; failed attacks are preserved with attached limitations.
6. Before publication, run a bounded verification pass: numeric agreement across README/`docs/`/`site/`/ledgers, ledger arithmetic, and well-formedness of edited HTML/XML.

## Worked example establishing the recalculation pattern

[`benchmark-recalculation.json`](benchmark-recalculation.json) was produced by parsing the archived raw stage logs directly (`build/tmp/012b/recalc.py`, temporary; method recorded in the JSON), reconciling all 128 timed rows against the derived summary, and recomputing every 012B-published figure (best-per-phase ratios, single-config totals, RSS arithmetic, breakeven thresholds, worst-case pooling). One reviewer figure that did not reproduce from raw rows (pooled worst-case ratios) was replaced by the recalculated values and the conflict recorded in the correction matrix §5 — the policy's "later evidence governs" rule applied to the review itself.

## What this policy does not change

- The 008B additive-errata precedent remains the correction mechanism for archived material.
- Model-authorization, Git staging, worktree, and evidence-preservation rules are unchanged.
- 012C runtime remediation ground rules live in [`runtime-remediation-handoff.md`](runtime-remediation-handoff.md), not in the policy section.