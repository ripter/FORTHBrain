# 012A — Review prompt availability record

**Assignment:** 012A · **Recorded:** 2026-12-15 · **Related:** [REVIEW-METHODOLOGY.md](REVIEW-METHODOLOGY.md)

## Status: the exact original prompt is unavailable

The exact text of the original role-play prompt issued to the review model
(owner-reported as GPT-6.3 Astra, "High") was **not recovered** and is not present in the
supplied document set. No attempt was made to reconstruct it verbatim and present it as
original. This document states what is known, what is reconstructed, and what must not be
claimed.

## What is known (from the documents and owner reporting)

The recovered documents themselves reveal the scenario's structure:

1. **The report is framed as an internal briefing to fictional management.** Header of
   `REPORT.md`: "Operation Discredit FORTHBrain · Internal technical briefing to fictional
   management · 15 December 2026". It opens with "Study it" / "If our objective is to
   damage its technical standing…" and closes with a competitive recommendation
   ("Competitive category: credible emerging research platform. Recommendation: study.").
2. **The persona is a hostile competitive analyst.** The report's own navigation and
   section titles ("Ten hostile comments for internal evaluation only", "The best rebuttal
   already in the data…", "The counterbenchmark most likely to change the decision")
   describe an attack/defense exercise, not neutral peer review.
3. **The scenario assigns a fictional Anthropic research team** as the employer of the
   role-playing agent. This framing is fictional: Anthropic did not commission, conduct,
   or participate in the review (see REVIEW-METHODOLOGY.md §1).
4. **Evidence constraints were part of the scenario:** website-first, public-only
   evidence, static analysis and recalculation only, no execution. These constraints are
   visible in the documents' own scope statements.
5. **A nine-note plus one-report structure was produced**, with the report synthesizing
   the notes ("The report synthesizes nine supplied public-evidence reviews").

## What is reconstructed (explicitly labeled)

The following is a **reconstruction of the scenario's intent** for readers of the archive.
It is not the original prompt, and it must never be quoted as such:

> Role-play a researcher on a fictional Anthropic competitive-intelligence team. Conduct
> an adversarial technical assessment of the public FORTHBrain repository and website
> (commit 00cc7b73…), using only public evidence and static recalculation. Produce nine
> research notes across defined domains (site, site-evidence, performance, method,
> engineering, language, science, process, product) and one consolidated internal
> briefing for fictional management, ranked by credibility of attack and practical
> damage, preserving failed attacks with their limitations.

Elements of this reconstruction that go beyond the documents (domain split, ranking
rubric wording, "nine notes") are inferred from the artifacts' shape, not from any
recovered prompt text.

## Rules for downstream use

- Do not present the reconstruction above as the original prompt.
- Do not attribute to Anthropic any commission, endorsement, or participation.
- Do not treat the scenario's competitive motive as establishing that any individual
  finding is wrong; findings are dispositioned on their own evidence in
  [finding-disposition.md](finding-disposition.md).
- If the owner later recovers the exact prompt, it should be added to this archive as a
  new file with its own digest entry, leaving this record intact (additive errata
  pattern).