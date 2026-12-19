# We Paid for an Adversary: What a Hostile Review Found in a Public AI-Built Project

> **Status:** Draft for owner review — **not published**. Prepared by 012B (`2026-12-15`). Do not publish without explicit owner authorization; contains no third-party commitments.
> **Companion archive:** [`experiments/012a-adversarial-public-review/`](../../../experiments/012a-adversarial-public-review/) · [`experiments/012b-adversarial-claims-remediation/`](../../../experiments/012b-adversarial-claims-remediation/)

**Author:** Chris Richards (Project Owner)
**Subject:** The December 2026 adversarial public review of FORTHBrain, what survived scrutiny, what did not, and what the project changed in response.

---

## 1. Why invite an attack on your own project?

FORTHBrain (`v0.1.0-alpha.1`) is a programmable neural computer written in Forth, built almost entirely with AI assistance under explicit owner direction, and published with an unusually complete record: raw benchmark logs, failed hypotheses, additive errata, and a cost ledger. A complete record is only valuable if someone tries to break it.

So the project archived an adversarial public review: a hostile-reading session by **GPT-6.3 Astra** (owner-reported, High reasoning effort, subscription access) tasked with finding overstated claims, unfair comparisons, and unsupported conclusions in the public material. Two framing notes that matter for honesty:

- The review used a **fictional competitive role-play framing** (a fictional Anthropic researcher persona). Anthropic did not commission, conduct, or participate in any part of this work, and nothing in the review should be read as an Anthropic product or position. It was not a real investigation by any organization.
- The review ran on a **subscription**. No metered dollar cost is known, and none is estimated or invented anywhere in the project's records.

The complete review documents — ten files, byte-for-byte — are preserved under `experiments/012a-adversarial-public-review/` with SHA-256 digests in an evidence manifest.

## 2. What the review produced

The review's output was consolidated into a finding register: **78 findings (R01–R78), 6 note-only observations (N01–N06), and 20 failed attacks** that did not survive scrutiny. Every entry was dispositioned on its own evidence — because an adversary's verdicts are inputs, not conclusions. The dispositions live in `finding-disposition.md` and machine-readable `findings.json`.

Roughly: some findings were verified defects, some were valid limitations that had been under-disclosed, some had already been corrected historically, some were subjective criticism, and a substantial minority simply did not hold up.

## 3. What survived (examples)

- **Memory attribution (R01/R30).** The headline "47.2% lower peak RSS at matched 10 threads" was wrong in scope: each `llama.cpp` RSS figure was a single-process maximum over a 10/12/16-thread sweep, not a matched-thread measurement. Corrected wording is now canonical everywhere, with the honest `~6.2%` gap versus unrepacked also stated — including the uncomfortable fact that **92.6% of the absolute gap disappears** when the comparator stops repacking.
- **"100% identical outputs" (R14/R36).** What the data supports is that the eight generated token IDs agree in all 128 timed rows of both engines. Identical IDs do not establish identical logits or output quality. The claim was narrowed accordingly.
- **The unmeasured alternative (R10/R34).** The benchmark compared an opt-in native FORTHBrain profile against a custom C driver with BLAS off and no attached thread pool — while Apple BLAS defaults on at the pinned llama.cpp revision and the generic BF16 dot path has no explicit ARM NEON implementation. Whether tuning would narrow the gap is now disclosed as an open question with a defined counterbenchmark protocol, not hidden.
- **A missing ledger row (R72).** A known `$1.05` API charge from assignment `011E` was absent from the cost ledger. Added; totals moved from `$305.99`/`$373.39` to `$307.04`/`$374.44`. Small number, large principle: a transparency ledger with a known gap is a defect, not a rounding error.

## 4. What did not survive (also examples)

Twenty attacks were rejected, and the project preserves each one **with its attached limitations** rather than deleting it:

- "Repacking off erases all advantages" — demonstrably false; the throughput groups remain separated even at worst-case pooling, and the residual `~6.2%` memory gap is real (now correctly attributed).
- "Counted eight forwards while doing seven" — demonstrably false; the seven-committed-forward convention is now defined precisely in public docs (prefill produces the logits for choice 0; token 0 itself is the first decode input; choices 0–6 are fed back; the eighth is never fed back).
- "A C inference library in a Forth costume" — refuted; the GGUF parsing, tokenizer, server, worker pool, and ARM64 encoders are Forth, and the project says so precisely, including where C wrappers exist.

One apparent disagreement over a reviewer-derived *figure* turned out to be two different, both-reproducible statistics. The review's pooled worst-case ratios (`1.721×`/`1.571×` prefill, `1.408×`/`1.392×` committed-forward decode) are exact **single-row extrema**: fastest individual `llama.cpp` confirmation row ÷ slowest individual FORTHBrain row. The `012B` recalculation's figures (`1.79×`/`1.58×` prefill, `1.47×`/`1.45×` decode) are **cell-median extrema** over the same Stage-2 pool: fastest `llama.cpp` cell median ÷ slowest FORTHBrain cell median. Both reproduce exactly from the archived raw rows and support the same conclusion; they are not contradictory. Because row extrema are necessarily further out, the review's ratios are the smaller and **more conservative separation bound**. The published median-based headline figures remain correctly labelled as medians and are not silently swapped for the row-extreme bound. An earlier `012B` draft wrongly described the review's ratios as failing reproduction; that statement is superseded by the independent reconciliation in `012D`/`012E`.

## 5. What the headlines still say

The supported claims were retained, now with their boundaries attached:

- **~66–89% higher prefill** and **~47–48% higher committed-forward decode** versus each engine's best confirmed configuration, on the tested 27B CPU-only conditions (warm internal timings, two prompts, one host).
- Single-config whole-request totals: **4.44 s vs 8.05 s** (W3) and **11.37 s vs 18.90 s** (CARD) versus `repack=1` — roughly **44.9% and 39.8% less**.
- On the smaller 0.8B model, pinned `llama.cpp` is **faster**, and the project has always said so.

Every published number in the corrected material was recalculated directly from the archived raw stage logs (128/128 rows reconciled), and the recalculation is itself archived with its method.

## 6. The policy change

The failure mode the review exposed was not fabricated data; it was **wording drifting from what raw data supports** — matched-thread implications from process maxima, "verified" from "agreeing IDs", a retracted number surviving in a summary. In response, the project's `AGENTS.md` gained an evidence-verification section: every public claim must trace to archived raw evidence and be recalcable by an independent script; memory figures must name their exact metric and scope; corrections are additive; and external review conclusions are inputs, not authority.

## 7. What happens next

- **012C** receives a six-item runtime remediation handoff (stack contracts, callback lifecycle, allocation ownership, interface consistency, seed policy, stop-rescan) — no public claims, production code only.
- A **twelve-item research backlog** (isolated RSS measurements, intervention specificity experiments, the BLAS/BF16 counterbenchmark, preregistration, outside replication, and more) is queued with no commitments attached.
- The alpha tag stays where it is. No release moves were made as part of this remediation.

## 8. Closing

An adversarial review is only as valuable as what you do with its worst hits. FORTHBrain's answer: correct the wording, recalculate the numbers from raw logs, preserve the failed attacks, add the missing ledger row, publish the disagreements — and keep the tagline that started it all: **FORTHBrain — The programmable neural computer.**