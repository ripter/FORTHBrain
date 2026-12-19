# We Paid for an Adversary: What a Hostile Review Found in a Public AI-Built Project

> **Status:** Draft for owner review — **not published**. Prepared by 012B (`2026-12-15`); updated by 012E (`2026-12-19`) for the alpha.2 correction cycle. Do not publish without explicit owner authorization; contains no third-party commitments.
> **Companion archives:** [`012A` review archive](../../../experiments/012a-adversarial-public-review/) · [`012B` claims remediation](../../../experiments/012b-adversarial-claims-remediation/) · [`012C` runtime remediation](../../../experiments/012c-adversarial-runtime-remediation/) · [`012D` independent verification](../../../experiments/012d-independent-final-verification/) · [`012E` alpha.2 preparation](../../../experiments/012e-alpha2-release-preparation/)

**Author:** Chris Richards (Project Owner)
**Subject:** The December 2026 adversarial public review of FORTHBrain, what survived scrutiny, what did not, and what the project changed in response.

> **Framing note:** The review was conducted under a fictional Anthropic-researcher role-play framing. **Anthropic did not commission, conduct, or author this review**, and nothing here is an Anthropic product or position. The review model is owner-reported; the archive is preserved as a public-review artifact.

---

## 1. Why invite an attack on your own project?

FORTHBrain (published preview `v0.1.0-alpha.1`, with the `v0.1.0-alpha.2` correction cycle prepared below) is a programmable neural computer written in Forth, built almost entirely with AI assistance under explicit owner direction, and published with an unusually complete record: raw benchmark logs, failed hypotheses, additive errata, and a cost ledger. A complete record is only valuable if someone tries to break it.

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
- **A missing ledger row (R72).** A known `$1.05` API charge from assignment `011E` was absent from the cost ledger. Added; totals moved from `$305.99`/`$373.39` to `$307.04`/`$374.44`. By `012E` the ledger also included the owner-confirmed `012C` closeout charge (`$1.69`) and `012D` verification charge (`$2.54`); `012F` subsequently recorded the owner-confirmed `012E` charge (`$0.51`) in place of its prior unknown row, bringing documented totals to `$311.78`/`$379.18`; no subscription allowance or unrecorded session is monetized. Small number, large principle: a transparency ledger with a known gap is a defect, not a rounding error.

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

Every published number in the corrected material was recalculated directly from the archived raw stage logs (128/128 rows reconciled), the two pooled-ratio aggregations were independently reconciled, and the recalculations are archived with their methods.

## 6. The policy change

The failure mode the review exposed was not fabricated data; it was **wording drifting from what raw data supports** — matched-thread implications from process maxima, "verified" from "agreeing IDs", a retracted number surviving in a summary. In response, the project's `AGENTS.md` gained an evidence-verification section: every public claim must trace to archived raw evidence and be recalcable by an independent script; memory figures must name their exact metric and scope; corrections are additive; and external review conclusions are inputs, not authority.

## 7. What happened next

- **012C** implemented the six-item runtime remediation handoff (handled-exception stack recovery, model-lifecycle rollback, allocation ownership, request-local seeds and interface consistency, bounded stop-sequence matching, and the N01 metric rename). OpenAI GPT-6.2 Astra performed the implementation; its session was interrupted twice by provider quota limits and handed off after its final report at `47d8331`. Kimi Pro Latest performed the recovery and evidence closeout, including a reproducible follow-up audit; `012C` was not itself an independent sign-off.
- **012D** (MiniMax-M4) independently reproduced each deferred runtime defect on the pre-remediation revision, confirmed the corrections at the evidence head, verified the numerical-preservation captures, reconciled the benchmark-ratio aggregation, and identified the remaining bounded publication/validation items. It found **no production implementation defect**.
- **012E** (DeepSeek Flash Latest) corrected the remaining article/announcement wording, ran the full discovered regression suite with all supported models configured, completed the bounded 27B validation, synchronized the transparency and cost records, and prepared the local `release/v0.1.0-alpha.2` candidate without pushing or tagging.
- **012F** (DeepSeek Flash Latest) added permanent tag-triggered release infrastructure (`make release-check`/`make release`, tag-only Pages deployment with a latest-release guard, and idempotent prerelease-aware GitHub Release creation), recorded the owner-confirmed `012E` charge of `$0.51` in place of its unknown row without duplicate counting, and updated the alpha.2 release materials without changing engine production code, testing evidence scope, or creating the alpha.2 tag.
- A **twelve-item research backlog** (isolated RSS measurements, intervention specificity experiments, the BLAS/BF16 counterbenchmark, preregistration, outside replication, and more) remains queued with no commitments attached.
- The `v0.1.0-alpha.1` tag stays where it is. `v0.1.0-alpha.2` is a separate correction-cycle release candidate; no new Metal support, model architectures, inference acceleration, or scientifically established neuron-specific behavioral control is claimed.

## 8. Closing

An adversarial review is only as valuable as what you do with its worst hits. FORTHBrain's answer: correct the wording, recalculate the numbers from raw logs, preserve the failed attacks, add the missing ledger row, publish the disagreements — and keep the tagline that started it all: **FORTHBrain — The programmable neural computer.**