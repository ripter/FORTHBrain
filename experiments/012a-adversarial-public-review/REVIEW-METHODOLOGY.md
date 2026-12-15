# 012A — Recovered adversarial review: provenance and methodology record

**Assignment:** 012A (adversarial review preservation) · **Branch:** `development/012-adversarial-review-remediation` · **Starting commit:** `00cc7b73dc85ee37de948a1273708928ffdbb232` · **Recorded:** 2026-12-15

This document records what is known about the provenance, scope, and methodology of the
review preserved in this archive, and what is **not** known. It is authored by the
remediation agent (local Qwen4 model, owner-directed); it is not part of the recovered
review and does not modify any recovered document.

## 1. Fictional framing (read first)

The consolidated report and the nine research notes were authored as a **fictional
competitive-intelligence role-play**: an AI agent role-playing a researcher embedded in
a fictional Anthropic research team, tasked with a hostile technical assessment of
FORTHBrain for fictional management.

- **Anthropic did not commission, conduct, or participate in this review.** No Anthropic
  product, service, model, or process is referenced by the review.
- **This is not a real investigation.** It is a preserved artifact of a role-play exercise.
- **The effectiveness of the role-play framing is not established** by this archive.
  Whether the competitive persona improved, degraded, or distorted the technical
  assessment is itself an open question; the register in
  [finding-disposition.md](finding-disposition.md) dispositions each finding on its
  evidence, not on the persona that produced it.
- Per `AGENTS.md`, Claude and Anthropic models are not authorized for any FORTHBrain
  development work. This archive is preserved strictly as historical recovered evidence;
  all remediation (012A/012B/012C) is performed by the local model under owner direction.

## 2. Known provenance facts (owner-reported)

| Item | Value | Basis |
|---|---|---|
| Review date | 2026-12-15 | Owner-reported; documents self-date 2026-12-15 |
| Review model | GPT-6.3 Astra, reasoning effort "High" | Owner-reported; not independently verifiable from the documents |
| Document set | Nine research notes + one consolidated report | Verified in archive (10 files, digests in `evidence-manifest.json`) |
| Evidence basis | Website-first, then public source/reports/data | Stated in the report's "Evidence scope and first impressions" section and note headers |
| Reviewed snapshot | `ripter/FORTHBrain 00cc7b73dc85ee37de948a1273708928ffdbb232` (2026-12-14) | Stated in report and notes; matches the current starting commit |
| Scenario | Fictional Anthropic-researcher role-play with competitive motive | Report header: "Operation Discredit FORTHBrain · Internal technical briefing to fictional management" |
| Method | Static analysis and recalculation of **published** text and data only | Stated in report: "No project code, weights, client, installation, timing or fault injection was run for this report. No private archive was consulted." |
| Session termination | The parent review session hit a usage limit after report generation | Owner-reported; the review documents themselves do not discuss termination |
| Review cost | **Unknown. Subscription-based.** | No metered dollar amount is known. **No dollar value is recorded in this archive and none may be invented.** |

## 3. Scope and method as stated by the review itself

The review describes a two-phase, public-only methodology:

1. **Website-first pass.** Anonymous unauthenticated HTTPS GETs against
   `forthbrain.org`: seven distinct HTML pages, six substantive SVGs (read as XML, not
   screen-rendered), `config.js`, `styles.css`, and the cost ledger JSON. External links
   were treated as unopened leads, not corroboration. `robots.txt` and `sitemap.xml`
   returned 404 at observation (not broken navigation links).
2. **Public-source phase.** Anonymous public source, archived reports, replay rows, and
   primary comparator material (llama.cpp at pin `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`),
   pinned to the reviewed snapshot. Calculations are reanalyses of published text and
   data — medians, ratios, byte arithmetic, sign-flip enumeration — **not fresh
   executions**. No model was run, no build performed, no fault injection, no benchmark.

The report explicitly distinguishes: a public report that a test passed vs. an independent
reproduction; a demonstrable contradiction or stack effect provable statically vs. an
observed crash. That distinction is preserved here.

## 4. What is NOT known / not established

- **Exact original role-play prompt.** Unavailable. See [REVIEW-PROMPT.md](REVIEW-PROMPT.md).
- **Review cost.** Unknown; subscription-based; no dollar figure exists to record.
- **Independent verification of the model identity** used for the review. "GPT-6.3 Astra
  High" is owner-reported.
- **Whether the review session observed anything beyond public HTTP** (host logs, private
  archive, external model downloads are all reported as absent; this archive cannot
  independently confirm absence).
- **The live-website state at review time** beyond what the documents record (pages and
  ETags as observed 2026-12-15).
- **Whether any finding reflects current code.** The review pins `00cc7b73…`; the
  remediation branch starts from that same commit, so the pin and the remediation base
  coincide, but later 012C runtime changes must re-verify each defect before acting.

## 5. Archive integrity and intake

- The owner supplied ten documents via local staging at
  `experiments/012a-adversarial-public-review:/` (note: the supplied directory name ends
  in a colon; the committed archive directory is `experiments/012a-adversarial-public-review/`
  without it).
- Each document was copied byte-for-byte; `cmp(1)` confirmed identity for all ten;
  SHA-256 digests were computed before and after copying and matched. Canonical digests
  are recorded in [evidence-manifest.json](evidence-manifest.json).
- macOS `.DS_Store` files in the staging directory were excluded from the commit.
- The trailing-colon staging directory is untracked owner staging material. It is not
  committed. It may be removed by the owner after verifying this archive; the 012A agent
  does not delete owner-supplied material.
- No recovered document was edited. Any correction, qualification, or dispute of a
  finding is recorded **additively** in the register and downstream 012B artifacts, never
  by modifying the recovered text.

## 6. Disposition policy

Each finding receives a stable ID and a disposition from the vocabulary defined in
[finding-disposition.md](finding-disposition.md). The register extends the
`experiments/008b-review-remediation/finding-disposition.json` precedent
(Fixed / Corrected through documentation / Confirmed limitation / Deferred with
justification / Disputed with independent evidence) for the 012A→012B→012C split:

- **012A (this commit):** preserve, register, disposition. No production changes.
- **012B:** correct active public claims (website, README, docs) per the register;
  hand off runtime defects; update the evidence-verification policy.
- **012C:** runtime/source remediation of deferred defects; never in 012B.

Later evidence governs conflicts. The register does not automatically accept every
review conclusion, and it does not reopen historical defects already corrected
(e.g., the withdrawn 008 five-criterion claim stays withdrawn).

## 7. Document map

| File | Role |
|---|---|
| `REPORT.md` | Recovered consolidated report (byte-for-byte; do not edit) |
| `research_notes/*.md` | Recovered nine research notes (byte-for-byte; do not edit) |
| `REVIEW-METHODOLOGY.md` | This provenance record |
| `REVIEW-PROMPT.md` | Prompt-availability record |
| `finding-disposition.md` | Human-readable finding register + failed-attack preservation |
| `findings.json` | Machine-readable register (same IDs) |
| `evidence-manifest.json` | Digests, sizes, intake record, framing disclaimers |