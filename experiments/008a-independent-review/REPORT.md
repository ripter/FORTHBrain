# Experiment 008A — Independent scientific and numerical review

**Baseline reviewed:** `eea1518b9382cb41a64ba783b2123860ed2fa74a`

**Recommendation:** A **conditional, narrowly labeled experimental research preview** is justified if this review accompanies it and the misleading claims identified below are corrected in preview-facing material. **Not ready as-is** for a preview claiming validated semantic control, fully satisfied preregistered criteria, general numerical robustness, or equivalent performance to another inference engine. This is not a production-readiness or security assessment.

## Main results

* The inspected neural execution path is Forth-orchestrated: portable numerical words and Forth-generated ARM64 assembly implement the kernels; Gforth, system facilities and libcc provide runtime/ABI infrastructure. Python and GGML/llama.cpp are separately used for orchestration or reference, not as the reviewed Forth inference kernels.
* On an isolated source build, 16 of 17 selected baseline correctness tests passed. The remaining legacy cache test **failed** its exact-portable assertion because it enabled portable model kernels but left newer native attention enabled. An independent diagnosis recovered the failure and obtained exact Python-oracle agreement when *both* portable selectors were used. Three additional current-model, generation and tokenizer tests passed. See [numerical review](numerical-review.md) and the preserved logs; no prior test or tolerance was changed.
* Fresh execution of **760 prompt/condition measurements** reproduced the 008 primary, opposite, identity, 12 control and neutral aggregate results and the seeded family bootstrap intervals. The primary held-out shift was `−0.626304` logits, CI `[−0.668589, −0.587751]`; the opposite was `+0.586327`. This supports a reproducible, prompt-set-specific causal shift in the two specified output-token logits, not a demonstrated semantic concept.
* **High-impact reporting error:** the archived runner-up effects `−0.309205` and `−0.082157` belong to `blk.22/e524 MUL 3 EXACT` and `blk.22/e801 MUL 3 EXACT`, not the e696/e662 additive interventions named in the 008 report. Fresh evaluation of those reported e696/e662 interventions gave `+0.052466` and `−0.005154`, respectively.
* **The announced Holm–Bonferroni adjustment was not implemented.** Thus the archived `all_5_criteria_met` field does not establish all five stated protocol criteria, even though the observed primary shift is large and its unadjusted family interval excludes zero.
* A finite Q8_1 block filled with `2048.0` produces an infinite stored FP16 sum; the demonstrated Q4_1 dot can consequently become NaN. Portable and native quantizers also handle a NaN-containing block differently. The tested ordinary range is not evidence of unrestricted finite-range or non-finite equivalence.
* The 007D C-versus-Forth attention microbenchmark uses different input buffers and different timing boundaries. Its “chat” benchmark uses a repeated 32-token fixture rather than the named chat prompt, and sampled decoding can diverge between engines. Comparisons are useful scoped measurements, not matched-workload proof of an inherent language advantage.
* The matching model file was identified by its SHA-256 as Bartowski's Q4_0 GGUF of Hugging Face's SmolLM2; the source README does not give that pinned download and the clean-build scripts assume a local llama.cpp source tree. Build/test scripts can overwrite prior evidence if run directly in the original checkout.

## Documents and evidence

Read [claim-verification-matrix.md](claim-verification-matrix.md) for supported, partially supported and unsupported claims, and [findings.json](findings.json) for prioritized findings and proposed corrections. Detailed reviews cover [architecture](architecture-review.md), [numerics](numerical-review.md), [scientific methodology](scientific-methodology-review.md), [benchmarking](benchmark-review.md), [reproducibility](reproducibility-review.md), and [licensing](licensing-review.md). Machine-readable results are in [reproduction-results.json](reproduction-results.json), [recalculated-statistics.json](recalculated-statistics.json), and the new raw [replay-prompt-scores.csv](replay-prompt-scores.csv). [next-experiment.md](next-experiment.md) proposes a focused follow-up.

## Scope and independence

This was a review of representative code, evidence and tests, not a line-by-line audit or formal proof. The independent statistical harness recomputes metrics from fresh FORTHBrain executions; it is not an independent intervention implementation. Existing Python and pinned llama.cpp references were also exercised. Experiment 008 does not preserve its original per-prompt held-out scores or discovery activation tensor, so the original data cannot be independently reanalyzed without rerunning the model; our newly generated scores are explicitly distinguished from those original observations.

Not reviewed: security, hostile inputs, exhaustive thread/race behavior, every numerical edge, all tests or hardware platforms, alternate models and quantizations, general-language capability, external replications, or legal compliance of a particular distribution. No benchmark timings were newly claimed. No previous implementation was changed.

## Preservation and Git

The Experiment 008 starting commit was already committed and matched the requested hash. At the start, three untracked files in `experiments/008a-independent-audit/` predated this review; they were left untouched and excluded from the review commit. `archive-check.py` checks all 204 tracked files in Experiments 001–008 against that baseline and cross-checks the 189 hashes recorded by Experiment 008. Ignored Python bytecode caches are not part of this checksum claim. The final review commit and post-commit working-tree status are reported with the assignment response; no push was authorized or performed.
