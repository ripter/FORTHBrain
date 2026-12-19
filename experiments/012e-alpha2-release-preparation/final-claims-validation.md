# 012E — Final claims validation

**Result: PASS** (machine-readable detail in
[`final-validation.json`](final-validation.json); archive checks in
[`archive-integrity.json`](archive-integrity.json)).

| # | Claim family | Active verification result |
|---|---|---|
| 1 | CPU-only benchmark qualification | README/docs/site retain CPU-only, no Metal/quantized-KV comparison disclosures; alpha.2 release notes explicitly exclude Metal/new architectures/new acceleration. |
| 2 | Observed process-peak RSS scope | Matched-thread attribution removed from current announcements; README/docs/site state two `llama.cpp` process peaks over `10/12/16` threads, `27.72` vs `52.47`/`29.56 GiB`, `~47.2%`/`~6.2%`, and `92.6%` gap collapse; not isolated matched-thread memory measurements. |
| 3 | Pooled worst-case ratios | Both reproducible aggregations explained: single-row extrema `1.721/1.571/1.408/1.392` and cell-median extrema `1.79/1.58/1.47/1.45`; active article's false non-reproducibility claim removed; historical 012B archive untouched with additive `ERRATA.md` E-1. |
| 4 | Benchmark arithmetic | Portable successor recomputation matches archived 012B calculation in every computed field; headline ratios, whole-request totals, and RSS percentages recomputed from archived raw logs; active benchmark surfaces carry corrected wording. |
| 5 | Decode metric definitions | `committed_fwd = 7 / decode_fwd_s`, sampled vs committed distinction, token-0/pending-token boundaries remain documented; 128/128 generated-ID agreement does not claim logit equality. |
| 6 | Small-model limitation | `009I.4D` batched historical comparison (`626.84` vs `182.75 tok/s`) plus separate sequential `009I.4A` comparison; no general superiority claim over `llama.cpp`; removed unsupported `155.3/45.3` remains absent from current claims. |
| 7 | Activation-intervention scope | Active surfaces describe consistent label-margin shift within the documented task frame, captured logit-buffer restoration, and not a sentiment-specific neuron; alpha.2 does not claim scientifically established neuron-specific behavioral control. |
| 8 | Portable/native and elementwise wording | No kernel-library build required for portable core (runtime wrappers may compile), no GGML/llama.cpp dependency; native elementwise described as scalar binary64 system `exp` per element, not `expf`/vectorized intrinsics. |
| 9 | Regression and numerical evidence | Full discovered regression suite with all supported models configured (see `regression-results.json`); 012E bounded 27B validation complete; inherited small-model complete-logit preservation and HEAD-epoch reproductions match archived digests. |
| 10 | AI-development transparency | 012A/012B local Qwen4-35B-A3B; 012C implementation OpenAI GPT-6.2 Astra with documented provider-quota interruption/handoff; 012C closeout Kimi Pro Latest; 012D MiniMax-M4; 012E DeepSeek Flash Latest. Fictional Anthropic-review framing explicit; Anthropic did not commission, conduct, or author the review. |
| 11 | Expenditure ledger and arithmetic | `$224.82` since `008E` (`215.43+2.56+1.55+1.05+1.69+2.54`), `$311.27` metered AI lower bound (`+$86.45` pre-008), `$67.40` domain, `$378.67` combined; docs/site JSON byte-identical; narrative surfaces synchronized; Astra allowance/local Qwen4/excluded windows not monetized; 012E recorded unknown with no invented figure. |
| 12 | Release-note and announcement accuracy | Current ready-to-post files contain alpha.2 material and no stale matched-thread RSS, `expf`, "only archived", old totals, or unsupported claims; historical alpha.1 drafts explicitly retired; Bluesky posts all `<=300` characters; release notes accurately describe substantive changes and boundaries. |
| 13 | Repository/site/workflow/policy integrity | Relative markdown/site links and assets resolve; HTML/SVG parse checks pass; deploy workflow includes `release/v0.1.0-alpha.2` with pinned actions and `site/` artifact; new-material privacy scan clean; no production code changed during 012E; historical archives and original review manifest intact; published alpha.1 refs/tag unchanged. |

## Limitations explicitly carried forward (not release-blocking defects)

- Bounded 27B validation does not claim a long-context stress campaign, fresh
  performance comparison, hardware optimization, or cross-engine 27B logit
  equality.
- Metal GPU, Qwen4, MoE, vision, tool calling, training, Brainware persistence,
  and multi-Brain concurrency remain unimplemented; no security/hostile-input
  audit was performed.
- `012E` session metered cost is not available from harness telemetry; no figure
  is invented or included in the lower bound.
- Older archived alpha.1 release notes and historical experiment reports retain
  point-in-time stale wording; additive errata and active surfaces govern.
