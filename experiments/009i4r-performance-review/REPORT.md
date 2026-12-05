# 009I.4R — Independent performance implementation review

**Readiness: B — Ready after specific bounded corrections.** The default-path data support the reported direction and magnitude of the performance improvements. Fix the six significant findings before relying on long conversational history, SmolLM2 continuation after changes or failed rebuilds, or Qwen reuse and batching with custom numerical policies. No critical defect was confirmed.

**Starting revision:** `4366f55c1dcf699717900064795d8c316e49ff58`, exactly as requested. The only initial working-tree entries were the two untracked recovery drafts. The review commit contains this directory only. The review model was **GPT-6.2 Sol (`openai/gpt-6.2-sol`)**, with no subagents. Testing used Gforth 1.0.2 arm64 on an Apple M3 Max (Mac15,9; 12 performance and 4 efficiency cores; macOS 27.2.1). The independent test and regression commands took about **169 s** in aggregate on their final runs; see the individual captures for timing. The review started `2026-12-05T17:14:02Z`.

## Findings that determine readiness

1. **Long assistant replies can corrupt stored history.** Crossing the first 4 KiB growth boundary dropped all 4,096 existing bytes in the probe, despite preserving the last appended byte and having already displayed the preceding text.
2. **SmolLM2 continuation can silently mix states or skip tokens.** `fb-continue` accepted KV from before a layer-hook replacement and produced different logits from replay. After an interrupted rebuild it appended the old pending token to a partial, still-valid cache, skipping two previously committed tokens.
3. **A worker partition change can make Qwen's exact-prefix cache stale.** Both logits and the layer-3 key cache differed on forced replay; incremental reuse had accepted all six old tokens.
4. **Batched Qwen prefill can silently skip a custom BF16 activation operation.** On the 27B target, built-in B=1 and B=3 matched exactly. With a custom prepare operation, B=3 admitted batching and differed from sequential full logits.
5. **A failed formatter copy retains temporary allocations.** A second-message allocation failure left one copied turn and the formatter records live across generic session clear.

The [findings register](findings.md) gives each root cause, evidence, impact, correction, and confidence, including five minor defects and two coverage weaknesses. Recommended remediation is bounded to correct ownership and rollback, make `fb-continue` bind to the committed history and hook policy, and use a shared compatibility rule for partition changes and batch preparation. Keep the correctness oracles byte-for-byte for unchanged built-in numerical contracts.

## Independent validation

Four independent probe programs and one model-free empty-session command produced the observations above. The positive 0.8B recovery control threw after one entire incremental suffix chunk had executed: the committed boundary went from 4 to 7 inside the callback and back to 4 on failure, and the full retry matched sequential logits at exact capacity. An injected scratch-allocation failure also invalidated and recovered, although it retained partial workspace. **11 selected existing regression tests passed**, with no skips; these included the portable/native GEMM contracts, built-in state equivalence and invalidation, streaming UTF-8, the CLI, and 0.8B/SmolLM2 correctness. Their coverage alone did not detect the independent findings. This was not a rerun of broad regression discovery.

The only target-model scenario exercised actual BF16 trunk weights, which are absent from the primary Qwen3.5-0.8B validation model. The final Qwen3.8-27B check used four three-token prefills, with no decode or timing comparison; one earlier four-prefill attempt masked the difference at the LM head and is preserved with the raw captures. All other probes used 0.8B, SmolLM2 or model-free fixtures. No models were downloaded.

## Archived claims checked

| Experiment | Cross-check and scope |
|---|---|
| **009I.4A** | The W2 archive supports **3.176×** decode and **2.951×** prefill versus the old one-worker `gforth` configuration. That combines runtime, worker and implementation changes. The same 10-worker `gforth-fast` pre-implementation decode was 301.675 ms/token vs 277.061 ms/token final (~1.09×), which better isolates the implementation and spin changes. The measured 10-worker median beat 8 workers by only ~0.6% and 12 by ~2.2% on W2; the log supports throughput at each count, not a proof of physical thread placement or a universal optimum. The 27B position-0 byte-identity comparison has narrower scope than the generated-ID agreement across the worker sweep. |
| **009I.4C** | Recomputed raw per-turn sums, token counts, and endpoint hashes: 27B processes **162 new of 514** prompt tokens, cumulative prefill **130.851 → 41.318 s** (3.167×), and fifth-turn TTFT **5.466×** faster. 0.8B/SmolLM2 cumulative prefill ratios are **3.164× / 3.263×**. Greedy IDs and final hidden/logit hashes match in the archived forced/incremental pairs; the 27B numbers are one run per mode. |
| **009I.4D** | 27B W3 raw medians recompute to **13.778 → 3.916 s** at equal 10-worker precision settings (**3.519×**). Archived 10-thread CPU llama.cpp values support **1.729× / 2.022×** for the repacked and mmap comparators, with matching recorded greedy IDs on the 55-token workload. This is a comparison of the tested CPU configurations, including llama.cpp repacking choices, not equivalent internal arithmetic or model-loading work. The five-turn **18.47×** headline is **fifth-turn engine TTFT**; cumulative prefill was **10.55×**, cumulative engine generation time **8.66×**. Archived full-model/state equality is supported for the specified built-in cases, not for the custom preparation case. |
| **009I.4D.1** | The archived real-27B transcript has ten turns of generation, nine incremental after the first, final `187` prompt / `168` reused / `19` new tokens, `20` stored user/assistant messages, and valid cache. The smoke used B=1 and a one-token generated limit, so it does not support byte preservation when the CLI assistant accumulator grows. The archived broad log reports 262 tests and `OK`. |

Core archived results are recomputed by [audit-evidence.py](audit-evidence.py); output is in [evidence/archived-metrics.json](evidence/archived-metrics.json). CPU performance was assessed from these archives and was not rebenchmarked.

## Integrity and review files

All **1,051 tracked historical archive files** match their review-start Git blobs by SHA-256. At the 4C starting revision 999 files were tracked; the local filesystem manifest counted those plus 12 ignored artifacts. 4C added 11 tracked files, so 4D's Git-based starting count of **1,010** is correct and does not represent loss. The earlier and later checksum manifests are reconciled in [archive-integrity.json](archive-integrity.json). Both recovery drafts still match their original SHA-256 hashes and remain untracked.

- [State reuse review](state-reuse-review.md) · [Batch execution review](batched-execution-review.md) · [Memory lifecycle review](memory-lifecycle-review.md)
- [Structured validation results](independent-validation-results.json) · [Reproduction and captures](reproduction.md)
