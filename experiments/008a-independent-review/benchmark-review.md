# Benchmark methodology review

## What can be reproduced from archived data

The project preserves raw samples, counts, medians, IQRs and separate profiling in many experiments; 003A distinguishes warm/rotating buffers and logical throughput, while 007A/007D separate end-to-end model timings from kernel/profiling results. Recomputing all **118** 007D summary-group median total times from **1,630** raw rows found no discrepancy beyond reported rounding ([benchmark-recalculated.json](benchmark-recalculated.json)). We did **not** run a new performance benchmark, so those historical timings are not independently performance-replicated.

## Worker and timing comparability

The 007D claim “within 1.10–1.15×” compares Forth with **four LM-head workers only** against llama.cpp with **one worker across the engine**. The report also supplies 4T llama results, which is important: for the archived `chat_37p_16g` label, median decode is `285.39` versus `328.38` (llama 1T) and `598.30` tok/s (llama 4T). End-to-end totals are `171.165`, `102.625`, and `41.329` ms, respectively. These worker policies, decode and end-to-end numbers must not be conflated.

Timing boundaries also differ. FORTHBrain's `cgen-decode-fwd-us` sums **forward calls only**; llama.cpp's `TOTAL_US − TTFT_US` includes per-step argmax and batch/loop overhead. FORTHBrain's recorded prefill excludes first-token sampling, whereas llama.cpp TTFT includes it. Both load models outside their measured generation interval, but Forth cache reset precedes its timer and the exact scopes still differ. Thus the comparison is informative but not identical work per timed interval. Prefill is sequential cached steps in Forth vs batched llama execution; it is a legitimate engine comparison, not an isolated language/kernel comparison.

`bench/run-attn-007d-bench.py:100–132` times the C attention function from a Python `ctypes` loop, with fresh synthetic Q/K/V. `:137–179` times Forth from a Gforth loop using real activations copied/repeated from an eight-token cache. These are **not identical input buffers**, cache conditions, timer resolutions, or dispatch boundaries. C's Python-call overhead is especially important for microsecond/sub-microsecond cases. Despite the methodology's claim that every timed C/Forth buffer was validated, `benchmark-buffer-validation.json` contains only `c_neon_attn` entries; Forth timed buffers are not independently validated by that benchmark script. Separate correctness tests are valuable but do not validate the exact timed Forth bytes. The reported C-versus-Forth microkernel wins are therefore not a fair matched-buffer conclusion.

Both implementations use FP32 Q/K/V and native vector reductions with binary64 softmax, but reductions, contraction and accumulation differ. Other experiments include portable Forth binary64 accumulation versus FP32 SIMD; those are correctness baselines, not matched-precision speed comparisons. Pin the numerical contract and compiler flags per comparison.

## Workload identity and generated counts

The nominal `raw_5p_*` and `chat_37p_*` workloads are actually prefixes of `seq32_forth_apple_silicon` repeated to 1,024 tokens (`bench/run-attn-007d-bench.py:414–416`), not the named raw/chat fixtures. Both engines receive the same initial IDs for each comparison, but autoregressive outputs can diverge and subsequently change the workloads.

The benchmark discards the actual `cgen-from-tokens` return value (`:153`) and records the requested generation count as if emitted (`:217–227,296–303`); an early stop would overstate the Forth rate. An **untimed fresh check**, not a reconstruction of historical counts, found 16/16 and 64/64 emitted for both lengths 5 and 37. With 4T llama versus 4T Forth LM head, the 5-prompt/64-new outputs first differ at zero-based step 35 (`284` versus `3161`); the other three checked conditions had identical IDs ([benchmark-workload-check.json](benchmark-workload-check.json)). Thus identical initial tokens and equal lengths are not sufficient to establish equal autoregressive work. Teacher-force a common continuation and separately report free-running latency, actual count, stop reason and generated IDs.

## Other limitations and corrections

The 007D context-scaling microbenchmark synthesizes long K/V by repeating prior entries and manually sets cache state; it measures a useful controlled synthetic state, not end-to-end prefill of that context. Fast and slow configurations use different sample counts, groups are run sequentially, and hardware affinity, actual temperature/frequency, physical cache residency, and all other machine load were not independently established. “No thermal warning” is not a measured temperature.

`experiments/007c-kv-cache/generation-regression-results.json` says the France prompt does **not** exactly match cached llama (prefix 19/24) but also sets `all_56_greedy_tokens_exact_match_llama_cached: true`. Correct that aggregate claim rather than hiding the mismatch. Experiment 007D correctly reports its 56/56 claim against **uncached** llama, not cached.

Future comparison: use the same saved buffers and exact input IDs, aligned dimensions, precision and worker counts; run both sides in the same native timing harness with equal warmup/rotation, randomized interleaving, output validation for every timed buffer, fixed teacher-forced continuations, and separate uninstrumented total, prefill, forward and sampling intervals. Retain the raw data and failed runs.
