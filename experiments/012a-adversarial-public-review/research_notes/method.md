# FORTHBrain 011A — timing and work equivalence against llama.cpp

## Did they actually time the same task?

### Takeaway

**Yes for the token trajectory and forward count; no for identical arithmetic, harness overhead or a complete application.** The strongest challenge is the specific CPU implementation selected for this mixed-precision model. The outright reporting error is attributing one process-wide llama.cpp RSS peak to a particular thread count. Neither the old 8/7 problem nor a hidden prompt cache explains the published speed result. [Headline][site] · [raw samples][raw] · [drivers][fb-run] [and][ll-run] · [RSS assignment][bucket]

### Cited Findings

- **Provenance.** Anonymous public source/log inspection, no inference, build or project code executed. Public tip [00cc7b73dc85ee37de948a1273708928ffdbb232][head]. The report calls the baseline `e285832d22f8950cc5e49d567c7e2bb36575eb87` (M2); historical hashes were remapped. The [public benchmark commit 0b3fbd4170de6629f8ed62cc498182f58c405394][m3] has parent [d672aeeea754f1a41dd4153b630cdc9324ca1576, M2][m2]. I use that parent for core source, release tip for evidence; both 011A probes, Python runner and Stage 2 log match M3 byte-for-byte, and the five generation/Qwen source files cited below match M2 and tip. `forthbrain.fs` did change later (portable configuration fix). This is a public chronological identification, not proof of the historical binary. [Method][method] · [M2–4 report][milestones] · [remapping][remap] · [upstream pin fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3, 2026-11-13][up]
- **Machine/model.** Mac15,9 Apple M3 Max 12P+4E, 128 GiB, macOS 27.2.1 (26B131), AC, CPU only. Shared path to Unsloth `Qwen3.8-27B-UD-Q8_K_XL.gguf`, revision `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`, 31,457,991,680 bytes, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377` (archived digest, not independently downloaded). GGUF architecture `qwen35`, file type 15. Not uniform Q8_K: Q8_0 embedding and FFN matrices, BF16 attention projections and untied 5120×248320 output (2,542,796,800 bytes), F32 tensors. **64** text blocks (48 gated DeltaNet, 16 full attention), excluding block 64 NextN/MTP and vision. Upstream `return n_layer_all - n_layer_nextn;`, `load_mtp=false`. [Method][method] · [model and link][model] · [digest][sha] · [trunk][trunk] · [tensor table][tensors] · [layer count][layers] · [defaults][mdefaults]
- **Inputs verified independently.** Parsed assignments by cell index in Forth and array literals in C: 55/55 W3 and 185/185 CARD identical in order. Both start `248045`, end `248045,74455,198,248068,271,248069,271`; **no prepended BOS 248044**, no runtime template/tokenizer, no padding passed to the C driver. GGUF `add_bos_token=false`; recorded template SHA-256 `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce`. Exact serialized reconstruction below from lookup in [Qwen's pinned tokenizer JSON][tok], cross-checked with earlier [W3 text][w3] and [CARD literal][card]. Reproduce by ID, not by asking a chat frontend to guess a template. [Forth IDs][fb-ids] · [C IDs][ll-ids] · [metadata][tensors]

```text
<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{USER}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n

W3 SYSTEM: Keep answers brief and factual.
W3 USER: Explain in three short bullet points why unified memory bandwidth governs autoregressive large language model token generation on CPU, and distinguish prefill from single-token decode.

CARD SYSTEM: You are Sera Voss, quartermaster of a high-altitude meteorological station perched on the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. Setting: isolated stone observatory above timberline where winter fronts cut off the switchback trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, distinguish verified readings from estimates, and prioritize crew safety without theatrics.
CARD USER: Sera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells missed the winch sled before the fog closed in. Lay out tonight's shelter check, the 48-hour battery rationing schedule, and the safest plan for clearing the mast once visibility returns.
```

- **Output audit.** Matched all **128 distinct timed BENCH rows** in the two logs to JSON (all fields, adding stage from process grouping), 64 per prompt, each `gen=8 fwd_calls=7`. W3 `9,256,2972,10327,7428,770,20675,92217` → `*   **Memory-Bound Nature**:`; CARD `15771,49942,13,561,6331,369,8751,694` → `Understood. The situation is critical but`. No EOG. These are opening fragments, **16 distinct prompt-position decisions**, not 1,024 independent predictions or completed answers. Python stores unique strings and equality flags; it does not require agreement to exit successfully. Warmup IDs aren't printed. [Stage 1][s1] · [Stage 2][s2] · [raw JSON][raw] · [agreement logic][agree] · [tokenizer][tok]
- **Actual Forth path.** `fb-use-native` → workers, B=8, `fb-open` → `BENCH-NW forthbrain-parallel-r002-gemm`, `forthbrain-elem-on`, `q35m-snapshot`, greedy, stream 0, state reuse false. `fb-reset` each iteration. `fb-generate-tokens` → `cgen-from-tokens` → `arch-prefill` / `arch-step` → `q35m-prefill` / `q35m-step`. W3 = 6×8 + 7, CARD = 23×8 + 1 (singleton uses `q35m-core`). Every chunk loops over trunk layers; full-attention and recurrent projections are batched, attention / conv and DeltaNet state updates ordered by position. Only last prompt hidden row gets final norm and one `q35m-logits` vocabulary projection. Decode repeats embedding, trunk, norm, full head per step. F32 KV and recurrent state. [Probe][fb-run] · [API][api] · [generation][gen] · [architecture][arch] · [chunk loop][chunks] · [attention][attn] · [recurrent][rec] · [head and step][step] · [KV][kv] · [state][state]
- **Actual llama.cpp path.** Custom C, **not** upstream `llama-bench`. `n_gpu_layers=0`, `use_extra_bufts=(repack != 0)`, `n_ctx=4096`, `n_batch=n_ubatch=512`, equal batch/decode threads, FA disabled, K/V F32. One sequence ID 0, positions from zero, one 55- or 185-token prompt call (512 is a limit), then singletons; `batch.logits[i] = (logits_last && i == n - 1) ? 1 : 0;`. Upstream Qwen35 graph loops recurrent/full layers, can gather only output rows **before the last FFN** (`embeddings_nextn=false`), then norm and output; FORTHBrain does the final FFN across each chunk. Both request one full output distribution per call, not prompt-wide logits. [Driver][ll-run] · [parameters][ll-set] · [thread switch][ll-ids] · [graph][qgraph] · [crop][crop] · [default][nextn] · [conv and recurrent attention][qrec] · [DeltaNet][delta]
- **Counting and clocks.** The prompt produces logits for output 0. Neither engine feeds output 7 back. Forth `i 0= have-lo and 0= if` skips the initial forward, then feeds 0…6; `utime` accumulates the seven `arch-step` regions including pending-token bookkeeping. Printed `ng 1- 0 max` is inferred, consistent with the loop. C increments `fwd_calls++` after each successful singleton; `CLOCK_MONOTONIC` ns floored to µs. Greedy over 248,320 F32 logits, first maximum for finite ties; Forth skips nonfinites, C uses `>` from `x[0]` without a finiteness gate. Wall decode includes all eight selections and loop overhead. TTFT is prefill plus first in-memory selection/step, not time to displayed text. [Forth loop][loop] · [timers][gen] · [greedy][greedy] · [probe][fb-run] · [C][ll-run]
- **X2 resolved, wording still imprecise.** Historical `8/1.872426=4.27` vs `7/1.872426=3.74` were different numerators over the same Forth wall time. 011A uses `np / median(prefill_s)`, `7 / median(decode_fwd_s)`, `7 / median(decode_s)` and `8 / median(decode_s)` per cell. “Token 0 already forwarded” is imprecise: its **logits** were obtained at prefill; token 0 itself is the **first decode input**. Contrary to the erratum's reset implication, `arch-reset` at 301 precedes `utime drop to t-all0` at 309, after an additional probe reset; C `llama_memory_clear(..., true)` also precedes its clocks. No model/context startup, clear, chat rendering, tokenization, printing, network or streaming in primary timings. [Errata][err] · [formulas][calc] · [Forth timer][gen] · [C timer][ll-run]
- **Cache/order.** One unreported full warmup per prompt/config, then two measured runs at {8,10,12,16}, then new Stage 2 processes with one warmup + five per selected cell (union of 10 and per-prompt phase winners: Forth 10/12, each llama mode 10/12/16). Always W3 then CARD, both Forth stages first, mmap then repacked, sequential. Model and allocated buffers stay hot within process; no prompt-state hit. Forth resets dirty slots, llama requests data clear. Rationale: prior compressor carryover; endpoints report unchanged swap, idle resident owner service, not continuous thermal/cache controls. [Order/host][order] · [selection][pick] · [execution][run] · [Forth reset][reset] · [KV clear][clear] · [prior observation][prior]

### Inferences

- **Timing asymmetry — medium severity for exact comparability, high confidence; low evidence it explains the win.** Despite “ONLY” in the methodology, C times `llama_batch_init`, per-token allocations, filling, `llama_decode`, and `llama_batch_free` each call; Forth uses resident buffers. Conversely `llama_get_logits_ith` synchronizes *after* the forward clock, inside sampling. **Defense:** pinned CPU backend returns `ggml_graph_compute`, has null async get/sync callbacks, and GGML falls back to synchronous readback; median C sampling including retrieval is just 2.115/2.117 ms over **all eight** W3/CARD choices at 12 threads, vs Forth 7.147/7.169 ms at 10. No evidence of large deferred CPU work. **Verdict/remedy:** reasonable warm API forward timers, not identical kernels; preallocate batches and include explicit completed-logit barriers on both sides. [Method][method] · [C boundary][ll-run] · [allocation][alloc] · [synchronization][sync] · [CPU backend][cpu] · [fallback][get] · [logits copy][copy] · [rows][s2]

### Gaps

- No per-run binary/dispatch trace, cold-page control, continuous utilization record, independent weight rehash or reproduction here. `ctx=4096` is capacity; the final committed lengths are **62 and 192**, not a 4K-context throughput test. [Method][method] · [driver][ll-run] · [raw][raw]

## Which choices could invalidate a broader comparison?

### Takeaway

**High confidence that this is a comparison of different numerical implementations; unknown how much speed each difference buys.** The model puts a large fraction of work on BF16, where the pin has a conspicuous ARM source-path weakness. The test disables Apple's default BLAS backend and omits upstream's persistent pool setup. No published counterfactual establishes a reversal. [BF16 source][vec] · [Apple defaults][apple] · [upstream harness][poolup] · [reported cells][result]

### Cited Findings

- **Reproduction map.** Gforth-fast 1.0.2; `sh bench/build-engine.sh` runs Forth emitters → `clang -c -arch arm64` with selected `-mcpu=native+dotprod`/`-mcpu=native`, then `clang -arch arm64 -dynamiclib` (16 libraries). `sh bench/build-reference-llama.sh`: pinned archive, Unix Makefiles, Release, native ON, Metal/BLAS/ccache OFF, shared ON, tests/examples OFF; `GGML_ACCELERATE=ON` reported, separate from BLAS. 011A gives hash prefixes only; older matching full library hashes are [here][hashes]. Reference script builds capture tools, not `llama-bench-011a`; runner explicitly requires that binary. [Build][build] · [reference build][refbuild] · [method][method] · [runner][run] · [environment][env]
- **Exact invocation pattern from code** (not executed): `P=experiments/011a-public-release-engineering/probes`; `python3 "$P/run_cpu_bench_011a.py"` wraps `/usr/bin/time -l gforth-fast "$P/forthbrain-bench-011a.fs"` with `BENCH_MODEL`, `BENCH_WORKERS`, `BENCH_BATCH=8 BENCH_CTX=4096 BENCH_WARMUP=1 BENCH_REPS=2|5`, build libdir/cache and `OPENBLAS_NUM_THREADS=1`; C inherits process environment, `/usr/bin/time -l build/tmp/011a/llama-bench-011a "$MODEL" 4096 <0|1> 1 2 8 10 12 16`, Stage 2 suffix `1 5 10 12 16` after repack. **Inferred** missing compile step, not a recovered command: with `S=build/pinned-ggml-source`, `B=build/pinned-llama-build/bin` and output directory present, `clang -O2 -arch arm64 -I"$S/include" -I"$S/ggml/include" "$P/llama-bench-011a.c" -L"$B" -lllama -lggml -lggml-base -Wl,-rpath,"$PWD/$B" -o build/tmp/011a/llama-bench-011a`. [Paths][paths] · [wrapper][wrapper] · [runner][run] · [build pattern][refbuild]
- **Arithmetic.** Forth defaults to precision mode: `' bf16-prepare-f32 is op-bf16-prepare`, `bf16-prepare-f32 ... 2drop` leaves FP32 activations intact; batch preparation also bypasses rounding. Its separate portable reference profile explicitly enables `bf16-act-reference`. Native BF16 GEMV widens weights and activations to binary64 FMA, narrows output to F32; R002 replaces bounded batched BF16/F16 GEMM, **not** the single-token GEMV. Q8_0 uses quantized activations, SDOT and FP32 scaled accumulation. [Profiles][prof] · [BF16][bf] · [batch][batch] · [reference][refprof] · [dispatch][dispatch] · [backend][native] · [R002][r002] · [BF16 emitter][emit] · [GEMM bounds][bounds] · [Q8 emitter][q8]
- **Pinned generic GGML CPU path:** Q8_0×Q8_0 and BF16×**BF16** (`.vec_dot_type = GGML_TYPE_BF16`), so F32 inputs to those BF16 matmuls are converted. `ggml_vec_dot_bf16` contains AVX, RISC-V, POWER/s390 paths but no ARM NEON branch; fallback loops over expanded BF16 pairs with `ggml_float` (double) sum. No ARM BF16 case in the optional llamafile fast path either. Tiled switch doesn't list BF16. By contrast there is ARM Q8_0 repack dispatch. Earlier project analysis itself points to **4.89 GB** BF16 work per step. This is a source-path observation, not assembly inspection or a measured bottleneck fraction. [Traits][traits] · [packing][pack] · [BF16 dot][vec] · [double][double] · [llamafile][sgemm] · [tiled][tile] · [Q8][repack] · [historical attribution][attrib]
- **Parity evidence separated.** 009I.6.R “14/14 complete-logit cases: `bytes_differ = 0`” and final-row checks on timed runs compare against **Forth's own incumbent**. R001.R's 48/48 are six isolated blocks × eight captured inputs; complete fresh 64/64 layer, hidden and logit equality is token `760`, position zero, portable reference profile. Earlier 009I.2B.4 found 13/13 ordered top-five matches in another setup, but greeting max logit errors 0.16389–0.44062 and TV 0.00000063–0.002760. Earlier strict relative failures include a near-zero reference; do not represent old failures as measured 011A quality loss or erase later fixes. Release authors themselves say “arbitrary multi-token hidden-state/logit parity remains unresolved”. [Reference capture][own] · [qualification][parity] · [R001.R][r001] · [older comparison][old] · [near zero][near] · [release boundary][limit]

### Inferences

1. **High severity for a general CPU claim, high confidence in settings, unknown effect.** Apple defaults `GGML_BLAS_DEFAULT ON`, vendor `Apple`; `GGML_ACCELERATE` is a separate switch. With BLAS built, upstream adds accelerator backends; its `min_batch = 32` rule can admit contiguous F32-activation matmuls of these prompt widths with convertible Q8_0/BF16 weights, using conversion and SGEMM. **Defense:** not all shapes/buffers will dispatch, conversion can cost time and changes arithmetic; a one-row decode fails that threshold. BLAS-off isolates native GGML and is disclosed. **Verdict/remedy:** prefill against the Apple-default CPU stack is untested; don't claim BLAS would fix decode. Cross BLAS on/off with repack on/off and capture actual operator placement, precision and thread use. [Apple][apple] · [separate switches][opts] · [backend registration][accel] · [eligibility][blas] · [conversion/SGEMM][blasmm] · [Q8][qtype] · [BF16][btype]
2. **High severity for numerical equivalence, high confidence.** F32 KV and the same file don't equalize activation rounding, reductions or recurrent arithmetic. Two identical short greedy prefixes can coexist with materially different distributions. **Defense:** preserving more activation bits is not a shortcut to lower precision; the bit-identical internal controls and matching argmax paths are useful. **Verdict/remedy:** support “same tested greedy tokens,” not same logits, quality or proof of skipped work. Compare every timed profile separately against shared teacher-forced logits; isolate BF16 rounding and implementation with targeted ablations. [Forth][bf] · [GGML][traits] · [parity][parity] · [release][limit]
3. **Medium severity, high confidence in code, unknown cost.** Forth's count includes main + T−1 persistent pthreads. The custom C harness calls `llama_set_n_threads` but never `llama_attach_threadpool`; upstream `llama-bench` explicitly creates/attaches before warmup. Null defaults flow to GGML's `disposable_threadpool = true` branch per graph, freeing after compute. **Defense:** supported library usage; OpenMP may reuse physical workers, and creating a pool once per graph is not once per layer. **Remedy:** A/B attached and disposable pools with the same thread budgets; record OpenMP, affinity, effective P/E placement and wall cost before attributing the gap. [Forth pool][pool] · [driver][ll-ids] · [upstream][poolup] · [defaults][pooldef] · [handoff][handoff] · [lifetime][life]
4. **High severity for “matched 10-thread RSS,” high confidence: unsupported attribution.** Site: “applies specifically to the matched 10-thread comparison”. Forth 10-thread process max 29,766,434,816 B covers both prompts. C starts **one process per mode for `[10, 12, 16]`**, prints `BENCH_RSS` only after the loop. Runner returns one RSS and uses `rss_lookup[nt] if isinstance(rss_lookup, dict) else rss_lookup` for every cell. The 56,336,662,528 B repacked and 31,735,595,008 B non-repacked are **stage-process maxima**, not isolated 10-thread values or five-run medians. **Defense:** real high-water measurements; loading/repacking may dominate and the same peak may already occur at ten. **Verdict/remedy:** relabel immediately or rerun each engine × thread × prompt in fresh processes. The raw-byte reduction is 47.16% vs repacked but only 6.20% vs mmap, which gives essentially the same 10-thread decode. Separate startup peak, warm resident, mapped/shared and private footprint; don't equate RSS with memory needed to run. [Site][rssclaim] · [C loop][ll-ids] · [runner][run] · [bucketing][bucket] · [measurements][s2] · [rates][matched]
5. **Low severity for speed, high confidence factual correction.** README/site say scalar `libm expf`. The actual native SiLU and sigmoid loops widen `s` to `d`, emit **`bl _exp`**, narrow to `s`; the earlier contract review agrees. **Defense:** the scalar qualification is correct. **Remedy:** say “scalar binary64 libm `exp` per element, optionally distributed across workers,” and publish the linked-symbol check. [Claim][readme] · [binding][elem] · [SiLU][silu] · [sigmoid][sig] · [review][review]

### Gaps

- No recovered exact 011A C compile/link transcript in the reviewed methodology/build/runner; quiet logging and hardcoded `BENCH_LOAD` labels don't establish actual kernels, SIMD emitted by compiler, extra-buffer selection, OpenMP or power/thermal history. The script can reuse an existing source directory, so publish a clean build manifest, CMakeCache, checksums and loaded-library paths. [Quiet/logged parameters][ll-set] · [build][refbuild] · [runner][run]

## Can the speed headline vanish, and what would decide it?

### Takeaway

**Not by correcting the old numerator or charging sampling on these rows.** A better ARM BF16 implementation could affect both phases; the Apple BLAS question is chiefly prefill. A reversal on an optimized comparator is plausible but unmeasured. [Raw][raw] · [BF16][vec] · [BLAS][blas]

### Cited Findings

- From raw Stage 2 medians (Forth / repack=1 time), prefill W3 **2.691507 / 5.081899 s**, CARD **9.611084 / 15.974274 s** (12 vs 16 workers). Seven forwards **1.730822 / 2.560315 s** and **1.748053 / 2.561055 s** (10 vs 12). To tie with Forth fixed, llama.cpp needs **47.0% / 39.8% less prefill time** or **32.4% / 31.7% less decode time**, i.e. **118.5 / 116.1 ms per decode call**. These are break-even requirements, not predicted gains. [Stage 2][s2] · [table][result]
- Wall decode including all sampling at those counts: **1.738052 / 2.562433** and **1.755259 / 2.563171 s** ⇒ **1.474× / 1.460×**. Even selecting **one fixed thread count per engine by lowest median `total_us`** in Stage 2, prefill-through-eight-token internal wall is **4.436645 / 8.051439** and **11.369451 / 18.899655 s** (12 vs 16), **1.815× / 1.662×**. These are medians of observed totals, not sums of unrelated phase peaks; exclude load/reset/UI. Historical 0.8B prefill loss and limited sweep explicitly disclosed. [Logs][s2] · [scope][readme] · [clocks][gen] [and][ll-run]

### Inferences

- **Decisive rerun, in order:** (1) Reproduce exact pins, IDs, F32 KV, no FA, fresh state, equal thread budgets on same host. One fresh process per cell, separate cold/load and warmed trials, randomize balanced engine order with pressure recovery, instrument wall from identical preallocated input to synchronized host logits, plus separate reset, sampling, TTFT, full request and memory phases. Compare the original C wrapper, preallocated wrapper and attached pool. [Basis][ll-run] · [upstream][poolup]
- (2) At fixed pin cross Apple BLAS on/off × repack on/off; verify operator dispatch and effective threads. Sweep microbatch incl. 8 and full prompt, independently tune prefill/decode threads under equal budgets on held-out prompts; report matched and best **single deployable** settings separately. Profile Q8, BF16 trunk/head, recurrent graph and copies. Hold semantics constant for one run with a vectorized BF16×BF16 equivalent dot and one with Forth reference rounding; separately report current upstream and defaults (FA auto, F16 KV), never pool unlike numerical modes. [Basis][opts] · [defaults][defaults] · [dispatch][dispatch] · [BF16][vec]
- (3) For every claimed profile, use identical teacher-forced IDs at all checkpoints, finite counts and all 248,320 logits after prefill and each forward, shared prefix top-k/margin, absolute/normalized errors, TV/KL and held-out perplexity with tolerances fixed in advance; compare free greedy continuations separately. Add varied natural prompts, tails around 8 and 32, 512/2K/near-4K lengths and 128–512 decode steps within capacity. Preserve raw per-call records, layer/state diagnostics for divergence, build flags and counterbalanced repeats. If a tuned, quality-qualified comparator closes the above thresholds, withdraw the extension to optimized CPU inference; the original pinned observation still stands. [Basis][parity] · [earlier cross-engine metrics][old] · [capacity][gen]

### Gaps

- No public result in the reviewed 011A sweep for those counterfactuals. **Safe wording:** “On the reported M3 Max, the opt-in native profile beat a pinned CPU-only, BLAS-off llama.cpp API driver on two warm, pretokenized prompts and seven decode forwards. Eight greedy IDs matched per prompt; full cross-engine numerical equivalence was not established. Memory figures are process peaks over different sweep scopes.” [Method][method] · [results][result] · [scope][limit] · [logs][s2]

[head]: https://github.com/ripter/FORTHBrain/commit/00cc7b73dc85ee37de948a1273708928ffdbb232
[m3]: https://github.com/ripter/FORTHBrain/commit/0b3fbd4170de6629f8ed62cc498182f58c405394
[m2]: https://github.com/ripter/FORTHBrain/commit/d672aeeea754f1a41dd4153b630cdc9324ca1576
[up]: https://github.com/ggml-org/llama.cpp/commit/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3
[site]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/site/benchmarks.html#L52-L105
[rssclaim]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/site/benchmarks.html#L78-L101
[readme]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/README.md#L91-L115
[remap]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/README.md#L24-L33
[milestones]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/REPORT.md#L24-L33
[method]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/cpu-benchmark-methodology.md#L9-L34
[order]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/cpu-benchmark-methodology.md#L36-L46
[model]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/docs/models.md#L32-L44
[sha]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/logs/qwen27b-sha256.txt#L1
[trunk]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i1-qwen27b-compatibility/target-compatibility-contract.md#L24-L44
[tensors]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i1-qwen27b-compatibility/target-compatibility-contract.md#L98-L141
[tok]: https://huggingface.co/Qwen/Qwen3.8-27B/resolve/37561816e66b5b9153b1b64c10968c18c1e6f4a0/tokenizer.json
[w3]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i4a-performance-characterization/benchmark-methodology.md#L39
[card]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i6-native-elementwise/probes/009i6-model-bench.fs#L34
[fb-ids]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/forthbrain-bench-011a.fs#L35-L121
[fb-run]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/forthbrain-bench-011a.fs#L123-L176
[ll-ids]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/llama-bench-011a.c#L167-L202
[ll-run]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/llama-bench-011a.c#L18-L119
[ll-set]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/llama-bench-011a.c#L121-L165
[paths]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/run_cpu_bench_011a.py#L28-L42
[calc]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/run_cpu_bench_011a.py#L53-L95
[wrapper]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/run_cpu_bench_011a.py#L98-L120
[pick]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/run_cpu_bench_011a.py#L148-L164
[run]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/run_cpu_bench_011a.py#L177-L267
[bucket]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/run_cpu_bench_011a.py#L269-L287
[agree]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/probes/run_cpu_bench_011a.py#L289-L312
[s1]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/logs/cpu-bench-stage1.log#L1-L193
[s2]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/logs/cpu-bench-stage2.log#L1-L175
[raw]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/cpu-thread-sweep-results.json#L3015-L5366
[matched]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/public-benchmark-results.md#L11-L28
[result]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/public-benchmark-results.md#L51-L59
[err]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/benchmark-convention-errata.md#L8-L61
[limit]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/011a-public-release-engineering/authoritative-release-claims.md#L61-L76
[prior]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i6r-cpu-optimization-closure/matched-cpu-benchmark.md#L70-L78
[hashes]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i4a-performance-characterization/llama-cpp-comparison.json#L1-L8
[attrib]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i4a-performance-characterization/REPORT.md#L115-L116
[own]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i6r-cpu-optimization-closure/probes/009i6r-qwen27b-qualification.fs#L179-L192
[parity]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i6r-cpu-optimization-closure/qwen27b-qualification.md#L37-L96
[r001]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/r001r-independent-verification/REPORT.md#L20-L21
[old]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i2b4-qwen27b-experimental-generation/REPORT.md#L88-L126
[near]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i2b3-qwen27b-multi-token/REPORT.md#L14-L16
[review]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/experiments/009i6r-cpu-optimization-closure/numerical-contract-review.md#L31-L38
[env]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/tests/fb_config.py#L170-L180
[refbuild]: https://github.com/ripter/FORTHBrain/blob/00cc7b73dc85ee37de948a1273708928ffdbb232/bench/build-reference-llama.sh#L9-L53
[build]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/bench/build-engine.sh#L28-L54
[api]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/forthbrain.fs#L405-L407
[prof]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/forthbrain.fs#L250-L320
[loop]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/generate-cached.fs#L198-L250
[gen]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/generate-cached.fs#L277-L322
[arch]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/architectures/qwen35/arch.fs#L199-L205
[chunks]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-model.fs#L748-L833
[step]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-model.fs#L610-L683
[reset]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-model.fs#L518-L525
[refprof]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-model.fs#L953-L964
[attn]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-block.fs#L949-L1041
[rec]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-recurrent.fs#L874-L967
[kv]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-block.fs#L380-L383
[clear]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-block.fs#L527-L545
[state]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-recurrent.fs#L28-L35
[greedy]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/sampler.fs#L68-L89
[bf]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/bf16.fs#L57-L109
[batch]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/batch-ops.fs#L81-L94
[dispatch]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/qwen35-block.fs#L646-L751
[native]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/backends/apple-arm64/backend.fs#L134-L167
[r002]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/backends/apple-arm64/backend.fs#L284-L293
[elem]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/backends/apple-arm64/backend.fs#L338-L359
[pool]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/parallel-gemv-q4_0-q8_0.fs#L1-L17
[emit]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/arm64/generate-bf16.fs#L1-L16
[bounds]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/r002-gemm-native.fs#L41-L58
[q8]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/arm64/generate-q8_0-q8_0.fs#L31-L72
[silu]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/arm64/generate-elementwise.fs#L181-L195
[sig]: https://github.com/ripter/FORTHBrain/blob/d672aeeea754f1a41dd4153b630cdc9324ca1576/src/arm64/generate-elementwise.fs#L223-L237
[layers]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-hparams.cpp#L347-L349
[mdefaults]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-model.cpp#L3559-L3572
[qgraph]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/models/qwen35.cpp#L160-L240
[qrec]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/models/qwen35.cpp#L425-L494
[delta]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/models/delta-net-base.cpp#L79-L119
[crop]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-graph.h#L1104-L1112
[nextn]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-context.cpp#L200-L207
[alloc]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-batch.cpp#L1147-L1189
[sync]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-context.cpp#L4691-L4701
[cpu]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-cpu/ggml-cpu.cpp#L170-L201
[get]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-backend.cpp#L475-L487
[copy]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-context.cpp#L2414-L2425
[traits]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-cpu/ggml-cpu.c#L275-L409
[pack]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-cpu/ggml-cpu.c#L1277-L1389
[vec]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-cpu/vec.cpp#L139-L262
[double]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-cpu/vec.h#L10-L15
[sgemm]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-cpu/llamafile/sgemm.cpp#L4072-L4142
[tile]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-cpu/tiled/tiled.cpp#L1159-L1222
[repack]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-cpu/repack.cpp#L5110-L5120
[apple]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/CMakeLists.txt#L95-L103
[opts]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/CMakeLists.txt#L193-L196
[accel]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-context.cpp#L486-L501
[blas]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-blas/ggml-blas.cpp#L408-L433
[blasmm]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-blas/ggml-blas.cpp#L70-L149
[qtype]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml.c#L744-L751
[btype]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml.c#L901-L908
[poolup]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/tools/llama-bench/llama-bench.cpp#L2404-L2419
[pooldef]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-context.h#L440-L441
[handoff]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-context.cpp#L3126-L3145
[life]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/ggml/src/ggml-cpu/ggml-cpu.c#L3408-L3472
[defaults]: https://github.com/ggml-org/llama.cpp/blob/fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3/src/llama-context.cpp#L4423-L4442
