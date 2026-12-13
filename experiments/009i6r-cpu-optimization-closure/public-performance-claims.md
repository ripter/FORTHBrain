# 009I.6.R — Public Performance Claims Matrix (for the 011A release-preparation agent)

**Purpose.** For every claim that might appear in public developer-preview material: exact
proposed wording, supporting evidence, whether it was independently verified in this review,
the applicable hardware and model configuration, the qualification it needs, and a
classification.

**Classifications.** VERIFIED — suitable for publication with the stated qualifications.
HISTORICAL — valid for a specific earlier configuration. PROJECTED — not a measured
end-to-end result. DEFERRED — requires additional validation. UNSUPPORTED — must not be
advertised.

**Model used for this review:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no
Claude/Anthropic model or subagent.

**Common hardware for every VERIFIED item below:** Apple M3 Max (Mac15,9; 16 cores: 12 P +
4 E; 128 GiB unified memory), macOS 27.2.1, Gforth 1.0.2 arm64, CPU only (no GPU), AC power,
no thermal warnings. An owner-operated `llama-server` (Qwen4-35B-A3B, GPU-offloaded, port
8080) was resident and idle during every measurement; it was never terminated.

## 1. Verified claims

| ID | Proposed wording | Evidence | Independently verified? | Configuration | Necessary qualification | Class |
|---|---|---|---|---|---|---|
| C1 | "On an Apple M3 Max, FORTHBrain processes a 55-token prompt on Qwen3.8-27B (UD-Q8_K_XL) at about 18–19 tokens/s and generates at about 4.1 tokens/s using 10 CPU workers (batch 8) with `--gemm r002 --elem native`." | `qwen27b-qualification.md`; `independent-performance-results.json`; `logs/qwen27b-qualification-*-009i6r.log` | Yes (this review, real 27B, two runs, timed runs with 0-byte logit parity) | 27B, nw=10, B=8, context 4096, greedy, 8 generated tokens | One host, one model file, short prompt, context 4096 (not 16384); measured 18.16–18.85 tok/s prefill and 4.05–4.10 tok/s generation across two runs (3 and 5 repetitions); the slower run followed a 55.8 GB process and ran with about 7 GB in the memory compressor | VERIFIED |
| C2 | "On the same model, prompt and thread count, FORTHBrain's prompt processing is about 2.2–2.3× faster than pinned llama.cpp (commit fe14cad5, CPU-only, default weight repacking) and its generation about 1.6× faster." | `matched-cpu-benchmark.md`; `logs/llama-pinned-repack*-009i6r.log` | Yes (this review ran both engines on the same day with the same pinned llama.cpp binaries) | llama.cpp: 10 threads, `n_gpu_layers=0`, flash-attn disabled, F32 KV, `n_ubatch=256`, repack on; FORTHBrain: nw=10, B=8 | Each engine uses its own best batching for a 55-token prompt; llama.cpp W3 has 2 repetitions per mode (driver-fixed); llama.cpp decode excludes sampling, FORTHBrain includes it; short prompt; not a general superiority claim | VERIFIED |
| C3 | "Native Forth-authored ARM64 elementwise and normalization kernels make Qwen3.5-0.8B prompt prefill 1.45–1.49× faster and generation about 1.12× faster, with bit-identical output." | `independent-performance-results.json` (`qwen35_08b_complete_model`); archived 009I.6 values reproduced within 2 % | Yes | 0.8B, nw=8, B=8, 185- and 330-token prompts, 5 repetitions | Opt-in (`/elem native`, `--elem native`); small model; absolute times depend on host state | VERIFIED |
| C4 | "On Qwen3.8-27B the same kernels make prompt prefill 1.25–1.35× faster and generation about 1.09× faster, with bit-identical complete logits." | `qwen27b-qualification.md` | Yes (this review; previously a projection) | 27B, nw=10, B=8, context 4096 | Two runs (3 and 5 repetitions); the lower end was measured in a compressed-memory host state; opt-in | VERIFIED |
| C5 | "The native kernels are bit-identical to the portable Forth implementations: 0 differing bytes across 598 archived operation cases, 2,053 independent Python IEEE-754 elements per operation, a 106-case adversarial differential check at four worker counts, and 52 complete-logit comparisons on three models." | `numerical-contract-review.md`; `production-dispatch-verification.json`; `persistent-state-verification.json` | Yes (all re-run; the adversarial check is new) | Qwen3.5-0.8B (33 cases), SmolLM2-135M (5), Qwen3.8-27B (14) | "Bit-identical" means identical to FORTHBrain's portable binary64 contract, not to GGML/llama.cpp numerics | VERIFIED |
| C6 | "Isolated kernel speedups over the portable Forth loops: RMS norm about 5.6–5.8×, vector addition about 23–24×, SiLU-gated multiply 2.5× serial and 3.4–16.6× pooled, sigmoid-gated multiply 2.4× serial and 3.4–5.0× pooled." | `experiments/009i6-native-elementwise/operation-performance-results.json` (clean-host, 7 samples each) | No (not re-run in this review) | Exact production lengths, in-cache microbenchmark | Isolated microbenchmarks, not end-to-end; SiLU and sigmoid are scalar `libm exp` loops (the gain is interpreter-overhead removal plus worker partitioning, not SIMD `exp`) | VERIFIED (archive) |
| C7 | "In a multi-turn conversation the engine reuses committed neural state: in the review's two-turn server run, 193 of 224 prompt tokens were reused on the second turn and only the 31 new tokens were processed." | `independent-performance-results.json` (`qwen35_08b_server`); `logs/server-bench-009i6r.log` | Yes | 0.8B server, nw=8, B=8, `qwen38-27b` serializer, thinking off, preserve on | Requires an unchanged serialized prefix; edited or shortened history falls back to full replay | VERIFIED |
| C8 | "The incremental-turn prefill was 1.41–1.47× faster with native elementwise than with the incumbent kernels." | same | Yes (archived 1.406–1.476×) | 31 new tokens, 193 reused | **Prefill portion only.** End-to-end second-turn latency improved about 1.2× because decode dominates that turn | VERIFIED |
| C9 | "Dynamic context capacity: up to 32,768 tokens on Qwen3.5-0.8B and 4,096 on SmolLM2-135M; 16,384 verified on Qwen3.8-27B; logits are capacity-independent and KV reset clears only dirty slots." | `experiments/010c2-dynamic-context-capacity/`, `010c2r-context-closure/`; 27B dirty-slot reset re-verified at capacity 4096 in `qwen27b-qualification.md` | Partly (27B dirty-slot reset and 0.8B at 4096 re-verified; the rest is archived) | — | Long 27B prefills take minutes on CPU (13–18 tok/s); 32,768 on the 27B is allocation-only | VERIFIED (archive) |
| C10 | "Supported models: SmolLM2-135M (llama), Qwen3.5-0.8B and the Qwen3.8-27B text trunk (qwen35). Other GGUF files are refused at load time with a diagnostic." | `experiments/010a-unified-model-loading/supported-model-matrix.md`; this review's runs | Yes for the three named configurations | — | The 27B configuration is text-only (no MTP block, no vision); one architecture package per process; weights are not distributed with the repository | VERIFIED |
| C11 | "The standalone server is OpenAI-compatible (`/health`, `/v1/models`, `/v1/chat/completions`, streaming and non-streaming) with exact-prefix state reuse, request-local sampling, disconnect cancellation and per-request statistics." | `experiments/010b*`, `010c1`; `logs/server-bench-009i6r.log` | Yes for `/health` and non-streaming chat (this review); streaming, cancellation and statistics are archived | — | `/v1/completions` and `/v1/embeddings` are not implemented; single-flight; no tool calling, logprobs, logit bias or penalties (HTTP 400); loopback only, no authentication | VERIFIED |
| C12 | "SillyTavern connects through `Custom (OpenAI-compatible)`; this was validated with SillyTavern 1.19.1." | `experiments/010c1-conversation-compatibility/`; `docs/sillytavern.md` | HTTP contract re-exercised in this review; the SillyTavern UI was not re-tested | — | Sampler parameters that FORTHBrain does not implement must stay neutral, otherwise the server returns HTTP 400 | VERIFIED (archive) |
| C13 | "Every native numerical kernel the engine loads is emitted ahead of time by a Forth program in `src/arm64/`. C is used only for the `libcc` ABI glue and for independent competitor drivers that are never linked into the engine." | Source inspection: all 17 `add-lib` sites in `src/` and `backends/` load `libforth*` libraries built from `src/arm64/generate-*.fs` and `emit-r002-*.fs`; `reference/` and `bench/` C files are competitors/drivers | Yes (source-level) | — | The `libcc` wrappers are generated C; the research build also compiles C competitor libraries for validation | VERIFIED |
| C14 | "Model loading: the 27B opens in about 0.15 s with zero-copy mmap, versus 11.2 s for llama.cpp with default weight repacking (1.1 s with mmap and no repacking)." | `logs/qwen27b-qualification-*-009i6r.log`; `logs/llama-pinned-repack*-009i6r.log` | Yes | 27B; llama.cpp `n_ctx=256` | FORTHBrain's figure is `fb-open` (mmap plus validation); weights are faulted in on first use, so first-token latency is not 0.15 s. llama.cpp's figure includes repacking into extra buffers | VERIFIED |
| C15 | "Portable execution: the engine runs without any native library (SmolLM2-135M and Qwen3.5-0.8B verified); it is much slower than native execution." | `portable.p15` and `smollm2.portable` logit cases; `persistent-state-verification.json` | Yes (parity cases) | — | No portable speed claim is made; portable 27B prefill is impractical | VERIFIED |
| C16 | "Focused regression: 39/39 tests pass (about 656 s); the archived broad regression is 364/364 (2,474 s)." | `focused-regression-results.json`; `logs/focused-regression-009i6r.log`; archived `broad-regression-results.json` | Focused: yes (this review). Broad: no (not re-run) | — | The broad suite depends on developer-specific model paths on this host (see `developer-preview-readiness.md`) | VERIFIED (focused) / HISTORICAL (broad) |

## 2. Historical claims

| ID | Proposed wording | Evidence | Independently verified? | Configuration | Qualification | Class |
|---|---|---|---|---|---|---|
| H1 | "December 2026 comparison on Qwen3.8-27B: FORTHBrain 14.05 tok/s prompt processing and 3.67 tok/s generation versus llama.cpp 8.12 and 2.51 — about 73 % and 46 % greater." | `experiments/009i4d-batched-prefill/REPORT.md` §4.3, `complete-model-benchmarks.json`; FORTHBrain commit `fee3357ca0063775954ed61b0c6280b2b3edb26f` | Arithmetic and conditions verified; the llama.cpp side reproduces today within 1–2 % (8.21 / 2.49 tok/s) and the FORTHBrain incumbent side within 0.4–1.9 % (13.99 / 3.74) | FORTHBrain 009I.4D incumbent kernels, nw=10, B=8, cap 320; llama.cpp fe14cad5, 10 threads, repack on, `n_ctx=256` | The 009I.4D JSON stores only medians for llama.cpp (2 W3 repetitions). Superseded by C1–C2 for current software; keep only as a dated historical result | HISTORICAL |
| H2 | "Five-turn 27B conversation: 18.5× lower end-to-end prefill than forced single-token replay (12.26 s vs 129.29 s)." | `experiments/009i4d-batched-prefill/REPORT.md` §5 | No | 27B, nw=10, 514 cumulative tokens | Compares incremental B=8 against forced B=1 replay; not a comparison with another engine | HISTORICAL |
| H3 | "27B resident memory about 29.8 GB (mmap) versus 56.2 GB for llama.cpp default." | 009I.4D §6.2; this review measured llama.cpp 55.76 GB (repack) and 31.54 GB (mmap) | llama.cpp side yes; FORTHBrain RSS not captured in this review | cap 256 / `n_ctx=256` | FORTHBrain RSS grows with context capacity and touched KV slots | HISTORICAL |
| H4 | "Qwen3.5-0.8B: llama.cpp 627 tok/s prompt processing and 83 tok/s generation versus FORTHBrain 183 and 69 tok/s (December 2026)." | 009I.4D §4.3 | No (not re-measured) | 0.8B, 8 threads/workers, W3 | Shows that FORTHBrain is **not** faster on small models; must be stated wherever a llama.cpp comparison is published | HISTORICAL |

## 3. Projected claims

| ID | Statement | Evidence | Qualification | Class |
|---|---|---|---|---|
| P1 | "Elementwise and normalization fall from 25.5 % to 3.1 % of a 27B batch." | 009I.6 `operation-inventory.md`, `cpu-optimization-closure.md` (synthetic buffers at exact 27B shapes) | Per-component 27B profile is modelled; the end-to-end effect is now measured (C4) and agrees with the model within 2 % | PROJECTED |
| P2 | "Remaining CPU work is worth at most 1.02× (native SSM L2) or 1.05–1.07× (Q8_0 weak shape) on 27B prefill." | 009I.6 `cpu-optimization-closure.md` §3 (Amdahl estimates) | Estimates, not measurements | PROJECTED |
| P3 | "Attention becomes the dominant non-GEMM cost at long context (about 21 % at 500 tokens on 27B; larger at 2,000+)." | 009I.6 model; 0.8B measured 14.7 % at 328 tokens | 27B long-context shares are modelled | PROJECTED |

## 4. Deferred claims

| ID | Statement | Why deferred | What would verify it |
|---|---|---|---|
| D1 | 27B performance at the owner's 16,384-token context with native elementwise | Not run (bounded validation used 4,096) | Timed 27B run with `--context 16384` |
| D2 | Matched llama.cpp comparison at other thread counts (1, 6, 8, 12, 16), other prompt lengths (13, 128, 185-token card) and with a current llama.cpp commit | Not run; the host's llama.cpp checkout is at `c0bdc415` (2026-12-07) and no CPU-only build of it was made | Rebuild the driver against a CPU-only build of the newer commit; extend the driver to accept a token file |
| D3 | Qwen3.5-0.8B matched comparison at HEAD | Not run | `llama-bench-all` on the 0.8B GGUF at 8 threads plus a FORTHBrain run on the identical token sequence |
| D4 | llama.cpp W3 numbers with n ≥ 5 repetitions | The archived driver fixes 2 repetitions for W3 | Modify the driver's `reps` for W3 |
| D5 | SmolLM2-135M speed with native elementwise | Not measured | Small-model benchmark on SmolLM2 |
| D6 | Portable 27B execution | Impractical | — |

## 5. Unsupported claims (must not be advertised)

| ID | Claim | Why |
|---|---|---|
| U1 | "FORTHBrain is faster than llama.cpp" (unqualified) | False for small models: on Qwen3.5-0.8B llama.cpp was about 3.4× faster on prompt processing and about 1.2× on generation in 009I.4D (H4); even at HEAD the 0.8B prefill (about 276 tok/s) is far below llama.cpp's 627 tok/s. No universal superiority is claimed. |
| U2 | "009I.5C: 1.471× complete-prefill gain; 27B 100.0 s → 92.7 s" | Measured under owner CPU load; discredited by 009I.5C.R (16–20× inflation; clean-host figure 1.036×). |
| U3 | "27B outputs are numerically equivalent to llama.cpp" | Only bounded greedy token sequences on 13- and 55-token prompts matched token-for-token (009I.4A/009I.4D; in this review both engines produced `9,256,2972,10327,7428,770,20675,92217` on W3). Logit-level cross-engine equivalence is not established; the reference profile is position-zero only. |
| U4 | "2× CPU throughput milestone reached" | Measured gains are 1.32–1.56×. |
| U5 | "Vectorized SiLU / sigmoid kernels" | The SiLU and sigmoid kernels are scalar loops around the platform `libm exp`. |
| U6 | R002 statements that were retracted (for example the universal 64 MiB Q8_0 dispatch threshold, the SMMLA `nw=10` advantage, the `100 → 130 GB/s` figure) | Retracted in `experiments/r002e-research-errata/` and R002.C. |
| U7 | "A sentiment neuron" or "validated semantic control" through activation intervention | Withdrawn by the 008B/008D errata; the supported finding is an unconditional output-label logit bias on the tested prompts. |
| U8 | GPU/Metal acceleration, Qwen4 or MoE support, Brainware, adaptive learning or training, tool calling, vision, MTP/speculative decoding, concurrent Brains | Not implemented. These may be described only as planned or exploratory. |
| U9 | "The 1.30–1.36× 27B improvement is a projection" (as a current statement) | It is now measured at 1.25–1.35× (C4). Conversely, the 009I.6 per-operation 27B breakdown remains a projection (P1). |

## 6. Activation inspection and intervention (wording boundary)

| ID | Proposed wording | Evidence | Independently verified? | Qualification | Class |
|---|---|---|---|---|---|
| A1 | "FORTHBrain can observe an activation during a forward pass, install an additive intervention, sweep its strength, and restore the baseline logits bit-for-bit." | `src/act-probe.fs`; `probes/009i6r-activation-feasibility.fs` (this review: observed value, 151,361 of 196,608 logit bytes changed by a +5.0 intervention, 0 bytes after restore); `experiments/008-activation-research/` and errata | Yes, through the current engine API (this review); the archived example script `examples/activation-research-demo.fs` no longer loads at HEAD | The supported research finding is an unconditional output-label logit bias on the tested prompts — not a dedicated neuron and not validated semantic control | VERIFIED |
