# FORTHBrain 011A — Authoritative Public Release Claims (`v0.1.0-alpha.1` Proposed)

**Purpose:** Authoritative claims specification for repository presentation and external documentation, reconciling `009I.6.R`, `009I.6.R2`, and `011A` evidence. Any future README, landing page, release notes, or announcement MUST stay within these boundaries.

---

## 1. Verified Capabilities

- **Engine Architecture & Separation:**
  - Embedded public engine entry point (`forthbrain.fs`) cleanly separated from interactive CLI (`cli.fs`), OpenAI-compatible HTTP/SSE server (`server.fs`), model architecture packages (`architectures/`), and hardware backend packages (`backends/`).
  - Pure-Forth **portable core** starts CLI and HTTP server and executes inference cleanly on Apple Silicon macOS with **zero compiled `.dylib` libraries** and **zero `llama.cpp`/GGML dependency**.
  - Optional **native ARM64 engine build** (`sh bench/build-engine.sh`) compiles 16 standalone `libforth*.dylib` libraries using system `clang` and macOS system libraries (`-lm`, `-lpthread`), without GGML headers or binaries.
- **Supported Models & Validation (`fb-load`):**
  - `SmolLM2-135M-Instruct-Q4_0.gguf` (`91,893,088` B, SHA-256 `bcc3af28...`, Apache-2.0): dense 30-layer Llama transformer, sequential prefill (`B=1`), context capacity `1`–`4096`.
  - `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B, SHA-256 `167183ae...`, Apache-2.0): 24-layer hybrid Gated DeltaNet + full attention text trunk, batched prefill (`B=8` validated), context capacity `1`–`32768` (`16384` long execution + `32768` stretch tested).
  - `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256 `af36ecb6...`, Apache-2.0): 64-layer hybrid text trunk only (trailing MTP block and vision `mmproj` tensors excluded), context capacity validated up to `4096`–`16384` (bounded workloads).
- **Forth-Authored Native Kernels & Workers:**
  - Forth-authored native ARM64 machine-code generators and persistent POSIX-thread worker pool execute quantized Q4_0/Q8_0/BF16/FP16 GEMV/GEMM, cached GQA attention, Gated DeltaNet recurrence, and causal convolution.
  - Note: `--elem native` elementwise SiLU and sigmoid loops dispatch C wrappers calling standard `libm expf` scalars (`for` loops), **not** hand-vectorized SIMD `exp` intrinsics.
- **Programmable Inspection & Intervention:**
  - Runtime operation replacement via `DEFER` boundaries and `/ops` / `/strict` / `/profile`.
  - Live SwiGLU activation observation and intervention (`src/act-probe.fs`, `examples/activation-research-demo.fs`), demonstrating 0-byte logit invariance during observation, controlled additive logit shift, and 0-byte bit-exact restoration (`act-restore`, `fb-reset`).
  - Interpretive bound (008B/008D errata): `blk.22 elem=75` on SmolLM2 shifts both sentiment and neutral statements in the same direction (unconditional output-label logit bias on tested prompts, not a validated dedicated semantic sentiment neuron).
- **OpenAI-Compatible Server & State Reuse (`tools/server/`):**
  - Loopback-only HTTP/1.1 + UTF-8 SSE server (`/health`, `/v1/models`, `/v1/chat/completions`), validated with `curl` and isolated SillyTavern `v1.19.1`.
  - Exact-prefix persistent KV/SSM state reuse (`reused > 0`), client-disconnect cancellation cleanly invalidating partial neural state, dynamic capacities, and fail-closed HTTP `400` errors on unsupported parameters (`frequency_penalty`, `presence_penalty`, `repetition_penalty != 1.0`, `min_p != 0`, `tools`, `logit_bias`, `logprobs`, vision, `/v1/completions`, `/v1/embeddings`).

---

## 2. Qualified Benchmark Results

All published performance figures MUST carry exact model, hardware, OS, execution options, thread count, prompt length, decode metric definition, and memory footprint:

- **27B CPU Benchmark (`011A`, `Qwen3.8-27B-UD-Q8_K_XL.gguf`, Apple M3 Max 16c `12 P + 4 E` 128 GiB, macOS `27.2.1`, CPU-only, `ctx=4096`, `n=5` medians):**
  - Engine profile: opt-in **`--gemm r002 --elem native`**, batch `B=8` (**not** compiled incumbent defaults).
  - Reference competitor: pinned `llama.cpp` `fe14cad5` (`GGML_METAL=OFF`, `GGML_BLAS=OFF`, `F32` KV, `n_batch=512`, `n_ubatch=512`), `repack=1` (`52.47 GiB` RSS) and `repack=0` (`29.56 GiB` RSS).
  - Greedy generated tokens (8 tokens) matched 100% identically across all runs of both engines (`W3`: 55 tok; `CARD`: 185 tok).
  - **Matched 10 threads:** FORTHBrain `19.40` (W3) / `18.31` (CARD) prefill tok/s and `4.044` / `4.004` `committed_fwd` decode tok/s (`27.72 GiB` RSS) vs `llama.cpp repack=1` `8.19` / `8.62` prefill and `2.504` / `2.504` decode (`52.47 GiB` RSS).
  - **Best measured per engine among `{8, 10, 12, 16}` threads:** FORTHBrain `20.43` / `19.25` prefill (`12` threads) and `4.044` / `4.004` decode (`10` threads) vs `llama.cpp repack=1` `10.82` / `11.58` prefill (`16` threads) and `2.734` / `2.733` decode (`12` threads) — a **`1.66–1.89×` prefill** and **`1.47–1.48×` decode** advantage under these tested CPU-only conditions, using `24.75 GiB` less peak RSS than `repack=1`.
- **Small Model Contrast (`009I.6.R`, `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`):**
  - FORTHBrain `--gemm r002 --elem native` (`nw=8, B=8`) measured `45.3` prefill / `68.5` decode tok/s on CARD (`185` tok), whereas pinned `llama.cpp` was **~`3.4×` faster on 0.8B prefill** (`155.3 tok/s`). Small-model CPU throughput is explicitly **not** faster than `llama.cpp`.

---

## 3. Historical Measurements (Superseded / Errata-Bound)

- Historical `009I.4D` and `009I.6.R` numbers remain archived for audit traceability.
- **Decode denominator erratum (`X2`):** Historical `009I.6.R` JSON fields labeled `decode_tok_per_s_median` (`4.27`, `4.67`, `4.68`) used `8 / decode_s` (`sampled_tok_per_decode_s`), while Markdown tables (`3.74`, `4.09`, `4.10`) used `7 / decode_s` (`committed_decode_step_e2e_tok_s`). New reports MUST label decode metrics explicitly per `benchmark-convention-errata.md`.
- **Host/Hardware errata:** `009I.4D` misstated Apple M3 Max as 14 cores (actual: `16` cores, `12 P + 4 E`). Run B of `009I.6.R` showed 4–5% memory-compressor penalty after a `55.8 GiB` `llama.cpp` process. Contaminated `009I.5C` runs must never be cited.

---

## 4. Projected Performance

- Prior `009I.6` 27B end-to-end projections (`1.30–1.36×` over incumbent) were replaced by actual measured 27B qualification (`1.25–1.35×` prefill speedup over incumbent on `009I.6.R`) and `011A` CPU sweeps. No unverified end-to-end performance projections are published as release claims.

---

## 5. Deferred Validation

- **32K context inference on 27B:** Only allocation at `32768` was verified; actual long-prompt execution and latency benchmarking beyond `ctx=4096`–`16384` remain deferred.
- **Non-Apple / non-macOS platforms:** Linux, Windows, x86_64, non-Apple ARM64 boards, and Forth runtimes other than Gforth 1.0.2 are unvalidated.
- **Multi-token cross-engine numerical equivalence on 27B:** R001 reference-compatible profile establishes position-0 byte identity on the tested configuration; arbitrary multi-token hidden-state/logit parity remains unresolved (Stage D / Gate E criteria).
- **Security & hostile-input hardening:** No security audit has been completed.

---

## 6. Unsupported Claims (Explicitly Prohibited)

Public release copy MUST NOT claim or imply any of the following:

1. **Unqualified superiority over `llama.cpp`:** Never claim FORTHBrain is "faster than llama.cpp" in general (0.8B prefill is ~3.4× slower than pinned `llama.cpp`; Metal GPU, quantized KV, and other quantizations were not compared).
2. **Global thread-count optimality:** Never claim the best measured thread count (`12`/`10` FORTHBrain or `16`/`12` `llama.cpp`) is globally optimal across untested flags or hosts.
3. **The ~4.7× historical progression as a controlled benchmark:** `0.87 -> 4.10 tok/s` mixes different historical workloads, prompt shapes, and milestones and is not a controlled single-variable comparison.
4. **Vectorized native SiLU / sigmoid:** Do not describe `--elem native` SiLU or sigmoid as SIMD-vectorized (`libm expf` runs in scalar C loops).
5. **Universal cross-engine bitwise equivalence:** Do not claim general bitwise parity with `llama.cpp` beyond documented position-0 reference profile checks or matched greedy tokens on tested prompts.
6. **Full 32K qualification solely from allocation:** Do not claim 32K inference qualification on 27B without long-sequence execution evidence.
7. **Unimplemented roadmap items:** Do not advertise Metal / GPU acceleration, Qwen4 architecture support, MoE models, vision/multimodal execution, MTP/speculative decoding, tool calling, Brainware persistence, continual learning, or multi-Brain concurrency as implemented.

**Approved summary phrasing:**
> *"FORTHBrain is a programmable neural computing engine written in Forth, running on Gforth 1.0.2 with optional Forth-authored native ARM64 kernels and documented Apple Silicon system-library dependencies."*
