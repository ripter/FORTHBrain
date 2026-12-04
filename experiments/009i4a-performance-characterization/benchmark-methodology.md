# Benchmark Methodology — Experiment 009I.4A

## 1. Experimental Discipline and Host Conditions

- **Hardware:** Apple M3 Max (`arm64`), 128 GiB unified memory (`137,438,953,472` bytes), 16 CPU cores total:
  - **12 Performance cores** arranged in **two 6-core L2 clusters** (`16 MiB` shared L2 per cluster, `128 KiB` L1D per core).
  - **4 Efficiency cores** in one cluster (`4 MiB` shared L2, `64 KiB` L1D per core).
  - `128 B` cache line size; measured CPU-only DRAM streaming read ceiling: **`127.15 GB/s`** (`10^9 B/s`, measured across a `2 GiB` NEON streaming probe).
- **Sequential execution:** All benchmark processes ran strictly sequentially (one benchmark process at a time). No local LLM servers, GPU jobs, or concurrent build/test tasks ran during timed passes. Transient macOS Spotlight indexing (`mds_stores`) observed during initial repository inspection finished before profiling (`load average ~1.46`). Routine macOS desktop services (`WindowServer`, terminal, harness) remained active at ~0.2–0.3 cores total.
- **No GPU:** In accordance with `AGENTS.md` and Section 9, all FORTHBrain and pinned `llama.cpp` benchmarks are strictly CPU-only (`GGML_METAL=OFF`, `GGML_BLAS=OFF`, `n_gpu_layers = 0`, `type_k = F32`, `type_v = F32`, `flash_attn = DISABLED`).

## 2. Phase Separation (Load, Tokenize, Prefill, Decode)

Every benchmark driver records separate microsecond counters (`utime` in Forth, `clock_gettime(CLOCK_MONOTONIC)` in the C reference driver) so phases are never conflated:

1. **Model loading (`open_us`):** Read-only `mmap` (`brain-open-us`), GGUF metadata parsing (`g-meta-us`), tensor directory validation (`g-tdir-us`), architecture validation, tokenizer table initialization (`tok-init`), and hybrid KV/recurrent/scratch allocation (`q35m-alloc`).
2. **Serialization and tokenization (`serialize_us`, `tokenize_us`):** Exact GGUF chat-template formatting (`chat-build`) and BPE encoding (`fb-tokenize`).
3. **Prefill (`cgen-prefill-us`):** Sequential execution of all `N_prompt` prompt tokens through the trunk plus the single final vocabulary projection at `N_prompt - 1`.
4. **Time to first token (`cgen-ttft-us`):** `prefill_us` plus selection (`op-select-token`) of the first generated token.
5. **Incremental decode (`cgen-decode-us`, `cgen-decode-fwd-us`, `cgen-sample-us`):** `N_gen - 1` incremental `arch-step` calls (committing the previously sampled token and projecting `248,320` logits) plus token selection. Both total decode throughput (`(N_gen - 1) / decode_us`, including sampling) and forward-only decode throughput (`(N_gen - 1) / decode_fwd_us`) are reported.
6. **Memory accounting:** Process maximum resident set size (`ru_maxrss`) and macOS `peak memory footprint` via `/usr/bin/time -l`, alongside exact internal engine byte counters (`q35m-alloc-bytes`, `arch-context-bytes`, `tok-mem-usage`).

## 3. Cold vs. Warm Regimes

Three distinct cache/paging regimes were measured explicitly on `Qwen3.8-27B` (`31,457,991,680` B):

1. **Disk-cold (NVMe SSD demand paging):** First execution before the 31.46 GB GGUF entered the macOS Unified Buffer Cache (`1,681,339` hard page faults, `33.82 s` first token).
2. **Process-cold / OS-warm:** Fresh process when the GGUF is already resident in macOS file cache (`23–73` hard faults, `~1.82M` soft `page reclaims` faulting 16 KiB pages into the process page table, costing `~1.12 s` kernel `sys` time and `2.49–2.85 s` on the first forward pass).
3. **In-process warm:** Subsequent passes after at least one full-model warmup pass has populated process page tables. All steady-state kernel, component, and scaling medians are measured in this warm regime with explicit warmup and `3–5` repetitions per point (`7–25` repetitions for isolated kernels), reporting all raw samples, medians, min/max, and IQR.

## 4. Standardized Reproducible Workloads

- **W1 (Single-token step):** Token ID `760` at `pos = 0`, measuring `q35m-core` (trunk only), `q35m-logits` (`248,320` vocab projection), and `sample-greedy` (`top1 = 2614`).
- **W2 (Short chat prompt + greedy generation):** Exact 13-token `"Hi"` prompt formatted by the model's GGUF template with `thinking = off`:
  - Token IDs: `248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271`
  - `max_new = 16`, greedy (`temperature = 0`).
  - `Qwen3.8-27B` emits 10 tokens (`9419, 0, 2500, 628, 353, 1438, 488, 3242, 30, 248046` = `"Hello! How can I help you today?"` + `<|im_end|>`, 9 decode forward steps).
  - `Qwen3.5-0.8B` emits 12 tokens (`9419, 0, 2500, 628, 353, 1438, 488, 3242, 30, 25677, 232, 248046` = `"Hello! How can I help you today? 😊"` + `<|im_end|>`, 11 decode forward steps).
- **W3 (Moderate technical prompt + greedy generation):** 55-token serialized chat prompt (`system = "Keep answers brief and factual."`, `user = "Explain in three short bullet points why unified memory bandwidth governs autoregressive large language model token generation on CPU, and distinguish prefill from single-token decode."`, `thinking = off`), `max_new = 8` (7 decode forward steps).
- **W4 (Context capacities and KV depth):** `cap = 128`, `cap = 2048` (CLI default), and `cap = 4096` (`CGEN-MAX-CONTEXT`), plus isolated `op-attn-cached` latency at `n_valid = 1, 64, 512, 2048, 4096`.
- **W5 (Multi-turn conversation replay):** 5-turn stateful Q&A session (`cap = 256`) and the exact 2-turn `009I.3` `"COBALT"` interactive `cli.fs` session (`cap = 128`).

## 5. Reproducible Commands

```sh
# 1. Verify model SHA-256 digests
shasum -a 256 \
  /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf

# 2. Build native ARM64 libraries and pinned llama.cpp reference tools (into ignored build/)
sh bench/build-all.sh

# 3. Interactive CLI in recommended 27B configuration (gforth-fast + 10 workers)
printf '/context 128\n/workers 10\n/load-experimental-27b /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf\n/system Keep answers brief.\n/thinking off\n/temperature 0\n/max-tokens 12\n/stats on\nRemember the codeword COBALT. Reply only OK.\nWhat was the codeword? Reply with just the word.\n/quit\n' | \
  env -u FORTHBRAIN_PORTABLE_CORE FORTHBRAIN_LIBDIR="$PWD/build" \
  XDG_CACHE_HOME="$PWD/build/gforth-cache-009" /usr/bin/time -l gforth-fast cli.fs

# 4. Focused Experiment 009I.4A regression suite
python3 -m unittest -v tests.test_performance_009i4a
```

The [archived sources](tools/) are the original workbench files. For a replay,
copy them into `build/009i4a/` in a separate checkout so their relative Forth
includes resolve. The [original captures](evidence/) include the benchmark
stdout, `/usr/bin/time -l` counters, the starting checksum manifest, and the
discovery-log snapshot. The JSON collector reads these captures from `build/009i4a/`
and writes its results into the experiment directory in that checkout. To regenerate
on the recorded implementation, check out `972f334` and build the pinned reference
libraries first; the collector records the checkout, toolchain, and library hashes.
