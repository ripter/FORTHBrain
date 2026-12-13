# 009I.6.R — Matched CPU-Only Benchmark: FORTHBrain versus pinned llama.cpp (Qwen3.8-27B)

**Model used for this review:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no
Claude/Anthropic model or subagent.

## 1. Verification of the historical comparison (009I.4A / 009I.4D)

The figures quoted in the assignment (llama.cpp prefill 8.12 tok/s, FORTHBrain prefill
14.05 tok/s, llama.cpp generation 2.51 tok/s, FORTHBrain generation 3.67 tok/s) come from
`experiments/009i4d-batched-prefill/REPORT.md` §4.3 and
`complete-model-benchmarks.json` (`pinned_llama_cpp_comparison`). The arithmetic is correct:
14.05 / 8.12 = 1.730 (73 % greater) and 3.67 / 2.51 = 1.462 (46 % greater).

| Item | Established value | How verified here |
|---|---|---|
| Model file | `Qwen3.8-27B-UD-Q8_K_XL.gguf`, 31,457,991,680 bytes | File present with the recorded size (`ls`). SHA-256 recomputed during this review: `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`, identical to the 009I.4A/009I.4D/README records (`logs/qwen27b-model-sha256.txt`). The 0.8B file also matches its recorded digest `167183ae…`. |
| Quantization | 866 tensors: Q8_0 ×453 (26.29 GB), BF16 ×53 (5.14 GB), F32 ×360 (10.7 MB); 65 blocks (64 executed trunk layers + 1 MTP), width 5120, FFN 17408, 24 heads / 4 KV heads, head length 256, full-attention interval 4, GDN inner size 6144 | `experiments/009i5cr-batched-gemm-verification/data/tensor-inventory-27b-summary.json` |
| Model source | Not recorded in the repository ("supplied separately"); the file name indicates an Unsloth-style dynamic Q8_K_XL quantization | README; no upstream URL is documented |
| FORTHBrain commit (historical numbers) | `fee3357ca0063775954ed61b0c6280b2b3edb26f` (2026-12-05, 009I.4D Milestone D) | `git log` for the 009I.4D report |
| llama.cpp commit | `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (2026-11-13) | `git -C ~/dev/llama.cpp log`; the pinned build is present in `build/pinned-llama-build/bin` |
| llama.cpp build | `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF -DBUILD_SHARED_LIBS=ON`; `libggml_cpu` SHA-256 `7a2ea1e1…`, `libllama` SHA-256 `f6866eb6…` | Both digests recomputed on this host and identical to the 009I.4A record |
| Hardware | Apple M3 Max, 16 cores (12 P + 4 E), 128 GiB, macOS 27.2.1 | `sysctl`, `system_profiler`, 009I.4A `environment.json`. The 009I.4D report's "14 CPU cores: 10 Performance + 4 Efficiency" line is wrong. |
| Threads / workers | 10 for both engines | Source of both drivers |
| GPU disabled | llama.cpp `n_gpu_layers = 0`, `GGML_METAL=OFF`, flash-attn disabled, F32 KV; FORTHBrain is CPU-only | `llama-bench-all.c`; `AGENTS.md` |
| Prompt token sequences | W2: 13 tokens; W3: 55 tokens; identical integer sequences in `llama-bench-all.c` and `bench-complete-009i4d.fs` | Extracted and compared programmatically (identical) |
| Batching | FORTHBrain `B = 8` (1, 2, 4, 16 also measured); llama.cpp `n_batch = n_ubatch = n_ctx = 256`, i.e. one 55-token ubatch | Driver sources |
| Context capacity | FORTHBrain `cap = 320`; llama.cpp `n_ctx = 256` | Driver sources |
| Loading and warm-up | FORTHBrain: one warm-up pass per batch size, then 3 timed repetitions; llama.cpp: one single-token warm-up at 8 threads, then W1 ×3, W2 ×3 per mode, W3 ×2 per mode | Driver sources |
| Sampling | Greedy argmax in both | Driver sources |
| Numerical comparison boundary | Generated token IDs only (W3: `9,256,2972,10327,7428,770,20675,92217` for both engines); FORTHBrain B=1 vs B=8 hidden-state and logit SHA-256 identical; no cross-engine logit comparison | 009I.4A/009I.4D JSON; this review's llama.cpp run printed the same IDs |
| Raw measurements and variability | 009I.4A `llama-cpp-comparison.json` stores raw samples (2–3 per configuration, spread 0.02–36 %); 009I.4D `complete-model-benchmarks.json` stores **medians only** for llama.cpp (2 W3 repetitions) and raw samples for FORTHBrain | Read |
| Decode convention | llama.cpp: `forward_calls / decode_fwd_us` with `forward_calls = generated − 1` (sampling excluded); FORTHBrain: `(generated − 1) / decode_us` (sampling included) | Driver sources; 009I.4D tool |

**Assessment of the historical comparison.** It is a valid, dated result for the 009I.4D
FORTHBrain configuration against the pinned llama.cpp build, with these weaknesses: only two
llama.cpp repetitions for W3, medians without raw samples in the 009I.4D JSON, one short
prompt, one thread count, and a hardware description error in the report. It is suitable for
public presentation only as a **historical, qualified** benchmark. It is superseded by §2.

## 2. Updated bounded matched comparison (this review)

### 2.1 Method

* The archived driver `experiments/009i4a-performance-characterization/tools/llama-bench-all.c`
  was rebuilt against the pinned libraries (digests verified) into
  `build/tmp/009i6r/bin/llama-bench-all`.
* llama.cpp runs (sequential, one process at a time):
  `/usr/bin/time -l llama-bench-all <model> 256 <repack 0|1> 1 10`.
* FORTHBrain runs: `probes/009i6r-qwen27b-qualification.fs` at `nw = 10`, `B = 8`,
  `cap = 4096`, greedy, 8 generated tokens, on the identical 55-token W3 sequence.
* Host snapshots before and after every run (`logs/host-state-*.txt`); the owner-operated
  `llama-server` stayed resident and idle and was never signalled.
* No 009I.5C load-contaminated timing is used anywhere in this document.

### 2.2 Results (2026-12-13, same host, same day)

| Engine and configuration | Prefill (ms, median) | Prefill tok/s | Decode (ms, 7 forwards) | Decode tok/s | Max RSS | Load |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp `fe14cad5`, repack **on** (default), 10 threads | 6,701.5 (n=2: 6,710.5 / 6,692.5) | **8.21** | 2,810.0 | **2.49** | 55.76 GB | 11.20 s |
| llama.cpp `fe14cad5`, repack **off** (mmap), 10 threads | 7,821.9 (n=2: 7,831.8 / 7,812.0) | **7.03** | 2,793.8 | **2.51** | 31.54 GB | 1.14 s |
| FORTHBrain `b986f56`, incumbent (default), run A (n=3) | 3,930.9 | **13.99** | 1,872.4 | **3.74** | not captured | 0.15 s |
| FORTHBrain `b986f56`, `--elem native`, run A (n=3) | 2,987.2 | **18.41** | 1,711.5 | **4.09** | not captured | 0.15 s |
| FORTHBrain `b986f56`, `--gemm r002 --elem native`, run A (n=3) | 2,917.3 | **18.85** | 1,708.9 | **4.10** | not captured | 0.15 s |
| FORTHBrain `b986f56`, incumbent, run B (n=5) | 3,955.9 | 13.90 | 1,883.1 | 3.72 | not captured | 0.15 s |
| FORTHBrain `b986f56`, `--elem native`, run B (n=5) | 3,102.8 | 17.73 | 1,731.0 | 4.04 | not captured | 0.15 s |
| FORTHBrain `b986f56`, `--gemm r002 --elem native`, run B (n=5) | 3,028.6 | 18.16 | 1,729.6 | 4.05 | not captured | 0.15 s |
| *Historical* FORTHBrain `fee3357` (009I.4D) | 3,916 | 14.05 | — | 3.67 | 29.77 GB | 0.07 s |
| *Historical* llama.cpp repack on / off (009I.4D) | 6,770 / 7,917 | 8.12 / 6.95 | — | 2.51 / 2.51 | 56.16 / 31.54 GB | 9.25 / 1.18 s |

Run A is the FORTHBrain measurement taken in the same memory state as both llama.cpp runs
(94 % free, 3.9 GB in the compressor). Run B (5 repetitions) followed the 55.8 GB llama.cpp
repack run and ran with 91 % free and about 7 GB in the compressor; its native configurations
are 3.8–5.7 % slower than in run A while the incumbent moved by 0.6 % (see
`qwen27b-qualification.md` §4).

Both llama.cpp runs generated the token IDs `9,256,2972,10327,7428,770,20675,92217`, and all
15 W3 timed runs of FORTHBrain run B generated the same sequence. Every FORTHBrain timed run
was checked for 0-byte complete-logit parity against its own incumbent reference.

### 2.3 Ratios (W3, 10 threads, CPU only)

| Comparison | Prefill | Generation |
|---|---:|---:|
| FORTHBrain `--gemm r002 --elem native` vs llama.cpp default (repack on), run A / run B | **2.30× / 2.21×** | **1.65× / 1.62×** |
| FORTHBrain `--elem native` vs llama.cpp default, run A / run B | 2.24× / 2.16× | 1.64× / 1.62× |
| FORTHBrain incumbent (default) vs llama.cpp default, run A / run B | 1.70× / 1.69× | 1.50× / 1.49× |
| FORTHBrain `--gemm r002 --elem native` vs llama.cpp mmap (repack off), run A / run B | 2.68× / 2.58× | 1.64× / 1.61× |
| Historical 009I.4D FORTHBrain vs llama.cpp default | 1.73× | 1.46× |

The historical llama.cpp numbers reproduce within 1–2 % (8.21 vs 8.12 tok/s prefill; 2.49 vs
2.51 tok/s generation), and the historical FORTHBrain incumbent numbers within 0.4–1.9 %
(13.99–13.90 vs 14.05; 3.74–3.72 vs 3.67). The larger ratios in the updated table come from the
009I.5C and 009I.6 kernel work (`--gemm r002 --elem native`), not from a change in llama.cpp.

## 3. Comparable configuration versus independently optimized configurations

**Held equal (comparable configuration):** GGUF file, 55-token prompt (identical IDs), 10
CPU threads/workers, GPU disabled, greedy sampling, 8 generated tokens, same host and day.

**Different by engine (each engine's own optimized setting):**

| Dimension | FORTHBrain | llama.cpp |
|---|---|---|
| Prompt batching | chunked prefill at `B = 8` (7 chunks for 55 tokens) | one 55-token ubatch (`n_ubatch = 256`) |
| Weight handling | zero-copy mmap, no repacking | default repacking into extra buffers (55.8 GB RSS); mmap-only mode also measured (31.5 GB) |
| KV / state | FP32 KV cache plus Gated DeltaNet recurrent state | F32 KV, flash-attn disabled |
| Initialization | mmap at open, page-in on first use | repack at load (11.2 s) |
| Decode timing | includes greedy sampling over 248,320 logits | forward only; sampling reported separately (about 2.1 ms per token) |

Both the comparable (repack off) and the default (repack on) llama.cpp configurations are
reported, as are FORTHBrain's default and opt-in configurations.

## 4. Suitability for public presentation

* **Updated comparison (§2): suitable as a qualified benchmark.** Recommended public
  wording is C1–C2 in `public-performance-claims.md`. It must name the model file, the
  prompt length, the thread count, the llama.cpp commit and mode, and the FORTHBrain flags,
  and it must state that the result is specific to this model and host.
* **Historical comparison: suitable only as a dated historical result** (H1), with the
  009I.4D medians-only caveat.
* **Not suitable:** any unqualified "faster than llama.cpp" statement (on Qwen3.5-0.8B
  llama.cpp was about 3.4× faster on prefill and 1.2× on generation in 009I.4D), any
  comparison at other thread counts or prompt lengths (not measured here), and any use of
  the 009I.5C load-contaminated timings.

## 5. Reproduction

```sh
# llama.cpp side (pinned libraries must exist in build/pinned-llama-build/bin)
clang -O2 -arch arm64 -Ibuild/pinned-ggml-source/include -Ibuild/pinned-ggml-source/ggml/include \
  experiments/009i4a-performance-characterization/tools/llama-bench-all.c \
  -Lbuild/pinned-llama-build/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,"$PWD/build/pinned-llama-build/bin" -o build/tmp/009i6r/bin/llama-bench-all
/usr/bin/time -l build/tmp/009i6r/bin/llama-bench-all \
  /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf 256 1 1 10   # repack on
/usr/bin/time -l build/tmp/009i6r/bin/llama-bench-all \
  /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf 256 0 1 10   # repack off

# FORTHBrain side
FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/tmp/009i6r/gforth-cache" \
OPENBLAS_NUM_THREADS=1 TERM=xterm-256color FB27B_CAP=4096 FB27B_REPS=5 \
  gforth-fast experiments/009i6r-cpu-optimization-closure/probes/009i6r-qwen27b-qualification.fs
```

## 6. Limitations

1. One host (M3 Max, 128 GiB), one model file, one operating-system build; an idle
   owner-operated GPU inference service was resident.
2. One prompt length (55 tokens) and one thread count (10). Longer prompts change the
   attention share; other thread counts were not re-measured.
3. llama.cpp W3 has two repetitions per mode (driver-fixed); FORTHBrain has 3 (run A) and 5
   (run B).
4. The pinned llama.cpp commit is from 2026-11-13. The host's current checkout
   (`c0bdc415`, 2026-12-07) was not built CPU-only or measured.
5. Decode conventions differ (sampling included for FORTHBrain, excluded for llama.cpp);
   this is conservative for FORTHBrain.
6. FORTHBrain resident memory was not captured in this review (historical 29.77 GB at
   `cap = 256`).
7. The model digest was recomputed in this review and matches the records.
8. The llama.cpp `repack=1` run raised swap usage from 20.44 MB to 26.38 MB and left 91 %
   of memory free; it was run only because the host gate showed ample headroom. The
   FORTHBrain run that followed it (run B) is 4–5 % slower in its native configurations than
   run A, which was taken in the memory state shared with the llama.cpp runs.
