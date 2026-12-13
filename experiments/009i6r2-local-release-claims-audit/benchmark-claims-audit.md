# 009I.6.R2 — Benchmark Claims Audit

**Reviewer:** Qwen4-35B-A3B (local), runtime-verified. **Date:** 2026-12-13.
**Scope:** the headline matched llama.cpp claim, historical 73 %/46 % claim, the
discredited 009I.5C figures, and the ≈4.7× historical progression figure.

**Method note.** No benchmark was executed by this review. The review host runs an
owner-operated GPU-offloaded `llama-server` (Qwen4-35B-A3B, PID 68188, ~49 GB RSS,
`-ngl 999`) which this audit session itself uses; per the assignment constraints I did
not load a second large model or run FORTHBrain-vs-llama.cpp timings alongside it. All
performance conclusions below come from: (a) recomputing arithmetic from the archived raw
logs, (b) reading the driver sources that produced them, (c) checking host-state
snapshots, and (d) reviewing the prior independent reproduction (009I.6.R). This is an
evidence audit, not an independent re-measurement — stated again in REPORT.md §3.

## 1. The headline matched comparison (009I.6.R, 2026-12-13)

### 1.1 What was measured

| Item | Value | Verified by this review |
|---|---|---|
| Model | `Qwen3.8-27B-UD-Q8_K_XL.gguf`, 31,457,991,680 B, SHA-256 `af36ecb6…0377` | Digest recorded identically in README, 009I.4A, 009I.4D, 009I.6, 009I.6.R; MiniMax recomputed it during 009I.6.R. I did not re-hash 31 GB (host load); the chain of independent recomputations is strong. |
| Hardware | Apple M3 Max (Mac15,9), 16 cores (12P+4E), 128 GiB, macOS 27.2.1 | Host snapshots archived; `sysctl` topology matches 12P+4E. |
| llama.cpp | commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (2026-11-13), `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF -DBUILD_SHARED_LIBS=ON`, `n_gpu_layers=0`, flash-attn disabled, F32 KV, `n_batch=n_ubatch=n_ctx=256` | Full hash recovered and confirmed as a real commit in the host's `~/dev/llama.cpp` checkout; library SHA-256s (`libggml_cpu` `7a2ea1e1…`, `libllama` `f6866eb6…`) recorded in 009I.4A and recomputed by MiniMax. Host checkout is at `c0bdc415…` (2026-12-07) — the pinned build is ~3.5 weeks older. |
| FORTHBrain | `b986f56`, nw=10, B=8, cap=4096, greedy, 8 generated tokens | Probe source inspected (`probes/009i6r-qwen27b-qualification.fs`). |
| Prompt | W3: 55 raw token IDs | **I compared all 55 IDs** between `llama-bench-all.c` and the Forth probe: identical sequences. |
| Threads | 10 for both engines | Driver sources. |

### 1.2 Arithmetic recomputation (from raw logs)

llama.cpp repack=on (default), W3, n=2:

- prefill: 6,710,527 µs and 6,692,496 µs → median 6,701.5 ms → 55/6.7015 = **8.21 tok/s** ✓
- decode: 2,832,347 / 2,787,584 µs → median 2,810.0 ms; 7 forwards → 7/2.810 = **2.49 tok/s** ✓
- sampling reported separately (2,120/2,139 µs), excluded from decode_fwd ✓
- load 11.18 s; max RSS 55,756,324,864 B = 55.76 GB ✓

llama.cpp repack=off (mmap), W3, n=2:

- prefill median 7,821.9 ms → **7.03 tok/s** ✓; decode median 2,793.8 ms → **2.51 tok/s** ✓
- load 1.14 s; max RSS 31,543,263,232 B = 31.54 GB ✓

FORTHBrain run A (n=3), W3:

- incumbent: prefill median 3,930.9 ms → 13.99 tok/s; decode median 1,872.4 ms → 3.74 tok/s ✓
- `--elem native`: 2,987.2 ms → 18.41; 1,711.5 ms → 4.09 ✓
- `--gemm r002 --elem native`: 2,917.3 ms → 18.85; 1,708.9 ms → 4.10 ✓

FORTHBrain run B (n=5), W3: incumbent 3,955.9 → 13.90; elem 3,102.8 → 17.73;
r002+elem 3,028.6 → 18.16 / 1,729.6 → 4.05 ✓

Ratios: 18.85/8.21 = 2.30× (A), 18.16/8.21 = 2.21× (B); 4.10/2.49 = 1.65× (A),
4.05/2.49 = 1.62× (B). The proposed "2.2–2.3×" and "1.6×" are correct.

All 18 timed FORTHBrain runs in run A and 30 in run B logged `bytes_differ=0` against
the in-process incumbent reference; both llama.cpp modes and all FORTHBrain runs produced
the token IDs `9,256,2972,10327,7428,770,20675,92217`.

### 1.3 Boundary and convention checks

| Dimension | Finding |
|---|---|
| Prompt-processing boundary | FORTHBrain `cgen-prefill-us` (src/generate-cached.fs:309–313) times the `arch-prefill` forward over the prompt (chunked B=8, 7 chunks for 55 tokens) plus logit-valid marking; tokenization/template excluded on both sides because raw token IDs are fed. llama.cpp `prefill_us` times one `llama_decode` of the 55-token batch. Symmetric: both measure the prompt forward pass. |
| Decode boundary | FORTHBrain `cgen-decode-us` (lines 315–318) includes per-token sampling over 248,320 logits; llama.cpp `decode_fwd_us` excludes sampling (reported separately, ~2.1 ms/token). The convention is **conservative for FORTHBrain**; the gap is ≤0.6 % of decode time on both sides, so the 1.6× ratio is not materially affected either way. |
| Forward count | Both use `generated − 1 = 7` forwards for 8 tokens. Consistent. |
| Warm-up | FORTHBrain: one warm-up pass per batch size + 14 parity cases before timed reps (weights faulted in warm). llama.cpp: one single-token warm-up at 8 threads, then W1×3, W2×3, W3×2 per mode. Both measure warm steady state. |
| Model loading | Excluded from both engines' timed paths and reported separately (0.15 s FORTHBrain `fb-open` mmap vs 11.2 s / 1.14 s llama.cpp). The 0.15 s figure is mmap+validation only — weights fault in on first use, so first-token latency is not 0.15 s; the archive says this, public wording must too. |
| Context capacity | FORTHBrain cap=4096 vs llama.cpp n_ctx=256. Irrelevant to the 55+8-token measured path; disclosed. |
| Batch configuration | FORTHBrain B=8 chunked (its measured 27B optimum; 009I.4A worker-scaling data); llama.cpp single 55-token ubatch (its default for this prompt). Each engine's own natural configuration — acceptable, must be stated. |
| Sampling | Greedy/argmax both sides. |
| Timing source | Both wall-clock µs (Gforth `utime` vs `clock_gettime`); FORTHBrain probe also logs `wall_us` per run, consistent with `total_us`. |
| Host state | Run A: memory free 94 %, swap 20.44 MB, load averages 5.73/3.92/3.07 (background/owner services). Run B followed the 55.8 GB repack run: free 91 %, ~7 GB compressor; native configurations 3.8–5.7 % slower, incumbent 0.6 %. Disclosed; conservative range used. The owner GPU server was resident and idle (0.0–0.1 % CPU) throughout; never signalled; port never bound. |
| Repetitions | llama.cpp W3 n=2 per mode (driver-fixed); FORTHBrain n=3 (A) / n=5 (B). Asymmetric but disclosed; llama.cpp spread is small (0.3 %). |

### 1.4 Fairness assessment

**Was llama.cpp disadvantaged?**

1. **Thread count (the main open question).** Both engines were fixed at 10 threads.
   009I.4A's sweep shows llama.cpp 27B decode peaks at **12 threads** (2.71 tok/s) and
   degrades at 16 (1.85, E-core stalls); W3 *prefill* was swept only up to 10 (5.31 →
   6.77 → 8.05 tok/s at 6/8/10) and was **still scaling** at 10. It is therefore
   possible — unmeasured — that llama.cpp's 55-token prefill is faster at 12 threads.
   FORTHBrain's 27B optimum *was* measured at 10 workers (009I.4A: peaks at 10, slightly
   better than 12 because leaving 2 P-cores free avoids preemption stalls), so the fixed
   choice is fair *to* FORTHBrain and *unproven-optimal* for llama.cpp. This does not
   invalidate the claim (it is stated as "the tested llama.cpp configuration"), but the
   public text must not imply llama.cpp was at its best, and 011A should either sweep
   llama.cpp threads for W3 or keep the "at 10 threads for both" qualifier prominent.
2. **Pinned revision age.** fe14cad5 is ~3.5 weeks old relative to the host checkout at
   measurement time. llama.cpp moves fast; a future revision could differ. Disclosed;
   must stay in the public text.
3. **Configuration choices.** `GGML_METAL=OFF`, `GGML_BLAS=OFF`, flash-attn off, F32 KV,
   `n_ctx=256`: all reasonable and necessary for a CPU-only comparison; none is a
   handicap. `use_extra_bufts` (the driver's "repack" switch) on/off both reported —
   good practice.
4. **Batching.** llama.cpp's single 55-token ubatch is its default behavior, not a
   handicap. FORTHBrain's B=8 chunking re-reads weights 7× for 55 tokens; that it still
   wins 2.2–2.3× means its per-pass efficiency is genuinely much higher (consistent with
   BF16/SDOT GEMM vs llama.cpp's Q8_0 CPU path at this shape).

**Was FORTHBrain advantaged?**

1. Decode timing *includes* sampling for FORTHBrain and excludes it for llama.cpp —
   conservative for FORTHBrain. No advantage.
2. Warm-up and parity pre-runs fault FORTHBrain's mmap weights in before timed reps;
   llama.cpp gets W1×3 warm-up first. Symmetric enough.
3. The 0.15 s "load" figure excludes weight fault-in; it is reported as open time, and
   the archive warns first-token latency is not 0.15 s. Public wording must keep that.
4. Run B's 4–5 % native-configuration slowdown from host state was handled honestly
   (conservative range published). No advantage taken.
5. The one genuine asymmetry in FORTHBrain's favor is the **untested llama.cpp thread
   optimum** (above) and the **short-prompt regime** (below).

### 1.5 The 55-token prompt limitation (material)

At 55 tokens the comparison sits in a specific regime:

- FORTHBrain at B=8 is **weight-traffic bound**: ~7 chunk passes × ~31.5 GB ≈ 220 GB in
  2.92 s ≈ 75 GB/s, near the measured M3 Max CPU DRAM read ceiling (~127 GB/s peak,
  ~80 GB/s practical mixed). Its 185-token card prompt confirms the regime persists
  (18.03–18.16 tok/s at 24 chunks ≈ same GB/s).
- llama.cpp repack-on at 55 tokens is **compute bound** (~4.7 GB/s effective weight
  traffic; its Q8_0 batched matmul at 10 threads is near the CPU's Q8_0 compute ceiling).

Consequences that must not be generalized away:

1. **Longer prompts change the balance.** FORTHBrain's prefill cost grows ~linearly in
   chunks (each re-reads all weights) plus superlinear attention; llama.cpp amortizes
   weights over larger ubatches. At some prompt length llama.cpp's gap narrows or
   reverses. The 185-token point shows FORTHBrain holding ~18 tok/s, but **llama.cpp was
   not measured at 185 tokens in this review** (deferred item D2), so the ratio is only
   established at 55 tokens.
2. **Thread-count interaction.** A compute-bound llama.cpp may scale differently with
   threads than the memory-bound FORTHBrain.
3. **Other models/hardware.** On Qwen3.5-0.8B, llama.cpp was ~3.4× *faster* on prefill
   in 009I.4D (H4). The claim is model-specific; universal wording is false.

### 1.6 Verdict on the headline claim

**Defensible as a qualified, dated, single-configuration result** with the B1 wording in
the claims matrix. Not defensible as: "FORTHBrain is 2.2× faster than llama.cpp" (no
qualifiers), any long-context generalization, any other-model generalization, or any
implication that llama.cpp was run at its optimized thread count.

## 2. Historical claims

### 2.1 73 % / 46 % (009I.4D, December 2026)

- Arithmetic verified: 14.05/8.12 = 1.730; 3.67/2.51 = 1.462.
- Conditions: FORTHBrain `fee3357` (009I.4D Milestone D), nw=10, B=8, cap 320; llama.cpp
  fe14cad5, 10 threads, repack on, n_ctx=256; W3 55 tokens; greedy.
- Weaknesses confirmed: llama.cpp W3 medians-only (n=2, raw samples not in the 009I.4D
  JSON); the source report's hardware line is wrong ("14 CPU cores: 10P+4E"; host is
  12P+4E — 009I.4A's environment.json is correct); one short prompt; one thread count.
- Reproduction today: llama.cpp side within 1–2 % (8.21/2.49 vs 8.12/2.51); FORTHBrain
  incumbent side within 0.4–1.9 % (13.99/3.74 vs 14.05/3.67). Historically justified.
- **Recommendation:** supersede with the 009I.6.R figures for the public headline; keep
  the old figures only as an explicitly dated historical row, if at all.

### 2.2 009I.5C load-contaminated figures

Confirmed discredited by 009I.5C.R: `1.471×` complete-prefill gain was measured under
heavy concurrent owner CPU load; clean-host figure is `1.036×`; the 27B `100.0 s → 92.7 s`
figures are invalid as production timings. The arithmetic in the original was correct —
the inputs were contaminated. I confirmed the current public claims do **not** rely on any
009I.5C timing: the matched comparison re-measured both engines on 2026-12-13, and the
009I.6 archive separately excludes its own contaminated logs
(`logs/*contaminated.log`, preserved).

### 2.3 ≈4.7× "from the original sequential implementation"

Not found as a stated claim in any archive. The underlying numbers: 009I.4D W3 at B=1
was 3.99 tok/s (13.778 s); current best is 18.85 tok/s; 18.85/3.99 = 4.72. This is a
**cumulative progression across at least three optimization rounds and two code
versions** (009I.4D batched prefill 3.52×; 009I.5C batched GEMM; 009I.6 elementwise
1.25–1.35×), measured on different days under different host states — not a controlled
matched benchmark. It may be described only as a historical series with each step's own
evidence; it should not be a headline multiplier.

## 3. Reproducibility of the archived benchmark

- Raw logs: `experiments/009i6r-cpu-optimization-closure/logs/llama-pinned-repack{0,1}-009i6r.log`,
  `qwen27b-qualification{,-reps5}-009i6r.log`, host snapshots `host-state-*.txt`. Present and consistent.
- Drivers: `experiments/009i4a-performance-characterization/tools/llama-bench-all.c`
  (inspected) and `probes/009i6r-qwen27b-qualification.fs` (inspected). Reproduction
  commands in `matched-cpu-benchmark.md` §5.
- Gap: the pinned llama.cpp libraries live in gitignored `build/pinned-llama-build/bin`;
  reproducing requires `bench/build-reference-llama.sh` (network + CMake). Acceptable for
  a research archive; 011A should document the fetch step for anyone re-running the
  comparison.
- Minor inconsistency found: `independent-performance-results.json` stores
  `decode_tok_per_s_median` using **8/decode_ms** (e.g. 4.27 for incumbent) while the
  Markdown tables use the llama.cpp-matched **7/decode_ms** convention (3.74). Both are
  disclosed in `qwen27b-qualification.md` §4, but a release-prep agent could grab the
  wrong field. Flagged for 011A.