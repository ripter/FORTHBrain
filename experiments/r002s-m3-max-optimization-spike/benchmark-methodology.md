# Benchmark Methodology — R002.S

## 1. Discipline (inherited from 009I.4A, still applied)

- Hardware: Apple M3 Max 128 GB; CPU-only execution; no GPU, no local LLM
  servers or competing benchmarks during timed passes; transient Spotlight
  indexing excluded (load average checked).
- Sequential execution: one timed process at a time.
- Cold vs warm regimes: fresh-process mmap page faults vs in-process warm.
  Steady-state kernels measured warm with explicit warmup.
- Units: GB/s are decimal (10^9 B/s) to match datasheet conventions.

## 2. Stability-first rule (from this spike)

Every timed measurement is preceded by the native-stability gates
(native-stability-assessment.md):
- minimal-config pool regressions (6/6),
- wide-config 27B 10w-vs-1w byte-identity (3×),
- wide-config full-stack sequence-identity probe (5×) across worker counts.
Any SIGILL/abort/identity failure invalidates the measurement; failed
measurements are recorded, never discarded.

## 3. Workloads and configurations

- **27B:** Qwen3.8-27B-UD-Q8_K_XL.gguf, 10 workers, batch 8, reuse on,
  cap 128, precision profile; W2 Hi prompt (13 tokens, greedy).
- **0.8B:** Qwen3.5-0.8B-UD-Q8_K_XL.gguf, 8 workers, batch 8, reuse on,
  cap 320, precision profile.
- Phase separation: open / tokenize / prefill / decode / sample counters
  (fb-last-prefill-us, fb-last-decode-us).
- Memory: peak RSS via /usr/bin/time -l; engine byte counters for scratch.

## 4. Tools used in this spike (see evidence/)

| Tool | Purpose | Evidence |
|---|---|---|
| build/r002s-stability-probe.fs | wide-config identity across worker counts | stability-probe.log |
| build/r002s/insn_probe.c | user-space ISA capability execution probe | instruction-probe.log |
| build/r002s/insn_bench.c | instruction throughput medians (7 reps) | instruction-bench.log |
| build/r002s/bench-kernels-small.fs | real 0.8B tensor GEMV bandwidth + elementwise ns | kernel-bench-small.log |
| build/r002s/bench-27b-decode.fs | 27B prefill/decode (3 passes) | 27b-decode.log |
| build/r002s/bench-08b-decode.fs | 0.8B prefill/decode (3 passes) | 08b-decode.log |
| forthbrain-ops-info | active operation binding verification | active-ops.log |

Existing reusable infrastructure (not rebuilt):
- `experiments/009i4a-performance-characterization/tools/` — dram-bw-ref.c
  (2 GiB NEON streaming probe, 1..16 threads), bench-workloads.fs,
  profile-complete.fs, bench-isolated-scaling.fs, bench-009h1.fs.
- `experiments/009i4d-batched-prefill/tools/bench-kernels-009i4d.fs` —
  real-tensor batched GEMM vs sequential GEMV sweep (B=1..16).
- `bench/*.py` collectors and `bench/build-all.sh`.

## 5. Statistical treatment

- Isolated kernels: median of ≥3 (this spike) to ≥7 (archived) reps;
  report min/max where available.
- Complete-model: 3 passes, report spread.
- Instruction benches: median of 7.
- Variability drivers: macOS desktop services (~0.2–0.3 cores), 12-worker
  occupancy when all P-cores busy.

## 6. Known limitations

- The archived 009I.4A complete-model profile was taken at commit 07a838c;
  R002.S verified binding identity and fresh decode/prefill at the current
  HEAD, so those shares are treated as applicable with the caveat that they
  are historical measurements (not re-profiled in full).
- Elementwise op timings at n=17408 are cache-resident; they bound the
  per-op cost but not memory-bound elementwise work.
- Instruction benches are single-thread register-held loops; multi-core
  frequency is lower than peak.
