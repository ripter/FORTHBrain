# R003.F.3B — Benchmark Methodology

## 1. Host Environment & Contention Audit

Recorded in `evidence/host-snapshot-m0.txt` (pre-campaign) and per-run snapshots in `evidence/bench-*-raw.json`:

- **Hardware**: Apple M3 Max (12P + 4E CPU cores, 128 GiB unified memory, AC power).
- **OS**: macOS 27.3 (build 26C62).
- **Runtime**: Gforth 1.0.2 ARM64 (`gforth-fast`), Metal `compile_flags = 0` (fast math OFF).
- **Owner-confirmed quiet host**: OrbStack and `llama-server` are **not running** (`orbstack_cpu_pct = 0.0`). Swap usage `713 MB / 2048 MB`, ~96% free memory, loadavg `1.88` at Milestone 0, no thermal or performance warnings.
- **Disclosed unrelated process**: One pre-existing owner `grep` process (PID `13205`, ~100% of 1 CPU core) was left untouched per repository policy and is explicitly noted in all host snapshots.

## 2. Models & Identity

- **Primary target**: `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` bytes, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`, 49 BF16 projections ≈ 4.89 GB).
- **Regression guard**: `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` bytes, SHA-256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`, 0 BF16 projections).
- Both models opened read-only via zero-copy `mmap` (`mapped_bytes=31458000896`, `copied_bytes=0` for 27B).

## 3. Workloads & Accounting

Exact historical raw integer token-ID sequences reused from R003.E (`experiments/r003e-metal-qwen27b/evidence/workloads.json`) and R003.F.2 (`experiments/r003f2-metal-tiled-prefill/evidence/bench-27b-long-raw.json`):

- `w3_short`: 55 prompt tokens.
- `card185`: 166 prompt tokens.
- `long512`: 547 prompt tokens.
- `long1200`: 1,352 prompt tokens.
- Context capacity: `4096`, greedy decoding (`temperature=0`, `top_k=1`), up to `48` generated tokens (`47` committed decode steps).
- Each process performs a 2-token unrelated warmup (`[999, 1000]`) + `fb-reset` before the measured run.
- **Sequential rotated execution**: No overlapping large-model processes; engine order rotates each repetition (`rep 0, 1, 2`).
- **Metrics**:
  - Prefill tok/s = `prompt_n / (prefill_us / 1e6)`
  - Committed decode tok/s = `(gen_n - 1) / (decode_us / 1e6)`
  - `peak_rss_bytes` from `/usr/bin/time -l` explicitly labeled as CPU-faulted pages on mmap (NOT Metal VRAM duplication).
  - `peak_footprint_bytes` from `/usr/bin/time -l` reported alongside `mapped_bytes` and `copied_bytes`.
- **Bandwidth convention (microbenchmarks)**: Logical single-pass weight bandwidth = `(M * K * 2 bytes) / 1e9 / seconds` (excludes repeated DRAM reads across batches and activation traffic). FLOPS convention = `2 * B * M * K / 1e9 / seconds`.

## 4. Genuine Multi-Turn Incremental Workload

`tools/run_incremental_bench.py` runs Turn 1 (`card185`, 166 tokens, 48 generated tokens) and captures the **actual generated assistant token IDs** rather than a hardcoded substitute. Turn 2 appends those exact generated token IDs plus `<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`, enabling true prefix-matching incremental state reuse (`full_replay=0`, `reason=none`, `reused_n == len(turn1_prompt) + len(turn1_gen)`), and verifies exact token equality against a fresh full replay of Turn 2.

## 5. Fresh `llama.cpp` Metal Comparison Methodology

`tools/run_llamacpp_comparison.py` tests `/opt/homebrew/bin/llama-server` (`1.2.0`, build `13368`, commit `7b923e60a`) sequentially with:
- Identical GGUF file and identical raw integer token-ID arrays.
- Flags: `-ngl 999 -c 4096 -np 1 -t 10 -fa on -ctk f16 -ctv f16 --no-warmup -lv 4` (8 threads on 0.8B).
- Records **both** llama-server's internal timings (`prompt_per_second`, `predicted_per_second`) and **matched SSE per-token committed decode** (`(len(tokens) - 1) / (t_last - t_first)`) to align with FORTHBrain's 47-step committed-decode accounting.
- Reports generated-token match counts and first divergence positions honestly without claiming cross-engine bitwise equivalence.

## 6. Independent Verification & Known Caveats

- `tools/recalc_summary.py` independently re-parses every raw `.log` file (using substring prefix matching to handle missing newlines between streamed output and `MEASURED`) to generate `evidence/performance-summary.json`.
- `run_benchmarks.py` initially missed `MEASURED` on two Rep 0 `fb-cpu-r002` runs because generated text lacked a trailing newline before `MEASURED`; the underlying raw logs are intact and complete, and `parse_kv` + `bench-driver.fs` were fixed.
- Historical numbers (011A, R003.E, R003.F.1, R003.F.2, historical `llama.cpp`) are always labeled separately from fresh R003.F.3B measurements.
