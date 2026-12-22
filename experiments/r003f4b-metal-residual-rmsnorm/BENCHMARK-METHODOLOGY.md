# R003.F.4B — Benchmark Methodology

## 1. Hardware & Software Environment

- **Host:** Apple M3 Max, 128 GB unified memory, macOS (arm64).
- **Forth runtime:** Gforth 1.0.2 (`gforth-fast`), libcc cache confined to `build/cache/`, temporary scratch and PID tracking confined to `build/tmp/r003f4b/`.
- **Metal library:** `build/libforthbrain_metal.dylib` compiled with `clang -O2 -Wall -Wextra -Werror`, MSL shaders compiled at runtime with `compile_flags = 0` (fast math OFF).
- **Models (read-only external GGUF):**
  - `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`d=1,024`, `d_ff=3,584`, `24` layers: `18` linear + `6` full, `vocab=248,320`, `8` CPU workers).
  - `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`d=5,120`, `d_ff=17,408`, `64` layers: `48` linear + `16` full, `vocab=248,320`, `10` CPU workers).

## 2. Workloads & Accounting Rules

Identical token IDs preserved from R003.E / R003.F.2 / R003.F.4A:

| Workload | Prompt Tokens | Context Capacity | Prefill Batch | Sampler | `max_new` | Committed Decode Steps |
|---|---:|---:|---:|---|---:|---:|
| `w3_short` | `55` | `4096` | `32` | Greedy | `48` | `47` |
| `card185` | `166` | `4096` | `32` | Greedy | `48` | `47` |
| `long512` | `547` | `4096` | `32` | Greedy | `48` | `47` |
| `long1200` (27B only) | `1,352` | `4096` | `32` | Greedy | `48` | `47` |

- **Committed decode accounting:** The first generated token is emitted at the end of prefill (`ttft_us`), so `max_new = 48` performs `47` committed decode steps (`decode_tps = decode_steps / (decode_us / 1e6)`).
- **Prefill accounting:** `prefill_tps = prompt_n / (prefill_us / 1e6)`.

## 3. Comparators & Rotation Protocol

All runs execute **sequentially** (never overlapping large-model processes) with `tools/bench-pids.py` tracking every child PID under `build/tmp/r003f4b/pids/`. Engine ordering is **rotated across repetitions** (`rot = engines[(r-1)%N:] + engines[:(r-1)%N]`) to cancel thermal or host-drift bias:

- **27B primary workloads (`w3_short`, `card185`, `long512`, `3` rotated reps each):**
  1. `cpu_r002` — Optimized native CPU R002 (`nw=10`, `B=32`).
  2. `metal_auto_g0` — R003.F.3B Metal without execution graph (`bf16=auto`, `graph=0`).
  3. `metal_auto_g1` — R003.F.4A Metal FFN execution graph (`bf16=auto`, `graph=1`).
  4. `metal_auto_g2` — R003.F.4B Metal connected residual/RMSNorm graph (`bf16=auto`, `graph=2`).
  5. `metal_strict_g1` — R003.F.4A Metal FFN graph (`bf16=strict`, `grp=1`, `graph=1`).
  6. `metal_strict_g2` — R003.F.4B Metal connected graph (`bf16=strict`, `grp=1`, `graph=2`).
- **27B extended workload (`long1200`, `2` rotated reps):** `cpu_r002`, `metal_auto_g0`, `metal_auto_g1`, `metal_auto_g2`, `metal_strict_g2`.
- **0.8B workloads (`w3_short`, `card185`, `long512`, `3` rotated reps each):** `cpu_r002`, `metal_auto_g0`, `metal_auto_g1`, `metal_auto_g2`.
- **Warmup & cold-vs-warm:** All standard runs execute a consistent 2-token warmup (`B4B_WARMUP=1`) followed by `fb-reset`. Separate cold (`B4B_WARMUP=0`) vs. warm (`B4B_WARMUP=1`) runs on `card185` (`metal_auto_g2`) are recorded explicitly.
- **Multi-turn incremental continuation:** Genuine 3-turn conversation on 27B (`card185` + actual generated assistant tokens + 12-token follow-up × 2 turns) verifying bit-identical outputs across `g0`, `g1`, `g2`, and fresh replay (`tools/run_incremental_r003f4b.py`).

## 4. Memory Metric Scope & Independent Recalculation

- **Peak RSS (`maximum resident set size` via `/usr/bin/time -l`):** Whole-process CPU-faulted resident set size in MiB. Under zero-copy Metal mmap (`copied_bytes = 0`), GPU-only weight pages read via Metal command queues are **not** charged to CPU RSS, so Metal peak RSS is lower than native CPU R002 RSS even though both map the exact same GGUF weight file. Both `mapped_bytes` (zero-copy mmap weight region) and `arena_bytes` (`gx-ctx` GPU intermediate scratch) are reported separately alongside peak RSS.
- **Independent recalculation:** All summary numbers in `evidence/performance-summary.json` and `REPORT.md` are recalculated directly from raw archived `evidence/bench-*.log` and `evidence/profile-*.log` files by `tools/recalc_summary.py`.
