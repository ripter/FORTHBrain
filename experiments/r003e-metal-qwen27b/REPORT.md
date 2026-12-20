# R003.E — Qwen3.8-27B Metal Inference and Matched Performance Baseline

Assignment: R003.E  
Branch: `feature/metal-qwen27b`  
Starting commit (`main`): `dbad81b71c4662ca360789d6894f6813c6ae7e05`  
Model: `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)  
Hardware: Apple M3 Max (12P+4E, 128 GiB unified memory, Gforth 1.0.2 ARM64)  
Status: **COMPLETE — VALIDATED**

## Summary

R003.E extends FORTHBrain's experimental Forth-controlled hybrid Metal backend (`TIER-METAL-FUSED2-EXP`, qualified `B = 1..16`, kernel `b1`) from `Qwen3.5-0.8B` to **`Qwen3.8-27B`** with:

- **Safe zero-copy `mmap` weight ownership** (`nocopy` default via `newBufferWithBytesNoCopy:`, drained and released strictly before `munmap()` via `brain-before-unmap`), avoiding `+22.934 GiB` of duplicate weight storage vs `copy` mode.
- **Byte-identical full-logit equivalence** across **105/105 complete `248,320`-float (`993,280`-byte) comparisons** (`max_abs_diff = 0.0`, `max_rel_diff = 0.0`, `0` nonfinite, exact greedy & seeded 8-token streams).
- **Qualified incremental state reuse** on 27B, demonstrated in a live 3-turn SSE server conversation and CLI chat.
- **Composable R002 CPU overlay** (`mt-overlay-q8`) so `--backend metal --gemm r002 --elem native` retains Metal Q8_0 while running R002 BF16 GEMM + native NEON elementwise on CPU.
- **Reproducible 3-rep cross-engine baseline** feeding identical verified token-ID sequences to FORTHBrain CPU (`fb-cpu-r002`), FORTHBrain hybrid Metal (`fb-metal-stock-b16`, `fb-metal-r002-b16`), and fully offloaded `llama.cpp` Metal (`1.2.0`, build `13368`, commit `7b923e60a`).

## Operation Coverage & Admission

Detailed inventory: [`MODEL-INVENTORY.md`](MODEL-INVENTORY.md) ([`evidence/model-inventory.json`](evidence/model-inventory.json)).

- **Metal GPU (`448` trunk Q8_0 projections, `24,624,660,480` B = `22.934 GiB`, `90.14%` count / `83.43%` projection bytes):** all even `M`, `K % 32 == 0`, `file_off % 64 == 0`; grouped into **`240` command buffers/syncs per token/batch (`-46.43%`)**.
- **CPU (`49` BF16 projections, `4,891,607,040` B = `4.556 GiB`, plus non-projection ops):** `16× (attn_q, attn_k, attn_v)`, `output.weight` (`248320×5120`), `token_embd.weight` row decode, `ssm_conv1d`, `ssm_delta`, full attention, RMSNorm, RoPE, elementwise, and Q8_0 quantization.
- **Scratch & limits raised for 27B `B=16`:** `MT-MAX-WEIGHTS` `512 → 1024`, `MT-DEFAULT-INPUT-CAP` `256 KiB → 512 KiB`, `MT-DEFAULT-OUTPUT-CAP` `2 MiB → 4 MiB`.
- **CPU remains default;** CPU-only builds and startup succeed without `libforthbrain_metal.dylib`.

## Memory Ownership

Detailed breakdown: [`MEMORY-OWNERSHIP.md`](MEMORY-OWNERSHIP.md) ([`evidence/memory-ownership.json`](evidence/memory-ownership.json)).

- `27b-metal-nocopy` (`ctx=4096, B=16`): `0 B` copied GPU weights, `31,458,000,896 B` mapped no-copy wrapper, `31,463,194,624 B` `MTLDevice.currentAllocatedSize`, `4,887.47 MiB` CPU `ru_maxrss`, `5,043.73 MiB` peak footprint, `252.3 ms` load time, `live_bufs=3`, `MTL_DEBUG_LAYER=1` clean.
- `27b-native` (`ctx=4096, B=8`): `28,360.55 MiB` `ru_maxrss`, `203.38 MiB` peak footprint, `218.0 ms` load time.
- *Important:* macOS `ru_maxrss` does **not** count file-backed `mmap` pages accessed solely via GPU page tables. The real unified-memory saving of `nocopy` is eliminating the **`+22.934 GiB`** duplicate copy that `copy` mode would allocate (~`30.2 GiB` vs ~`53.1 GiB`).

## Numerical Validation & Fault Safety

- **Complete logits ([`evidence/numerical-validation-27b.json`](evidence/numerical-validation-27b.json)):** **105/105 byte-identical (`max_abs=0.0`, `max_rel=0.0`, `nonfinite=0`, `stream_match=True`)** across `cpu_r002`, `metal_sync`, `metal_b1/2/4/8/16/32` (exact 16, partial 17 & 55, `B=32→eff=1`), `metal_r002_b16`, incremental reuse (`repeat`, `samp_change`, `ext_p25`, `edit`, `overflow_recover`), and transitions (`m2n`, `n2m`, `g2s`, `s2g`, `b1↔b4`).
- **Fault safety ([`evidence/failure-validation-27b.json`](evidence/failure-validation-27b.json)):** **8/8 PASS** (direct `brain-close` hook safety, backend switching, `buffer_nocopy` fault, and all 6 group fault phases; `live_bufs=0`, `live_grps=0`).

## Cross-Engine 27B Benchmark Summary

Methodology & provenance: [`BENCHMARK-METHODOLOGY.md`](BENCHMARK-METHODOLOGY.md).  
Raw data: [`evidence/bench-raw.json`](evidence/bench-raw.json), `evidence/bench-*.log`.  
Recalculation: [`tools/recalc_summary.py`](tools/recalc_summary.py) → [`evidence/performance-summary.json`](evidence/performance-summary.json).

All 36 runs (`context=4096`, `greedy`, `max_new=48`, 3 rotated sequential reps, exact shared token-ID arrays, 48/48 generated tokens on every run, 3/3 exact tokenizer match vs `llama-server`):

| Workload | Engine | Load (ms) | Prefill tok/s (median [min–max]) | TTFT (ms) | Decode tok/s (median [min–max]) | Total (ms) | CPU RSS (MiB) | GPU cmds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `w3_short` (55 tok) | `fb-cpu-r002` (CPU `nw=10, B=8`) | 218.4 | 16.78 [15.60–19.06] | 3,279.4 | 3.99 [3.98–4.01] | 15,014.4 | 28,374.3 | 0 |
| `w3_short` (55 tok) | `fb-metal-stock-b16` (Hybrid) | 252.3 | 8.37 [8.36–8.40] | 6,571.5 | 3.64 [3.62–3.65] | 19,483.2 | 4,900.2 | 12,240 |
| `w3_short` (55 tok) | `fb-metal-r002-b16` (Hybrid) | 134.5 | 10.25 [9.37–10.26] | 5,367.5 | 3.86 [3.75–3.86] | 17,540.0 | 4,901.3 | 12,240 |
| `w3_short` (55 tok) | `llamacpp-metal` (Full GPU) | 2,114.8 | 110.38 [87.61–124.17] | 498.3 | 11.00 [9.11–12.11] | 4,781.1 | 31,170.5 | — |
| `card185` (166 tok) | `fb-cpu-r002` (CPU `nw=10, B=8`) | 226.6 | 16.37 [15.67–17.01] | 10,144.3 | 3.95 [3.94–3.97] | 22,043.2 | 28,389.1 | 0 |
| `card185` (166 tok) | `fb-metal-stock-b16` (Hybrid) | 129.4 | 8.44 [8.42–8.44] | 19,665.9 | 3.59 [3.57–3.59] | 32,759.7 | 4,915.4 | 13,920 |
| `card185` (166 tok) | `fb-metal-r002-b16` (Hybrid) | 127.2 | 10.09 [8.28–10.20] | 16,446.9 | 3.77 [3.38–3.79] | 28,896.1 | 4,916.2 | 13,920 |
| `card185` (166 tok) | `llamacpp-metal` (Full GPU) | 2,114.8 | 141.69 [129.30–171.93] | 1,171.6 | 11.07 [9.08–12.14] | 5,426.6 | 31,170.5 | — |
| `long512` (547 tok) | `fb-cpu-r002` (CPU `nw=10, B=8`) | 228.3 | 16.02 [15.85–16.10] | 34,156.2 | 3.78 [3.77–3.79] | 46,568.7 | 28,441.4 | 0 |
| `long512` (547 tok) | `fb-metal-stock-b16` (Hybrid) | 134.7 | 8.08 [8.04–8.12] | 67,721.8 | 3.42 [3.42–3.45] | 81,462.8 | 4,967.2 | 19,680 |
| `long512` (547 tok) | `fb-metal-r002-b16` (Hybrid) | 129.4 | 9.65 [8.92–9.71] | 56,693.2 | 3.63 [3.62–3.65] | 69,585.0 | 4,968.4 | 19,680 |
| `long512` (547 tok) | `llamacpp-metal` (Full GPU) | 2,114.8 | 184.09 [159.87–206.07] | 2,971.4 | 11.02 [9.23–11.67] | 7,246.2 | 31,170.5 | — |

Key ratios (`fb-metal-r002-b16`):
- vs `fb-metal-stock-b16`: **1.20–1.22× faster prefill**, **1.05–1.06× faster decode**.
- vs `fb-cpu-r002`: **0.60–0.62× prefill**, **0.96–0.97× decode** (nearly at parity on decode already!).
- vs full-GPU `llamacpp-metal`: **10.8–19.1× slower prefill**, **2.85–3.04× slower decode**.
- Token agreement: all FORTHBrain configs identical on **48/48 tokens** across all 3 workloads; `llamacpp-metal` matches **48/48** on `w3_short` and `card185`, and first **21/48** on `long512`.

## Interactive Conversation Demo & Bottleneck Profile

- **Live server (`evidence/conversation-demo.json`, `evidence/server-demo.log`):** 3-turn SSE chat on port `18632` with `qwen38-27b --backend metal --workers 10 --batch 16 --context 4096 --thinking off --preserve on --gemm r002 --elem native --log-stats`. Turn 2 reused `51` tokens (`TTFC=3.06 s`), Turn 3 reused `118` tokens (`TTFC=2.56 s`, recalled `"AMBER-7"`), mid-stream cancel recovered cleanly (`ok=True`). Stock command without `--gemm r002 --elem native` verified via `/health` (`evidence/server-stock-health.json`).
- **CLI chat (`evidence/cli-demo.log`):** `make metal-chat METAL_MODEL=qwen38-27b ...` responded `"OK"` cleanly (`decode_rate=3.92/s`).
- **Profiler ([`PROFILE-ANALYSIS.md`](PROFILE-ANALYSIS.md), [`evidence/profile-27b.json`](evidence/profile-27b.json)):**
  1. **Q8_0 Metal kernel BW/compute:** `52.9%` of decode (`185.2 GB/s` effective vs ~`400 GB/s` peak) and `73.0%` of `B=16` prefill (`71.5 ms/tok`, naive scalar loads without SIMD reduction or tiling).
  2. **240 blocking CPU↔GPU waits/token:** `22.0%` (`55.3 ms/tok`) sync bubble in decode.
  3. **Remaining CPU BF16 projections (`attn_q/k/v` + `output.weight`):** `16.6%` of decode (`41.8 ms/tok`), `10.3%` of prefill.
  - *Recommended next optimization:* replace scalar `q8_0_projection_fused2` with a SIMD-group / vectorized Q8_0 GEMV + tiled `B=16` Q8_0 GEMM, then offload the 49 BF16 projections.

## Regressions & Archive Integrity

- **Focused regressions ([`evidence/focused-regressions.json`](evidence/focused-regressions.json)):** **12/12 PASS** (`08b-metal-nocopy`, `08b-metal-copy`, `cpu-native-no-metal`, `cpu-portable-no-metal`, `tests/kernel-contract-009i5a3.fs`, `tests/contract-signature-009i5a5.fs`, `test_009i5a_acceptance`, `test_incremental_conversation_009i4c`, `test_server_reuse_010b3`, `test_server_compat_010c1`, `test_qwen_generation_009g3`, `test_cli_010a1`).
- **Archive integrity ([`evidence/archive-integrity.json`](evidence/archive-integrity.json)):** **3,290/3,290 historical archive files unchanged** vs `dbad81b71c4662ca360789d6894f6813c6ae7e05`.

## Reproduce

```bash
cd ~/dev/FORTHBrain-public
make metal-build
python3 experiments/r003e-metal-qwen27b/tools/inventory_27b.py
python3 experiments/r003e-metal-qwen27b/tools/measure_memory.py
python3 experiments/r003e-metal-qwen27b/tools/verify_numerical_27b.py
python3 experiments/r003e-metal-qwen27b/tools/run_failure_tests_27b.py
python3 experiments/r003e-metal-qwen27b/tools/run_27b_benchmark.py --workloads w3_short,card185,long512 --reps 3 --max-new 48 --context 4096
python3 experiments/r003e-metal-qwen27b/tools/recalc_summary.py
python3 experiments/r003e-metal-qwen27b/tools/run_conversation_demo.py
python3 experiments/r003e-metal-qwen27b/tools/run_profile_27b.py
python3 experiments/r003e-metal-qwen27b/tools/run_focused_regressions.py
python3 experiments/r003e-metal-qwen27b/tools/check_archive_integrity.py
```
