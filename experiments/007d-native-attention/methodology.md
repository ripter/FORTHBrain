# Experiment 007D — Validation & Benchmarking Methodology

## 1. Evidence-Driven Candidate Progression

1. **Fresh Baseline Reproduction**: reproduced Experiment 007C's portable cached attention across `ctx = 1, 8, 32, 64, 128, 256, 512, 1023`, separating `dot`, `softmax`, `vsum`, and fixed non-attention compute.
2. **Candidate A (`dotnative`)**: composed Experiment 001's existing `dot-forth-native` with zero new assembly to isolate how much per-position libcc dispatch and portable `vsum` cost.
3. **Candidate B (`neon-stages`)**: Forth-authored AOT ARM64 NEON stage kernels keeping `Q[0..63]` (scoring) and `out[0..63]` (V-accumulation) hot in `v16..v31` across all `n_valid` positions, eliminating all per-position Forth loop and libcc dispatch overhead (`9` calls/layer regardless of `ctx`).
4. **Candidate C (`neon-gqa3`)**: Forth-authored AOT ARM64 NEON shared 3:1 GQA kernels loading each `K[s]`/`V[s]` once per 3 query heads, directly tested against Candidate B across `ctx = 1..1024`.
5. **Softmax Reprofiling Gate (Section 11)**: after measuring Candidates B and C, exact binary64 Forth `softmax-f32` accounted for `0.9%–3.6%` at `ctx = 8..37`, `10.1%` at `ctx = 128`, and `23.4%–30.3%` (`1.46–2.98 ms`) at `ctx = 512..1023`. Rather than introducing an uncharacterized approximate polynomial `exp`, exact binary64 `softmax-f32` was retained and its long-context share documented clearly.

## 2. Independent Correctness & Regression Protocol

- **Stage & Full Attention Oracle (`tests/test_attn_007d.py`)**: independent binary64 Python reference (`ref_cached_attn_fp64`) validating `QK^T` scores, softmax probabilities, V-accumulation, and full outputs across 14 synthetic edge cases (`ctx = 1..512`, odd/even, identical keys, zeros, cancellation, extreme `±500`, `hd = 48` & `37` fallback) + real `blk.0` & `blk.15` cached K/V at `+4` byte unaligned offsets, 64-byte sentinels, and input immutability, alongside independent C NEON (`reference/attn-cached-007d.c`, `-O3 -mcpu=native -ffp-contract=fast`).
- **Complete-Model & Generation Regression**: compares Candidate B & C against Experiment 007C portable cached, uncached FORTHBrain, Python oracle, and pinned `llama.cpp` (`fe14cad5`, CPU-only, FP32 KV, `flash_attn = DISABLED`) across `seq = 1..128` and all 3 Experiment 007B/007C greedy generation prompts + continuation + fixed-seed sampling + head-0 ablation & restoration.

## 3. Benchmarking & Throughput Accounting

- `15` independent samples per final configuration (`5` samples only for slow portable/Cand-A `ctx >= 256` baselines where each step takes `30–123 ms`), uninstrumented during timing (`kv-prof-on = 0`), separate profiling pass (`profiling-results.csv`).
- Every timed C/Forth microkernel buffer validated independently (`benchmark-buffer-validation.json`).
- Logical KV data throughput reported explicitly as `1536 * ctx / latency_s` (`2 × 3 × 64 × 4 = 1,536` logical K+V bytes per position per layer), clearly distinguished from physical DRAM traffic.
- All earlier experiment archives (`001`–`007C`) verified SHA256-unchanged (`environment.json`).
