# R003.D.2 — Batched Metal Prefill

Assignment: R003.D.2
Branch: `feature/metal-batched-prefill`
Starting commit (`main`): `2d166f4127e298f6208df64d4c948593a3fa647e`
Model: `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (24 layers, 320 tensors, 93 Q8_0 projections/token)
Status: COMPLETE — VALIDATED

## Summary

R003.D.2 enables genuine model-level **batched prefill (`B = 1..16`)** in FORTHBrain's
experimental Forth-controlled hybrid Metal backend, integrated with R003.D.1 command
grouping and async CPU/GPU overlap. On `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`, `metal-grouped-b16`
improves Metal prompt-processing throughput by **3.97×–4.69×** over `metal-grouped-seq`
(`B = 1`) and cuts command buffers / blocking waits by **46.9%–91.1%**, while keeping
**byte-identical full float32 logits (`max_abs_diff = 0.0`, 0/248,320 mismatches)**
across every tested batch size, partial final batch, and committed decode step.

CPU remains the default backend; Metal remains explicitly opt-in and experimental.
Incremental Metal state reuse remains disabled.

## Root Cause of Effective Batch 1 & Contract Design

The R003.D.1 Metal backend failed the production prefill batch gate
(`q35m-prefill-exec` → `q35m-batch-fallback-reason` → `contract-pair-eligible?`) for
five reasons:

1. Published `TIER-EXPERIMENTAL` (6), which is permanently ineligible and un-qualifiable.
2. Published all-zero capability properties (`batch-cap=0`, `winv=0`, `pool-safe=0`).
3. Never registered `(metal-gemv)` / `(metal-gemm)` with `contract-qualify-kernel`.
4. `q35m-batch-fallback-reason` did not check `arch-prefill-batch-cfg` against `max-b`.
5. Batched block paths (`q35-block-batch-inner`, `q35r-block-batch-inner`) did not invoke
   `op-proj-group-*` command-grouping hooks or abort on error.

Changes preserve all existing CPU contracts and keep `TIER-EXPERIMENTAL` permanently
rejected:

- Added `TIER-METAL-FUSED2-EXP` (7) in `src/kernel-contract.fs`: opt-in experimental
  binary32 Metal Q8_0 fused2-order tier (NOT strict-parity, NOT binary64). Eligible
  **only** while `kernel-contract-profile` equals `TIER-METAL-FUSED2-EXP`; cleared
  automatically on `mt-release-runtime`, `q35m-use-portable`,
  `(forthbrain-bind-native-single)`, and `fb-apply-backend` when leaving Metal.
- Added `GATE-FAIL-MAX-B` (19) and `ARCH-BATCH-FB-OVER-MAX-B` (7, `"batch-over-max"`)
  so requests above `max-b = 16` (e.g., `B = 32`) fall back cleanly to sequential
  `B = 1` with zero GPU GEMM calls.
- Dispatch-time preconditions enforced on every call via `contract-check-dispatch`:
  `m-parity = 1` (even `M`), `min-k = 32`, `k-blk = 1` (`K % 32 == 0`), `max-b = 16`.
- Integrated `op-proj-group-begin`/`commit`/`wait`/`abort` into both
  `q35-block-batch-inner` (`src/qwen35-block.fs`) and `q35r-block-batch-inner`
  (`src/qwen35-recurrent.fs`), keeping recurrent/conv/RoPE/KV/causal-attention strictly
  in causal token order.
- Added `fb-gpu-gemv-calls`, `fb-gpu-gemm-calls`, and `fb-gpu-token-projections`
  observability words and surfaced them in `cli-print-stats` and server `[stats]` logs.
- Objective-C bridge (`metal/bridge.m`) is byte-identical to R003.D.1 (minimal
  platform interoperability only; zero neural or scheduling logic).

## Kernel Selection (`b1` vs `b4`)

Evidence: [`evidence/kernel-b4-vs-b1.log`](evidence/kernel-b4-vs-b1.log)
(`forth/kernel-bench.fs`). A weight-reusing 4-token register-tiled candidate
(`q8_0_projection_fused2_b4`) was implemented and verified bit-identical (`byte_eq=1`)
to `q8_0_projection_fused2` across all 17 tested cases (`M=3584,K=1024`, `M=6144,K=1024`,
`M=1024,K=3584`, `B=1,2,3,4,7,8,16`). On Apple M3 Max it was **consistently slower**
than `b1` (e.g., `M=1024,K=3584,B=16`: `519 µs` vs `225 µs` GPU exec) due to register
pressure and 4× fewer threads at small `M`, while `b1`'s 2D grid `(M, B, 1)` already
shares weights via GPU L2 cache. Default kernel is therefore `b1`; `b4` is retained as
an archived diagnostic option via `FORTHBRAIN_METAL_KERNEL=b4`.

## Numerical Validation

Fixed contract: [`NUMERICAL-CONTRACT.md`](NUMERICAL-CONTRACT.md).
Evidence: [`evidence/numerical-validation.json`](evidence/numerical-validation.json),
[`evidence/test-batch-contract.log`](evidence/test-batch-contract.log).

- **Contract & preconditions (`batch-contract-test.fs`):** PASS — `TIER-EXPERIMENTAL`
  refused by `contract-qualify-kernel`, `contract-profile!`, and
  `contract-pair-eligible?`; `TIER-METAL-FUSED2-EXP` refused without explicit profile;
  odd `M`, `K < 32`, `K % 32 != 0`, and `B = 17` all rejected.
- **Adversarial Q8_0 projections:** 32/32 PASS across 4 patterns (mixed LCG,
  alternating ±127 with negative scales, subnormal/zero/large scales, exact cancellation)
  at `B = 1, 2, 3, 4, 7, 8, 16`, `K = 32, 64, 96, 128, 1024, 3584`: untouched 16-byte
  canaries, exact repeatability, bit-identical `b4 == b1`, finite outputs. Normal modes
  passed both R003.A gates; extreme-magnitude mode 2 (`|ref| = 1.04e10`) measured
  `max_abs = 1024.0` (1 binary32 ULP, `max_rel = 9.83e-8`).
- **Whole-model full logits (`248,320 × 4 = 993,280` bytes/step, prefill + 4 committed
  decode steps):**
  - `short17` (17 tok, partial trailing `B=1`): `sync_b1`, `grouped_b1`, `grouped_b2`,
    `grouped_b4`, `grouped_b8`, `grouped_b16`, `grouped_b32_fb` (`eff=1`,
    `batch_fb=batch-over-max`, `gemm_calls=0`), and `native_r002_b8` are **all 5/5
    byte-identical (`max_abs_diff = 0.0`, 0 nonfinite)**.
  - `exact16` (16 tok, exact full batches): `grouped_b1`, `grouped_b8`, `grouped_b16`,
    `native_r002_b8` — **all 5/5 byte-identical**.
  - `medium55` (55 tok, multiple batches + partial final `B=3` / `B=7`): `grouped_b1`,
    `grouped_b4`, `grouped_b8`, `grouped_b16`, `native_r002_b8` — **all 5/5
    byte-identical**.
- **8-token streams (`short17`):**
  - Greedy: `[16, 13, 13540, 321, 21966, 599, 2086, 10993]` (all configs equal).
  - Seeded: `[15, 13, 271, 30576, 321, 21966, 599, 2086]` (all configs equal).

Qualified batch ceiling: **`B = 1..16`**. Requests above `16` fall back cleanly.

## Whole-Model Performance Comparison

Raw logs: `evidence/bench-*.log` (48 sequential invocations, 3 rotated repetitions,
`R003_CONTEXT=1024`, `FORTHBRAIN_WORKERS=8`, `MAX_NEW=16`, warm run 1 inside each
2-run process). Independent recalculation: [`tools/recalc_summary.py`](tools/recalc_summary.py)
→ [`evidence/performance-summary.json`](evidence/performance-summary.json).
Host snapshots before/after: `evidence/host-resources-{before,after}-bench.txt`
(owner's `llama-server` and `acestep` untouched). Peak RSS is macOS `/usr/bin/time -l`
**whole-process maximum resident set size**; GPU execution time overlaps wait and CPU
work and must **not** be added to wait time. All Metal configs verified
`tok_projections == 93 * (prompt_tokens + 15)` (zero skipped projections), and all 4
configs produced identical 16-token outputs on every prompt.

| Prompt (exact tok) | Backend | Prefill tok/s | vs seq | TTFT ms | Decode tok/s | Total ms | Eff B | Cmds / waits | GEMM calls | GPU exec ms | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short17` (17) | `native-r002` (CPU) | 269.88 | — | 63.92 | 79.73 | 251.38 | 8 | 0 | 0 | — | 1,188.0 |
| `short17` (17) | `metal-grouped-seq` | 40.60 | 1.00× | 419.64 | 33.46 | 867.08 | 1 | 2,176 | 0 | 166.5 | 1,558.2 |
| `short17` (17) | `metal-grouped-b8` | 138.37 | 3.41× | 123.76 | 32.95 | 578.05 | 8 | 1,224 | 186 | 105.0 | 1,558.9 |
| `short17` (17) | **`metal-grouped-b16`** | **161.16** | **3.97×** | **106.48** | **33.40** | **553.56** | **16** | **1,156** | **93** | **101.3** | **1,559.8** |
| `medium55` (55) | `native-r002` (CPU) | 292.94 | — | 188.65 | 77.64 | 380.94 | 8 | 0 | 0 | — | 1,189.3 |
| `medium55` (55) | `metal-grouped-seq` | 40.56 | 1.00× | 1,356.95 | 32.65 | 1,815.53 | 1 | 4,760 | 0 | 362.1 | 1,559.2 |
| `medium55` (55) | `metal-grouped-b8` | 163.42 | 4.03× | 337.51 | 32.46 | 796.69 | 8 | 1,496 | 651 | 152.7 | 1,559.9 |
| `medium55` (55) | **`metal-grouped-b16`** | **190.38** | **4.69×** | **289.80** | **32.21** | **754.66** | **16** | **1,292** | **372** | **146.3** | **1,560.8** |
| `card185` (191) | `native-r002` (CPU) | 266.44 | — | 717.82 | 73.96 | 919.66 | 8 | 0 | 0 | — | 1,192.6 |
| `card185` (191) | `metal-grouped-seq` | 40.45 | 1.00× | 4,722.35 | 32.56 | 5,182.15 | 1 | 14,008 | 0 | 1,066.0 | 1,562.3 |
| `card185` (191) | `metal-grouped-b8` | 159.41 | 3.94× | 1,199.10 | 32.20 | 1,668.96 | 8 | 2,652 | 2,232 | 338.0 | 1,563.1 |
| `card185` (191) | **`metal-grouped-b16`** | **186.01** | **4.60×** | **1,027.76** | **31.84** | **1,496.88** | **16** | **1,836** | **1,116** | **316.0** | **1,563.9** |
| `long512` (538) | `native-r002` (CPU) | 235.33 | — | 2,287.12 | 68.88 | 2,503.42 | 8 | 0 | 0 | — | 1,200.5 |
| `long512` (538) | `metal-grouped-seq` | 39.18 | 1.00× | 13,732.57 | 31.06 | 14,219.03 | 1 | 37,604 | 0 | 2,982.8 | 1,570.6 |
| `long512` (538) | `metal-grouped-b8` | 136.11 | 3.47× | 3,953.52 | 30.81 | 4,439.34 | 8 | 5,644 | 6,324 | 969.5 | 1,571.3 |
| `long512` (538) | **`metal-grouped-b16`** | **165.57** | **4.23×** | **3,250.32** | **30.77** | **3,737.83** | **16** | **3,332** | **3,162** | **775.3** | **1,572.2** |

`metal-grouped-b16` narrows the Metal-vs-CPU prefill gap from **6.0–6.9×** to
**1.42–1.67×** (on `long512`, TTFT dropped from **13.73 s** to **3.25 s** vs CPU's
**2.29 s**). Default `METAL_BATCH` in `Makefile` is set to **16**.

## Focused Test & Server Validation

- **Focused suite (`tools/run_focused_tests.py`):** **32/32 PASS**
  ([`evidence/focused-tests.json`](evidence/focused-tests.json)): batch contract &
  adversarial projections, group bridge + 6 faults, batched lifecycle (mid-batch CPU
  exceptions after async GPU commit in **both** `q35-block-batch` and
  `q35r-block-batch`, recovery, unload/reload, backend switching `metal` ↔ `native` ↔
  `portable` verifying profile and hook cleanup), 7 batched forward faults, 5 init
  faults, CPU-only startup without `libforthbrain_metal.dylib`, repeated greedy/seeded +
  reload, `tests/kernel-contract-009i5a3.fs`, `tests/contract-signature-009i5a5.fs`,
  `tests/test_009i5a_acceptance.py`, `tests/test_qwen_generation_009g3.py`,
  `tests/test_cli_010a1.py`, and interactive `chat.fs` smoke in `grouped` (`B=8`) and
  `sync` (`B=1`) modes.
- **OpenAI/SillyTavern server (`tools/run_server_test.py`):** PASS
  ([`evidence/server-validation.json`](evidence/server-validation.json)): `/health`,
  `/v1/models`, repeated greedy/seeded, SSE streaming with usage, cancel & recovery,
  clean SIGTERM shutdown:
  - `grouped B=8`: `batch=8`, `gpu_gemm=186`, `gpu_gemv=558`, `gpu_tok_proj=2046`,
    `gpu_cmd_buffers=544`, `prefill_ms=283.3` (`60.0 tok/s`).
  - `sync B=1`: `batch=1`, `gpu_gemm=0`, `gpu_gemv=2046`, `gpu_tok_proj=2046`,
    `gpu_cmd_buffers=2046`, `prefill_ms=658.7` (`25.8 tok/s`).

## Archive Integrity

[`evidence/archive-integrity.json`](evidence/archive-integrity.json): **0 modified or
missing files** across all earlier `experiments/` archives relative to `2d166f4`.

## Reproduce

```bash
cd ~/dev/FORTHBrain-public
make metal-build
make metal-chat                                       # grouped, B=16 (default)
make metal-chat METAL_BATCH=8                         # grouped, B=8
make metal-chat METAL_MODE=sync METAL_BATCH=1         # sync reference
make metal-compare                                    # quick benchmark
make -C experiments/r003d2-metal-batched-prefill batch-contract-test
make -C experiments/r003d2-metal-batched-prefill group-bridge-test
python3 experiments/r003d2-metal-batched-prefill/tools/verify_numerical.py
python3 experiments/r003d2-metal-batched-prefill/tools/run_focused_tests.py
python3 experiments/r003d2-metal-batched-prefill/tools/run_server_test.py
python3 experiments/r003d2-metal-batched-prefill/tools/run_model_benchmarks.py
python3 experiments/r003d2-metal-batched-prefill/tools/recalc_summary.py
python3 experiments/r003d2-metal-batched-prefill/tools/check_archive_integrity.py
```

## Known Limitations

- Qwen3.5-0.8B only; Q8_0 projections only (remaining F16 ops run on CPU).
- Single-token decode remains ~31–33 tok/s (68 blocking waits/token); moving
  RMSNorm/residual/SwiGLU or F16 projections onto GPU is the next lever.
- Incremental Metal state reuse remains disabled (full replay each turn).
- Qualified batch ceiling is `B = 16`; larger requests fall back to sequential `B = 1`.
- Persistent GPU weight buffers add ~371 MiB whole-process RSS vs native CPU.
