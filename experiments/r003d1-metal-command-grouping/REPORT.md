# R003.D.1 — Metal Command Grouping and Synchronization Optimization

Assignment: R003.D.1
Branch: `feature/metal-command-grouping`
Starting commit (`main` after H002): `3964627ca2c68314f84b96c3b91385547d65f13b`
Model: `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (24 layers, 320 tensors, 93 Q8_0 tensors)
Status: COMPLETE — VALIDATED

## Summary

R003.D.1 reduces CPU/GPU synchronization overhead in the experimental Forth-controlled
hybrid Metal backend **without changing numerical arithmetic** (`q8_0_projection_fused2`
is unchanged; `kernels.metal` is byte-identical to R003.B/C). Forth explicitly controls:

1. **Multi-dispatch command grouping** of independent Q8_0 projections sharing an
   input activation vector (3 full-attention Q/K/V triples + 19 FFN up/gate pairs),
   with 256-byte-aligned output slices and deduplicated input uploads.
2. **Asynchronous CPU/GPU overlap** for independent Q8_0 projections followed by
   substantial CPU F16 work (18 GDN `attn_qkv` + 3 full-attention `attn_v`),
   committing immediately without blocking and waiting only at the true CPU
   consumption boundary.
3. **Diagnostic reference mode** (`sync`) preserved via `FORTHBRAIN_METAL_MODE=sync`
   and `metal-use-sync`.

Result on `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (3 rotated repetitions, `MAX_NEW=16`,
warm run 1 medians independently recalculated from raw logs):

- **Command buffers / commits / blocking waits / input uploads:** **-26.88%**
  per forward pass (**93 → 68**; **-800** on `short17`, **-1,750** on `medium55`).
- **`short17` (17 tok prompt + 16 gen):** prompt **40.85 vs 32.44 tok/s (1.259×)**,
  committed decode **32.89 vs 26.46 tok/s (1.243×)**, total **872.46 vs 1,090.96 ms
  (1.250×, -218.50 ms)**.
- **`medium55` (55 tok prompt + 16 gen):** prompt **41.45 vs 32.32 tok/s (1.282×)**,
  committed decode **32.98 vs 26.31 tok/s (1.254×)**, total **1,781.67 vs 2,277.18 ms
  (1.278×, -495.51 ms)**.
- **Numerical acceptance:** **byte-identical complete logits (`max_abs_diff = 0.0`,
  0/248,320 mismatches)** across prefill + 4 committed decode steps between
  `metal-sync`, `metal-grouped`, and fresh `native` CPU.

CPU remains the default backend; Metal remains explicitly opt-in and experimental.

## Dependency Inventory (Per Forward Pass)

Generated programmatically by [`tools/analyze_dependencies.py`](tools/analyze_dependencies.py)
and archived at [`evidence/dependency-inventory.json`](evidence/dependency-inventory.json):

| Category | Count / fwd | Layers | GPU Dispatches | Cmd Buffers / Syncs | Scheduling |
|---|---:|---|---:|---:|---|
| Full-attn `attn_q/k/v` (all Q8_0) | 3 groups | `blk.7, 11, 19` | 9 | 3 | Multi-dispatch (3 ops/cmd, shared `xnorm`) |
| FFN `ffn_up/gate` (both Q8_0) | 19 groups | `blk.0, 4..14, 16..22` | 38 | 19 | Multi-dispatch (2 ops/cmd, shared `post`) |
| GDN `attn_qkv` (Q8_0) + CPU F16 | 18 groups | 18 GDN layers | 18 | 18 | Async commit; CPU runs `attn_gate`, `ssm_beta`, `ssm_alpha`, `sigmoid`, `gate` before wait |
| Full-attn `attn_v` (Q8_0) + CPU F16 | 3 groups | `blk.3, 15, 23` | 3 | 3 | Async commit; CPU runs `attn_q`, split, Q norm, `attn_k`, K norm, RoPE before wait |
| Sync barriers (`attn_output`, `ffn_down`) | 25 singles | 6 `attn_output` + 19 `ffn_down` | 25 | 25 | Immediate CPU residual/norm consumer |
| **Total per forward pass** | **68 cmds** | **24 layers** | **93** | **68** (was **93**) | **-25 syncs (-26.88%)** |

Over the archived 17-token prompt + 1 committed decode (18 forward passes):
1,674 mathematical projections = 1,674 GPU dispatches, **1,674 → 1,224** command
buffers / commits / blocking waits / input uploads (**-450 syncs**, **396 multi-dispatch
grouped**, **378 async CPU-overlapped**).

## Whole-Model Performance Comparison

Raw logs: `evidence/bench-*.log`. Independent recalculation: [`tools/recalc_summary.py`](tools/recalc_summary.py)
→ [`evidence/performance-summary.json`](evidence/performance-summary.json).

Host: Apple M3 Max, 128 GiB unified memory, sequential alternating invocations (3
rotated repetitions per configuration, 1 warm-up + 1 measured run per process).
Owner-operated services (`llama-server` on port 8081, `acestep` on port 7860) were
untouched; before/after snapshots archived in `evidence/host-resources-*.txt`.
Peak RSS is macOS `/usr/bin/time -l` **whole-process maximum resident set size**,
including all mappings and both runs. GPU execution overlaps wait (and CPU work
between commit and wait) and must **not** be added to wait/command overhead.

### `short17` (17 prompt tokens + 16 generated = 32 forward passes)

| Backend | Prompt tok/s | TTFT ms | Committed decode tok/s | Total ms | Peak RSS MiB | Cmd buffers / waits | Overlapped | GPU exec ms | GPU blocking cmd ms | GPU wait ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native-r002` (CPU, batch=8) | 269.82 | 63.96 | 79.57 | 251.78 | 1,188.0 | 0 | 0 | — | — | — |
| `metal-sync` (baseline) | 32.44 | 524.86 | 26.46 | 1,090.96 | 1,557.9 | 2,976 | 0 | 174.6 | 805.8 | 787.9 |
| **`metal-grouped` (R003.D.1)** | **40.85** | **417.00** | **32.89** | **872.46** | **1,557.9** | **2,176** | **672** | **164.8** | **605.0** | **590.2** |

`metal-grouped` vs `metal-sync`: prompt **1.259×**, committed decode **1.243×**,
total **1.250× (-218.50 ms)**, waits **-800 (-197.71 ms)**.

### `medium55` (55 prompt tokens + 16 generated = 70 forward passes)

| Backend | Prompt tok/s | TTFT ms | Committed decode tok/s | Total ms | Peak RSS MiB | Cmd buffers / waits | Overlapped | GPU exec ms | GPU blocking cmd ms | GPU wait ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native-r002` (CPU, batch=8) | 292.81 | 188.74 | 75.61 | 386.16 | 1,189.4 | 0 | 0 | — | — | — |
| `metal-sync` (baseline) | 32.32 | 1,702.71 | 26.31 | 2,277.18 | 1,558.8 | 6,510 | 0 | 383.0 | 1,748.2 | 1,707.8 |
| **`metal-grouped` (R003.D.1)** | **41.45** | **1,327.68** | **32.98** | **1,781.67** | **1,559.0** | **4,760** | **1,470** | **361.8** | **1,292.9** | **1,260.2** |

`metal-grouped` vs `metal-sync`: prompt **1.282×**, committed decode **1.254×**,
total **1.278× (-495.51 ms)**, waits **-1,750 (-447.54 ms)**.

Note: `native-r002` (8-worker ARM64 CPU with batch-8 prefill) remains faster than
sequential-prefill Metal (1.28× improvement narrows the gap from 8.4–9.1× to
6.6–7.1× on prefill and from 2.9–3.0× to 2.3–2.4× on decode).

## Numerical Validation

Evidence: [`evidence/numerical-validation.json`](evidence/numerical-validation.json)
(reproduce via `python3 experiments/r003d1-metal-command-grouping/tools/verify_numerical.py`).

- Full float32 logits (`248,320 × 4 = 993,280` bytes/step) across **prefill + 4 committed
  decode steps** (`step_0..step_4`):
  - `metal-sync` vs `metal-grouped`: **5/5 byte-identical (`max_abs_diff = 0.0`)**.
  - `metal-grouped` vs `native` CPU: **5/5 byte-identical (`max_abs_diff = 0.0`)**.
- 8-token greedy stream: `[16, 13, 13540, 321, 21966, 599, 2086, 10993]` (all 3 match).
- 8-token seeded stream: `[15, 13, 271, 30576, 321, 21966, 599, 2086]` (all 3 match).

No numerical gates were weakened. Experimental GPU arithmetic remains marked
`TIER-EXPERIMENTAL` and is **not** registered as strict-parity.

## Focused Regression, Fault-Handling & Server Validation

- **Group bridge & faults (`group-bridge-test.fs`):** 7/7 PASS (2-op & 3-op grouped
  byte-identical to sync `metal-dispatch`, invalid geometry, empty commit,
  abandon-while-OPEN, abort-while-COMMITTED, null release, and all 6 fault injections:
  `group_command`, `group_encoder`, `group_encode`, `group_commit`, `group_wait`,
  `group_gpu_error`).
- **Focused suite (`tools/run_focused_tests.py`):** **32/32 PASS** ([`evidence/focused-tests.json`](evidence/focused-tests.json)):
  - Full-model lifecycle (`group-failure-test.fs`): OPEN abort, COMMITTED abort,
    **mid-forward CPU exception after async GPU commit** (`op-matvec-f16` throws on
    `attn_gate` after `attn_qkv` commits; GPU drained, `q35r-valid? = 0`, 0 leaks),
    model unload (`fb-close`) with pending committed group, backend switching
    (`grouped` ↔ `sync` ↔ `native` ↔ `portable` cleanly resets hooks to `noop`).
  - All 7 forward faults + all 5 init faults (`device`, `queue`, `library`, `pipeline`,
    `buffer`), verifying 0 leaked buffers, 0 leaked groups, balanced stacks.
  - CPU-only startup without `libforthbrain_metal.dylib` (`native` and `portable`).
  - Repeated greedy & seeded generation + reload with exact counter verification.
  - `tests/contract-signature-009i5a5.fs`, `tests/test_qwen_generation_009g3.py`,
    `tests/test_009i5a_acceptance.py`, `tests/test_cli_010a1.py`.
  - Interactive `chat.fs` smoke in both `grouped` and `sync` modes.
- **OpenAI-compatible server (`tools/run_server_test.py`):** PASS for both `grouped`
  and `sync` ([`evidence/server-validation.json`](evidence/server-validation.json),
  `evidence/server-metal-{grouped,sync}.log`): `/health`, `/v1/models`, repeated greedy
  and seeded `/v1/chat/completions`, SSE streaming with usage, client cancellation &
  recovery, verified server log counters (`gpu_cmd_buffers=1496` vs `gpu_dispatches=2046`
  per 22-forward request in `grouped` mode), and clean SIGTERM shutdown.

## Reproduce

```bash
cd ~/dev/FORTHBrain-public
make metal-build
make metal-chat                       # grouped mode (default)
make metal-chat METAL_MODE=sync       # original synchronous reference
make metal-compare                    # quick sync vs grouped vs native comparison
make -C experiments/r003d1-metal-command-grouping group-bridge-test
python3 experiments/r003d1-metal-command-grouping/tools/verify_numerical.py
python3 experiments/r003d1-metal-command-grouping/tools/run_focused_tests.py
python3 experiments/r003d1-metal-command-grouping/tools/run_server_test.py
python3 experiments/r003d1-metal-command-grouping/tools/run_model_benchmarks.py
python3 experiments/r003d1-metal-command-grouping/tools/recalc_summary.py
```

## Archive Integrity

Verified by [`evidence/archive-integrity.json`](evidence/archive-integrity.json)
against `c6605c7` (`v0.1.0-alpha.2`), `326055f` (`research/metal-r003`), and
`3964627` (H002): zero missing or mismatched files.

## Known Limitations & Remaining Bottlenecks

- Still sequential effective prefill batch = 1 (effective batched Metal prefill is
  the largest remaining prefill lever).
- Incremental state reuse remains disabled in Metal mode.
- Qwen3.5-0.8B only; only Q8_0 projections are offloaded to GPU (remaining F16
  projections run on CPU, creating the 25 sync barriers per forward pass).
- Even with command grouping, 68 blocking waits per forward pass remain (~590 ms
  wait on `short17`, ~1,260 ms wait on `medium55`) because each `attn_output` and
  `ffn_down` feeds directly into CPU residual/RMSNorm. Moving RMSNorm/residual/SwiGLU
  or batching prefill across tokens are the natural next milestones.
- Weight buffers remain a persistent second copy (~374 MB extra RSS vs CPU).
