# FORTHBrain R003.F.4A — Forth-Controlled GPU Execution Graph Foundations

## 1. How to Try the Resulting Implementation

Build the R003.F.4A Metal library and run the chat CLI or tests with GPU execution graph enabled (default `METAL_GRAPH=1`, i.e., `FORTHBRAIN_METAL_GRAPH=1`):

```sh
# Build Metal library (installs build/libforthbrain_metal.dylib)
make metal-build

# Run interactive chat with Q8_0 FFN execution graph ON (default) or OFF
make metal-chat METAL_GRAPH=1
make metal-chat METAL_GRAPH=0

# Or set directly in environment
FORTHBRAIN_METAL_GRAPH=1 gforth-fast experiments/r003f4a-metal-execution-graph/forth/chat.fs
FORTHBRAIN_METAL_GRAPH=0 gforth-fast experiments/r003f4a-metal-execution-graph/forth/chat.fs

# Durable regression test (CPU-only no-Metal startup + 0.8B graph=0 vs graph=1 parity)
python3 -m unittest tests/test_metal_exec_graph_r003f4a.py
```

In Forth, `fb-gpu-graph-mode$` reports `"ffn-chain"` (on), `"off"` (disabled), or `"none"` (Metal inactive). Toggle at runtime via `metal-use-graph-on` / `metal-use-graph-off`; inspect counters via `fb-last-gpu-graph-chains`, `fb-last-gpu-graph-saved-waits`, `fb-last-gpu-graph-barriers`, and `metal-stats`.

## 2. What Now Remains GPU-Resident

A **6-operation Q8_0 FFN chain** executes inside a single per-context command buffer (`gx-ctx`, [`forth/metal-exec-graph.fs`](forth/metal-exec-graph.fs)) with 7 lazily grown GPU-resident arena slots (`~8.36 MiB` at `B=32` on 27B) and **4 explicit `MTLBarrierScopeBuffers` memory barriers** per chain:

```
quantize_f32_q8_0_exact(post_norm)
  → (ffn_up [Q8_0], ffn_gate [Q8_0])
  → silu_mul_f32_exact(gate, up)
  → quantize_f32_q8_0_exact(swiglu)
  → ffn_down [Q8_0]
```

- **Qwen3.8-27B:** **64 / 64** trunk blocks (all FFN weights are Q8_0).
- **Qwen3.5-0.8B:** **19 / 24** trunk blocks (blocks `1, 2, 3, 15, 23` have F16 FFN weights and cleanly fall back to CPU).
- Zero-copy mapped GGUF weights remain Tier 1 immutable shared resources; no persistent copied GPU weight bytes are introduced.
- Normalization (`rmsnorm`), attention (`q/k/v` BF16 `auto` CPU split, RoPE, KV cache, GQA), DeltaNet recurrence + causal `conv1d`, residual adds, output logit sampling, and `q35-ffn-act-hook` fallback boundaries remain CPU-resident in R003.F.4A.

## 3. Actual Reduction in Blocking Synchronization

Every per-token count matched Milestone 1's dependency-inventory prediction to the exact integer:

| Model / Policy | `graph=0` Waits/tok | `graph=1` Waits/tok | Delta / tok | Aux Dispatches | Barriers / tok |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B (`auto`) | 68 | **49** | **−19 (−27.9%)** | +57 (19 × 3) | 76 (19 × 4) |
| Qwen3.8-27B (`auto` / `output`) | 241 | **177** | **−64 (−26.6%)** | +192 (64 × 3) | 256 (64 × 4) |
| Qwen3.8-27B (`strict`, `grp=1`) | 257 | **193** | **−64 (−24.9%)** | +192 (64 × 3) | 256 (64 × 4) |

Corrected non-overlapping `CLOCK_UPTIME_RAW` / `GPUStartTime` profiling on **Qwen3.8-27B `card185`** (`eff_b=32`, [`evidence/profile-baseline-27b.json`](evidence/profile-baseline-27b.json) vs [`evidence/profile-graph-27b.json`](evidence/profile-graph-27b.json)):

- **`decode16_net` (`auto`):** command buffers `3,856 → 2,832` (**−26.6%**), true sync overhead `896.7 → 715.5 ms` (**−181.1 ms, −20.2%**), GPU active `1,420.4 → 1,497.2 ms` (`+76.8 ms` for exact aux kernels), GPU idle gap `1,578.0 → 1,356.3 ms` (**−14.1%**), download traffic `251.1 → 108.5 MB` (**−142.6 MB, −56.8%**), wall `2,998.1 → 2,853.4 ms` (**−4.8%**).
- **`decode16_net` (`strict`):** command buffers `4,112 → 3,088` (**−24.9%**), true sync overhead `931.2 → 708.4 ms` (**−222.8 ms, −23.9%**), GPU active `1,904.0 → 1,981.6 ms` (`+77.5 ms`), download traffic `265.7 → 123.1 MB` (**−142.6 MB, −53.7%**), wall `3,167.2 → 2,956.1 ms` (**−6.7%**).
- **`prefill_prompt` (`auto`, 166t):** command buffers `1,521 → 1,137` (**−384, −25.2%**), true sync `598.5 → 501.1 ms` (**−16.3%**), download traffic `2,566.8 → 1,087.2 MB` (**−1,479.5 MB, −57.6%**), wall `6,597.7 → 6,365.5 ms` (**−3.5%**).

## 4. Actual Before/After Inference Performance

Independently recalculated directly from raw logs via [`tools/recalc_summary.py`](tools/recalc_summary.py) → [`evidence/performance-summary.json`](evidence/performance-summary.json). Rotated sequential quiet-host runs (`ctx=4096`, greedy, `max_new=48` / 47 committed decode steps, `B=32`, 100% token-for-token agreement across all 55 27B runs and 27 0.8B runs).

### Qwen3.8-27B (`nw=10`, median prefill / decode tok/s)

| Prompt | CPU R002 | Metal `auto g=0` | Metal `auto g=1` | `auto` Delta (PF / DC) | Metal `strict g=0` | Metal `strict g=1` | Historical llama.cpp* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `w3_short` (55t, 3 reps) | 16.65 / 4.08 | 25.32 / 5.25 | **26.42 / 5.55** | **+4.3% / +5.7%** | 25.29 / 4.98 | 25.73 / 5.36 | *124.46 / 12.29* |
| `card185` (166t, 3 reps) | 16.77 / 4.03 | 25.22 / 5.04 | **26.14 / 5.42** | **+3.6% / +7.5%** | 24.91 / 4.91 | 25.92 / 5.29 | *170.80 / 12.30* |
| `long512` (547t, 3 reps) | 15.23 / 3.88 | 22.71 / 4.79 | **23.45 / 5.12** | **+3.3% / +6.9%** | 22.63 / 4.65 | 23.33 / 4.96 | *201.84 / 12.27* |
| `long1200` (1,352t, 2 reps) | 14.28 / 3.47 | 17.94 / 4.17 | **18.74 / 4.43** | **+4.5% / +6.2%** | 18.08 / 3.94 | 18.51 / 4.15 | *198.28 / 12.22* |

*(\*Historical R003.F.3B `llama.cpp` Metal figures shown for context only; not new contemporaneous runs in R003.F.4A.)*

### Qwen3.5-0.8B Regression Guard (`nw=8`, 3 reps, median PF / DC tok/s)

| Prompt | CPU R002 | Metal `auto g=0` | Metal `auto g=1` | `auto` Delta (PF / DC) | Cmds (`g=0 → g=1`) |
|---|---:|---:|---:|---:|---:|
| `w3_short` (55t) | 273.29 / 77.56 | 232.85 / 37.02 | **242.78 / 42.57** | **+4.3% / +15.0%** | 3,332 → 2,401 (−27.9%) |
| `card185` (166t) | 263.03 / 76.06 | 224.88 / 36.14 | **232.95 / 41.62** | **+3.6% / +15.2%** | 3,604 → 2,597 (−27.9%) |
| `long512` (547t) | 227.04 / 69.38 | 196.71 / 34.53 | **204.28 / 39.51** | **+3.8% / +14.4%** | 4,420 → 3,185 (−27.9%) |

### Genuine 3-Turn Incremental Continuation on 27B ([`evidence/incremental-27b.json`](evidence/incremental-27b.json))

Using actual generated assistant tokens: `g0 == g1 == fresh_t3` (100% token agreement across all 3 turns). On Turn 3 (`p=209`, `reused=196`, `new=13`), `g1` prefill completed in **`716.5 ms`** vs **`8,360.9 ms`** fresh replay (`11.7×` faster), cutting Turn 3 commands `3,856 → 2,832` (**−26.6%**).

### Whole-Process Peak RSS Scope Disclosure

Observed macOS `/usr/bin/time -l` peak RSS reflects **CPU-faulted mmap pages only** (excluding zero-copy GPU Metal-mapped weight pages): on 27B `card185`, `cpu_r002` = `28,397 MiB`, `metal_auto` = `2,495–2,500 MiB`, `metal_strict` = `255–260 MiB`. Do NOT interpret `metal_strict`'s CPU RSS as total physical unified memory usage.

## 5. Findings About Long-Context Degradation

Full analysis: [`SUSTAINED-PERFORMANCE-INVESTIGATION.md`](SUSTAINED-PERFORMANCE-INVESTIGATION.md) and [`evidence/diagram5-long-context-characterization.png`](evidence/diagram5-long-context-characterization.png).

1. **Zero thermal downclocking** across 80 seconds of continuous `long1200` execution (BF16 `output` Q4/Q1 = `0.974`, `attn_q` = `1.010`, decode GPU flat at `1,491–1,495 ms`, `±0.27%`).
2. **True long-context scaling is CPU KV-attention:** `q35_attn` scales quadratically in prefill (`137 → 1,161 → 4,449 → 23,109 ms`) and linearly in decode (`42 → 124 → 253 → 706 ms` over 16 tok), while DeltaNet decode stays constant (`55–62 ms`).
3. **Cold/idle `qdelay` hysteresis causes transient `>2×` cliffs:** un-warmed `sameproc_cold_w3` dropped to `11.69 t/s` PF vs `25.38 t/s` hot (`qdelay = 3,473` vs `978 ms`, GPU flat `4,180` vs `4,175 ms`); a 30s idle pause added `+401 ms` `qdelay`.
4. **Command-buffer submission frequency matters:** `sync` (`22,256` cmds) vs `grouped` (`12,064` cmds) on `long512` increased `true_sync` `+59%` and lowered decode `4.82 → 3.98 t/s` (`−17.4%`).
5. **R003.F.3B's `2×` bimodality did NOT reproduce on a quiet host** (e.g., R003.F.4A exact 1,352t `long1200`: `auto g=0` `17.94 / 4.17 t/s`, `auto g=1` `18.74 / 4.43 t/s`).
6. **Limitation:** Nonprivileged `ioreg -r -d 1 -c AGXAccelerator` does not expose live GPU MHz or wattage; privileged `powermetrics` was intentionally not invoked per policy.

## 6. Numerical Qualification Results

Full report: [`NUMERICAL-CONTRACT.md`](NUMERICAL-CONTRACT.md). Zero numerical contract relaxation; existing certified BF16 (`TIER-FUSED2`) and Q8_0 (`TIER-METAL-FUSED2-EXP`) kernels are preserved unchanged.

- **Exact auxiliary kernels (`MTL_DEBUG_LAYER=1`):** **0 diffs** across all 8 tests (`SILU edge_cartesian`, `Q8_0 edge_blocks`, `SILU lcg_27b_b32`, `SILU lcg_1m`, `SILU wide_128k`, `Q8_0 lcg_27b_ff_b1/b32`, `Q8_0 lcg_1m`).
- **Whole-model strict parity (`0/248,320` logit diffs, `max_abs=0.0`, `nonfin=0`, `tok_diffs=0`):**
  - **Qwen3.5-0.8B:** **18 / 18 PASS** (`10.95s`) — `B=1..32`, partial batches (`p17_b8`, `p55_b32`), `off`, direct vs native CPU R002, seeded sampling, incremental vs fresh, edited history, bit-exact `swiglu` intermediates (blk 0 & blk 22, `0/3,584` diffs), mode-switch round-trip, context overflow recovery (`ctx=16`), zero leaks on close.
  - **Qwen3.8-27B:** **22 / 22 PASS** (`71.52s`) — same suite plus `strict_b1`, `strict_p17_b8`, `strict_p55_b32`, `vs_cpu_strict_p17_b8`, and `swiglu` intermediates (blk 0 & blk 63, `0/17,408` diffs).
- **Signature contract:** `/q35m-sig` updated `42 → 43` pairs; `tests/contract-signature-009i5a5.fs` → `009I5A5_SIGNATURE_OK`.

## 7. Activation Observation and Intervention Results

Full report: [`ACTIVATION-INTERVENTION.md`](ACTIVATION-INTERVENTION.md), raw data: [`evidence/activation-intervention.json`](evidence/activation-intervention.json).

- **Qwen3.5-0.8B (`blk=5, pos=0`):** `waits = 49 → 50 → 49` (`+1` targeted sync only), `obs_diffs = 0 / 3,584`, `obs_logit_diffs = 0 / 248,320`, intervention (`elem 3 SET 1000.0`) changed `248,320 / 248,320` logits with **`gx_vs_leg = 0`**, legacy `q35-ffn-act-hook` under `graph=1` matched `graph=0` (`0` diffs), clear & resume returned `0` diffs.
- **Qwen3.8-27B (`blk=10, pos=0`):** `waits = 177 → 178 → 177` (`+1` targeted sync only), `obs_diffs = 0 / 17,408`, `obs_logit_diffs = 0 / 248,320`, `gx_vs_leg = 0`, `leg_g1_vs_g0 = 0`, `resume = 0`.

## 8. Recommended Next GPU Operations to Integrate

Full handoff: [`R003F4B-HANDOFF.md`](R003F4B-HANDOFF.md).

1. **`residual_add + rmsnorm_f32_exact`** — eliminates inter-block host boundaries (up to `−128` waits/tok potential on 27B).
2. **`conv1d + DeltaNet` recurrence** — eliminates `96` waits/tok across the 48 linear-attention blocks + `~9.8 ms/tok` CPU decode and `734 ms` prefill (`card185`).
3. **Full attention + KV cache + RoPE** — addresses the sole true long-context scaling bottleneck (`42 → 706 ms` decode, `137 → 23,109 ms` prefill) and eliminates remaining `32` waits/tok.
4. **Command-buffer coalescing** (natural consequence of 1–3) — reduces `qdelay` exposure by `~45×–177×`.
5. **Independent relaxed BF16 precision review** — kept cleanly separate from execution-graph engineering.

---

## Architecture, Deliverables & Closeout Metadata

- **Deliverables (11 reports + 5 SVG/PNG diagrams):**
  `REPORT.md`, `OPERATION-INVENTORY.md`, `EXECUTION-GRAPH-DESIGN.md`, `BUFFER-STATE-OWNERSHIP.md`, `SYNCHRONIZATION-ANALYSIS.md`, `SUSTAINED-PERFORMANCE-INVESTIGATION.md`, `NUMERICAL-CONTRACT.md`, `ACTIVATION-INTERVENTION.md`, `BENCHMARK-METHODOLOGY.md`, `PROFILE-ANALYSIS.md`, `R003F4B-HANDOFF.md`, and `evidence/diagram{1..5}-*.{svg,png}`.
- **Lifecycle & Fault Qualification (`MTL_DEBUG_LAYER=1`):** **9 / 9 PASS** (`normal` + `buffer`, `group_command`, `group_encoder`, `group_encode`, `group_barrier`, `group_commit`, `group_wait`, `group_gpu_error`), zero Metal validation errors, zero leaked buffers/groups, balanced stacks ([`evidence/lifecycle-r003f4a.json`](evidence/lifecycle-r003f4a.json)).
- **Focused Regressions ([`evidence/focused-regressions.json`](evidence/focused-regressions.json)):** **12 / 12 PASS** (`009i4d_batch_ops`, `009i5a3_contract_state`, `009i5a5_contract_sig`, `009i5a5_contract_state`, `009i6_elem_contract`, `009i6_elem_state`, `r003f1_metal_q8_opt`, `r003f2_metal_q8_tiled`, `r003f3b_metal_bf16`, `r003f4a_metal_graph_fs`, `r003f4a_metal_graph_py`, `011a_portable_startup`).
- **Historical Archive Integrity ([`evidence/archive-integrity.json`](evidence/archive-integrity.json)):** **`ok=True`, `changed=0`, `untracked=0`** across all historical experiment archives relative to `62c0cb84538e43c4cec1b92ccfc18d52d389bc32`.
- **Starting `main` commit:** `62c0cb84538e43c4cec1b92ccfc18d52d389bc32`.
- **Branch commits (`feature/metal-execution-graph`):** `935f164` (M0), `0cbe534` (M1), `2187d5e` (M2), `da8695c` (M3), `2a6ba73` (M4–M5), `f1b7408` (M6), `a3057ec` (M7), `6290567` (Q1–Q3 + durable tests), `dce0871` (Phase B benchmarks/profile), plus final Phase D commit & local `--no-ff` merge.
- **Model identities:** `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (primary), `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (regression guard).
- **Duration & expenditure:** Wall time spanned the R003.F.4A session (27B benchmark suite alone: `34m 2s`); API/compute expenditure is not exposed by the runtime environment.
- **Limitations:** `ioreg` lacks live GPU MHz/W counters (no privileged `powermetrics` used); historical `llama.cpp` figures are cited from R003.F.3B for context only; CPU-resident attention/DeltaNet/norm/RoPE remain out of scope for R003.F.4A.
