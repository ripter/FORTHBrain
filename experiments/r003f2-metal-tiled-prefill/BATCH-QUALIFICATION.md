# R003.F.2 — Larger-Batch Qualification (`B = 1..32`)

Evidence: [`evidence/batch32-probe.json`](evidence/batch32-probe.json), [`evidence/b32-qualification.json`](evidence/b32-qualification.json), [`evidence/kernel-bench-summary.json`](evidence/kernel-bench-summary.json), [`evidence/memory-ownership.json`](evidence/memory-ownership.json).

## 1. Decision

**Extend the qualified Metal batch contract from `B = 1..16` to `B = 1..32`.** Do **not** extend to `B = 64` or `B = 128` in R003.F.2.

## 2. Why `B = 32` Was Qualified

Standalone feasibility probe (`batch32-probe.json`) before changing the production constant:

| Model / Workload | `B = 16` Prefill | `B = 32` Prefill | Gain | `gpu_exec` (ms/tok) | GPU Cmd Buffers | CPU Batch Scratch | Byte-Identical |
|---|---:|---:|---:|---:|---:|---:|---|
| `27B card185` (166t) | 13.54 tok/s | **16.25 tok/s** | **`+20.0%`** | `21.59 → 19.71` | `2,640 → 1,440` (`-45.5%`) | `4.96 → 9.91 MB` | `True` |
| `27B long512` (547t) | 13.01 tok/s | **14.45 tok/s** | **`+11.1%`** | `22.78 → 20.78` | `8,400 → 4,320` (`-48.6%`) | `4.96 → 9.91 MB` | `True` |
| `0.8B card185` (166t) | 104.80 tok/s | **117.23 tok/s** | **`+11.9%`** | `1.01 → 0.85` | `748 → 408` (`-45.5%`) | `1.22 → 2.44 MB` | `True` |

Key architectural fit:
- Core `ARCH-MAX-PREFILL-BATCH` in `src/batch-config.fs` is **already `32`**, so **zero changes to `src/`, CLI, or server validation** were required.
- Metal scratch caps in `forth/metal-backend.fs` were raised from `512 KiB / 4 MiB` → **`1 MiB / 8 MiB`** (worst-case `ffn_down` input at `B=32`: `591,872 B`; worst-case grouped `ffn_up + ffn_gate` output at `B=32`: `4,456,448 B`).
- `MTLDevice.currentAllocatedSize` remained identical (`29.307 GiB` for both `B=16` and `B=32`; `copied=0 B`).
- CPU BF16 `r002-gemm-bf16-raw` already safely delegates `B > 8` to incumbent `gemm-bf16-f32-raw` with exact `TIER-FUSED2` parity.
- Recurrent/SSM (`q35r-block-batch-inner`), depthwise conv1d, RoPE, KV cache, and causal full attention execute strictly in causal token order within each chunk.

## 3. Explicit `B = 1..32` Qualification Results (`b32-qualification.json`)

- **`Qwen3.5-0.8B` & `Qwen3.8-27B`:**
  - Complete `248,320`-float logits byte-identical (`B=32 == B=16`) on partial `p17` (`eff=17`), multi-chunk partial `p55` (`32 + 23`, `eff=32`), and `card185` (`5×32 + 6`, `eff=32`).
  - Incremental reuse (`repeat`, `ext_p25`, `B=32 → B=16`, `B=16 → B=32`): all 4 returned `reason=none` with full prefix reuse and byte-identical logits.
  - Over-max rejection: `33 q35m-batch-max-b-ok?` returned `false` with `GATE-FAIL-MAX-B`, and `contract-check-dispatch` threw cleanly on `B=33`.
  - `MTL_DEBUG_LAYER=1` (`direct_close`) and `group_wait` fault injection at `B=32`: PASS (`live_bufs=0`, `live_grps=0`, zero Metal API validation errors).
- Historical `B=1..16` + `B=32` fallback evidence prior to raising `MT-MAX-QUALIFIED-BATCH` is preserved intact in [`evidence/numerical-validation-08b.json`](evidence/numerical-validation-08b.json) and [`evidence/numerical-validation-27b.json`](evidence/numerical-validation-27b.json).

## 4. Why `B = 64` and `B = 128` Are Deferred

| Tensor (`27B`) | `f2_t8_r4_b4` `B=16` | `B=32` | `B=64` | Marginal `32→64` Gain |
|---|---:|---:|---:|---:|
| `ffn_gate` (`µs/tok`) | 70.8 | 68.1 | 66.9 | `-1.8%` |
| `ffn_down` (`µs/tok`) | 77.4 | 71.5 | 68.1 | `-4.8%` |
| `attn_qkv` (`µs/tok`) | 42.6 | 40.7 | 39.8 | `-2.2%` |
| `ssm_out` (`µs/tok`) | 27.8 | 25.4 | 24.2 | `-4.7%` |

Moving to `B = 64` or `128` yields only `2–5%` kernel-level gain for exact-`fused2` while requiring cross-cutting core changes (`ARCH-MAX-PREFILL-BATCH`, `fb-valid-batch-size?`, CLI/server validation, CPU scratch doubling to `~20–40 MB`, and regression test updates). That architectural investment is only warranted **after** offloading BF16 projections and/or switching to a numerically qualified faster matrix kernel.
