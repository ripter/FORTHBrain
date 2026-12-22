# R003.F.4A — Corrected Production-Path Profile Analysis

Baseline evidence: [`evidence/profile-baseline-27b.json`](evidence/profile-baseline-27b.json)  
Invariance check: [`evidence/profile-verify-27b.log`](evidence/profile-verify-27b.log)  
Profiler: [`forth/profile-r003f4a.fs`](forth/profile-r003f4a.fs) + C-side ring in [`metal/bridge.m`](metal/bridge.m)

---

## 1. Profiler Methodology Fixes Over R003.F.3B

R003.F.3B's profiler (`pf-install`) had two limitations:
1. **Intentional batch disabling**: Wrapping `op-matmul-q8_0` failed `q35m-ops-batch-compatible?`, forcing `prefill176` inside the profiler down to `B=1` sequential fallback instead of production `eff_b=32`.
2. **Overlapping duration confusion**: Summing or reporting `waitUntilCompleted` duration (`2,343.6 ms`) alongside GPU execution conflated useful GPU work with avoidable host synchronization overhead.

R003.F.4A eliminates both issues using a **zero-overhead-when-disabled C-side command-buffer timeline ring** (`fbm_prof_*`) inside `metal/bridge.m` plus strictly opt-in `q35-prof-on` / `q35r-prof-on` phase timers inside `src/qwen35-block.fs` and `src/qwen35-recurrent.fs` (no `Defer` op wrapping, no `q35m-sig` change).

### Critical Hardware Clock-Domain Discovery (`build/tmp/r003f4a/clock_probe.m`)

Before building the profiler, we verified Apple Metal's timestamp epochs directly:
- `CACurrentMediaTime()` matches `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` to **`< 0.2 µs`** (`diff = -0.000187 ms`).
- **`MTLCommandBuffer.GPUStartTime` / `GPUEndTime`** report actual **GPU hardware execution** in that exact monotonic epoch (`432–1,031 µs` in the synthetic burn probe).
- **`MTLCommandBuffer.kernelStartTime` / `kernelEndTime`** report **host/driver kernel submission time** (`17–28 µs` right around `commit`), **NOT** GPU shader duration. Both pairs are stored separately (`c_gpu_us` vs `c_drv_us`).

### Invariance & Overhead Verification (`profile-verify-27b.log`, Qwen3.8-27B)

```
PROF_VERIFY_PASS model=qwen35-27b compat=1 exec_id_eq=1 reuse_eq=1 eff_b=32
  cmd_bufs=497 dispatches=913 logit_diffs=0 wall_off_us=1609051 wall_on_us=1612156 prof_recs=497
DONE live_bufs=0 live_grps=0
```

- **Batch compatibility**: `compat=1` (`eff_b=32` preserved).
- **Execution signature & reuse**: `exec_id_eq=1`, `reuse_eq=1`.
- **Numerical parity**: `0 / 248,320` logit diffs (bit-identical).
- **Profiling overhead**: `+3.1 ms` on `1,609.1 ms` (**+0.19%**, within run-to-run noise).

---

## 2. Corrected Baseline Breakdown (Qwen3.8-27B, `graph=0`, `eff_b=32`)

*(Note: exact `p16_plus_d16 - p16_only` deltas calculated directly from raw [`evidence/profile-baseline-27b.log`](evidence/profile-baseline-auto.log) / `profile-baseline-27b.json`.)*

### Pure 16-Step Decode (`p16_plus_d16 - p16_only`, ms)

| BF16 Mode | Decode Wall | GPU Active (`c_gpu_us`) | True Sync (`c_true_sync_us`) | Queue Delay (`c_qdelay_us`) | Post-GPU Wake (`c_postw_us`) | GPU Idle Gap | Naive Wait (`c_wait_us`) | Cmds | Upload (ms / MB) | Download (ms / MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`auto` (`g=0`)** | **2,998.1** | **1,420.4** (47.4%) | **896.7** (29.9%) | 413.3 | 453.2 | 1,578.0 | *2,286.4* | 3,856 | 1.4 / 35.7 | 9.6 / 251.1 |
| `output` (`g=0`) | 3,026.6 | 1,422.9 (47.0%) | 916.3 (30.3%) | 431.9 | 454.5 | 1,612.5 | *2,308.7* | 3,856 | 1.4 / 35.7 | 9.9 / 251.1 |
| `strict` (`g=0`, `grp=1`) | 3,167.2 | 1,904.0 (60.1%) | 931.2 (29.4%) | 425.3 | 474.9 | 1,263.1 | *2,803.7* | 4,112 | 1.4 / 40.9 | 10.7 / 265.7 |
| `off` (`g=0`, CPU BF16) | 3,150.8 | 1,292.0 (41.0%) | 917.3 (29.1%) | 407.3 | 481.0 | 1,861.2 | *2,179.8* | 3,840 | 1.3 / 35.4 | 9.4 / 235.2 |

### `card185` Prefill (166 tokens, `eff_b=32`, ms)

| BF16 Mode | Prefill Wall | GPU Active (`c_gpu_us`) | True Sync (`c_true_sync_us`) | Queue Delay | Post-GPU Wake | GPU Idle Gap | Naive Wait | Cmds | Upload (ms / MB) | Download (ms / MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`auto` (default)** | **6,597.7** | **4,089.1** (62.0%) | **598.5** (9.1%) | 361.6 | 222.6 | 2,505.6 | *4,673.1* | 1,521 | 6.7 / 419.4 | 72.6 / 2,566.8 |
| `output` | 7,071.1 | 3,168.2 (44.8%) | 621.7 (8.8%) | 399.2 | 207.3 | 3,899.9 | *3,774.3* | 1,441 | 5.8 / 367.0 | 67.6 / 2,440.9 |
| `strict` (`grp=1`) | 6,664.7 | 4,430.4 (66.5%) | 605.5 (9.1%) | 346.2 | 240.0 | 2,231.3 | *5,016.2* | 1,697 | 8.6 / 526.3 | 70.8 / 2,593.2 |
| `off` (CPU BF16) | 7,084.0 | 3,155.6 (44.5%) | 648.8 (9.2%) | 421.9 | 211.8 | 3,904.7 | *3,789.0* | 1,440 | 5.8 / 367.0 | 67.1 / 2,440.0 |

### Non-Wrapping CPU/Phase Attribution (`auto`, ms)

| Phase | `prefill_prompt` (166t, `eff_b=32`) | `decode16_net` (16 steps) | Per Decode Token |
|---|---:|---:|---:|
| Full `attn_qkv` (`q35_proj`) | 1,435.5 | 456.4 | 28.5 ms |
| Full `attn` (`q35_attn` incl. Q/K norm, RoPE, KV, GQA) | 486.3 | 13.5 | 0.8 ms |
| Linear `pre-proj` (`q35r_proj`) | 724.5 | 8.3 | 0.5 ms |
| Linear `conv` + `delta` (`q35r_conv` + `q35r_delta`) | 741.2 | 83.8 + 72.8 = 156.6 | 9.8 ms |
| Linear `ssm_out` (`q35r_outp`) | 405.0 | 267.0 | 16.7 ms |
| **FFN (`q35_ffn` + `q35r_ffn`)** | **2,674.7** (40.5%) | **1,510.3** (50.8%) | **94.4 ms** |
| RMSNorm (`q35_norm` + `q35r_norm`) | 96.2 | 7.6 | 0.5 ms |
| Elementwise (`q35_elem` + `q35r_elem`) | 20.6 | 0.4 | <0.1 ms |

*(Note: `q35_ffn` / `q35r_ffn` / `q35_proj` / `q35r_outp` are inclusive wall-clock phase timers spanning CPU prep + Metal dispatch + wait; do NOT sum them directly with `c_gpu_us`.)*

---

## 3. Key Correction to Prior Interpretation

R003.F.3B reported `wait = 2,343.6 ms` out of `2,901.1 ms` (`80.8%`), which conflated useful GPU execution with sync overhead. Our corrected non-overlapping attribution for `auto` `decode16_net` (`2,974.6 ms` = `185.9 ms/tok`) separates the three mutually exclusive components cleanly:

1. **Useful GPU Execution (`47.8%`, `88.8 ms/tok`)**: `1,420.4 ms` (`62.1%` of the naive `waitUntilCompleted` time!).
2. **True Sync Overhead (`30.1%`, `56.0 ms/tok`)**: `896.7 ms` (`18.3 ms` encode + `12.3 ms` commit + `413.3 ms` queue start latency + `453.2 ms` post-GPU wakeup latency) across `3,856` command buffers = **`232.5 µs` pure round-trip overhead per command buffer**.
3. **CPU Work Outside Waits (`22.1%`, `41.1 ms/tok`)**: `~657.5 ms` (BF16 Q/K/V, conv1d, DeltaNet, attention, RMSNorm, RoPE, elementwise, Q8_0 quantization, sampling).

Buffer copies themselves (`1.4 ms` upload + `9.6 ms` download = `11.0 ms`, `0.37%` of decode!) are tiny on Apple unified memory at `B=1`, though prefill downloads reach `2,566.8 MB` (`72.6 ms`, `1.1%` of prefill). **The dominant penalty of CPU/GPU ping-pong is the `~233 µs` command-buffer round-trip latency, NOT raw memcpy bandwidth.**

---

## 4. Before vs. After: R003.F.4A `graph=1` FFN Chain Integration

Raw evidence: [`evidence/profile-graph-27b.json`](evidence/profile-graph-27b.json) (`profile-graph-auto.log`, `profile-graph-strict.log`).

### `decode16_net` (16 committed decode steps, `card185` session)

| Metric | `auto g=0` | `auto g=1` | Delta (`auto`) | `strict g=0` | `strict g=1` | Delta (`strict`) |
|---|---:|---:|---:|---:|---:|---:|
| Wall time (ms) | 2,998.1 | **2,853.4** | **−144.7 (−4.8%)** | 3,167.2 | **2,956.1** | **−211.0 (−6.7%)** |
| Command buffers / waits | 3,856 | **2,832** | **−1,024 (−26.6%)** | 4,112 | **3,088** | **−1,024 (−24.9%)** |
| Dispatches | 7,184 | 10,256 | +3,072 (+42.8%) | 7,952 | 11,024 | +3,072 (+38.6%) |
| Memory barriers | 0 | 4,096 | +4,096 (4/chain) | 0 | 4,096 | +4,096 (4/chain) |
| GPU active (`c_gpu_us`, ms) | 1,420.4 | 1,497.2 | +76.8 (+5.4%) | 1,904.0 | 1,981.6 | +77.5 (+4.1%) |
| True sync (`c_true_sync_us`, ms) | 896.7 | **715.5** | **−181.1 (−20.2%)** | 931.2 | **708.4** | **−222.8 (−23.9%)** |
| Queue delay (`c_qdelay_us`, ms) | 413.3 | 348.9 | −64.4 (−15.6%) | 425.3 | 317.8 | −107.5 (−25.3%) |
| Post-GPU wake (`c_postw_us`, ms) | 453.2 | 339.2 | −114.1 (−25.2%) | 474.9 | 363.2 | −111.7 (−23.5%) |
| GPU idle gap (ms) | 1,578.0 | **1,356.3** | **−221.7 (−14.1%)** | 1,263.1 | **974.6** | **−288.5 (−22.8%)** |
| Upload (ms / MB) | 1.4 / 35.7 | 1.2 / 32.2 | −0.2 / −3.5 (−9.9%) | 1.4 / 40.9 | 1.3 / 37.4 | −0.2 / −3.5 (−8.6%) |
| Download (ms / MB) | 9.6 / 251.1 | **3.9 / 108.5** | **−5.7 / −142.6 (−56.8%)** | 10.7 / 265.7 | **4.3 / 123.1** | **−6.4 / −142.6 (−53.7%)** |
| Inclusive FFN (`q35+q35r`, ms) | 1,510.2 | **1,270.7** | **−239.5 (−15.9%)** | 1,497.1 | **1,258.5** | **−238.6 (−15.9%)** |

### `prefill_prompt` (`card185`, 166 tokens, `eff_b=32`)

| Metric | `auto g=0` | `auto g=1` | Delta (`auto`) | `strict g=0` | `strict g=1` | Delta (`strict`) |
|---|---:|---:|---:|---:|---:|---:|
| Wall time (ms) | 6,597.7 | **6,365.5** | **−232.2 (−3.5%)** | 6,664.7 | **6,433.7** | **−231.0 (−3.5%)** |
| Command buffers / waits | 1,521 | **1,137** | **−384 (−25.2%)** | 1,697 | **1,313** | **−384 (−22.6%)** |
| GPU active (`c_gpu_us`, ms) | 4,089.1 | 4,146.0 | +56.9 (+1.4%) | 4,430.4 | 4,484.7 | +54.4 (+1.2%) |
| True sync (`c_true_sync_us`, ms) | 598.5 | **501.1** | **−97.5 (−16.3%)** | 605.5 | **508.3** | **−97.2 (−16.1%)** |
| GPU idle gap (ms) | 2,505.6 | **2,216.5** | **−289.2 (−11.5%)** | 2,231.3 | **1,945.8** | **−285.5 (−12.8%)** |
| Upload (ms / MB) | 6.7 / 419.4 | 5.6 / 382.7 | −1.1 / −36.7 (−8.8%) | 8.6 / 526.3 | 7.8 / 489.6 | −0.8 / −36.7 (−7.0%) |
| Download (ms / MB) | 72.6 / 2,566.8 | **38.5 / 1,087.2** | **−34.1 / −1,479.5 (−57.6%)** | 70.8 / 2,593.2 | **39.1 / 1,113.7** | **−31.7 / −1,479.5 (−57.1%)** |
| Inclusive FFN (`q35+q35r`, ms) | 2,674.7 | **2,432.4** | **−242.3 (−9.1%)** | 2,664.7 | **2,426.8** | **−237.9 (−8.9%)** |

The exact GPU auxiliary kernels (`quant_q8` × 2 + `silu_mul_f32_exact`) add only **+76.8 ms** (`4.8 ms/tok`) of GPU execution across 16 decode steps while eliminating **−181.1 ms** (`auto`) / **−222.8 ms** (`strict`) of true synchronization overhead and **−142.6 MB** of host downloads (**−1,479.5 MB** on 166-token prefill).
