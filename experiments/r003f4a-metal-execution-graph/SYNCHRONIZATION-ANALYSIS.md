# R003.F.4A — Synchronization Analysis (Baseline vs. R003.F.4A)

## 1. Per-Command-Buffer Cost Anatomy (`bf16=auto`, `graph=0`, Qwen3.8-27B)

Measured directly via `metal/bridge.m` using the verified `CLOCK_UPTIME_RAW` / `GPUStartTime` monotonic epoch (`<0.2 µs` alignment):

| Component | `decode16_net` (3,856 cmds) | Per Command Buffer | `prefill_prompt` (1,521 cmds) | Per Command Buffer |
|---|---:|---:|---:|---:|
| CPU `encode` (`enc_end - enc_start`) | 18.3 ms | 4.7 µs | 9.2 ms | 6.0 µs |
| CPU `commit` (`commit_end - commit_start`) | 12.3 ms | 3.2 µs | 5.4 ms | 3.6 µs |
| Queue start delay (`GPUStart - commit_end`) | 413.3 ms | **107.2 µs** | 361.6 ms | **237.7 µs** |
| Post-GPU wakeup (`wait_end - GPUEnd`) | 453.2 ms | **117.5 µs** | 222.6 ms | **146.4 µs** |
| **Total True Sync Overhead** | **896.7 ms** | **232.5 µs** | **598.5 ms** | **393.5 µs** |
| *Driver kernel (`kernelEnd - kernelStart`, CPU)* | *99.6 ms* | *25.8 µs* | *41.7 ms* | *27.4 µs* |
| *Actual GPU execution (`GPUEnd - GPUStart`)* | *1,420.4 ms* | *368.4 µs* | *4,089.1 ms* | *2,688.4 µs* |

### Key Takeaway

Host encoding and `commit` take less than **8–10 µs** combined. Nearly **96%** of the true synchronization overhead (`225 µs` of `232.5 µs` per decode command buffer) is **GPU queue-start dispatch latency + post-GPU completion wakeup latency** (`waitUntilCompleted` round-trip).

This directly proves why **fusing dependent ops inside a single command buffer** (reducing `N` command buffers) is far more effective than micro-optimizing CPU encoding:
- **R003.F.4A FFN Chain (`−64` cmds/tok on 27B)** targets `64 × ~233 µs ≈ 14.9 ms/tok` of pure sync elimination per generated token (`~238 ms` over 16 decode steps), **without** altering GPU arithmetic or assuming GPU execution disappears.
- **Note on non-additive accounting**: `useful_gpu_during_wait` (`1,390–1,420 ms`) is already counted inside `c_gpu_us` and is strictly subtracted when computing `c_true_sync_us = enc + com + sum(max(0, wait_dur - useful_gpu_during_wait))`.

## 2. Host-Device Transfer Overhead (`MTLResourceStorageModeShared`)

| Workload (`bf16=auto`, `graph=0`) | Uploads (`ms / MB`) | Downloads (`ms / MB`) | % of Wall Time |
|---|---:|---:|---:|
| `decode16_net` (16 tokens) | 1.4 ms / 35.7 MB | 9.6 ms / 251.1 MB | **0.37%** |
| `prefill_prompt` (166t, `eff_b=32`) | 6.7 ms / 419.4 MB | 72.6 ms / 2,566.8 MB | **1.20%** |

Eliminating the `up`+`gate` FFN downloads (`8.91 MB/tok` at `B=1`, `285.21 MB` per `B=32` chunk) and `swiglu_q8` uploads (`1.18 MB/tok` at `B=1`, `37.88 MB` per `B=32` chunk) removes substantial DRAM copy traffic during prefill while keeping the intermediate activations directly in GPU-resident arena buffers.

---

## 3. Measured R003.F.4A Synchronization Reduction (`graph=0` → `graph=1`)

Source: [`evidence/profile-baseline-27b.json`](evidence/profile-baseline-27b.json), [`evidence/profile-graph-27b.json`](evidence/profile-graph-27b.json).

### Per-Token Sync Counts (Single Ordinary Generated Token)

| Model / Policy | `graph=0` Cmds / Waits | `graph=1` Cmds / Waits | Saved Waits / Token | Aux Dispatches Added | Barriers / Token |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B (`auto`) | 68 | **49** | **−19 (−27.9%)** | +57 (19 × 3) | 76 (19 × 4) |
| Qwen3.8-27B (`auto` / `output`) | 241 | **177** | **−64 (−26.6%)** | +192 (64 × 3) | 256 (64 × 4) |
| Qwen3.8-27B (`strict`, `grp=1`) | 257 | **193** | **−64 (−24.9%)** | +192 (64 × 3) | 256 (64 × 4) |

*(Every single 0.8B/27B prediction from Milestone 1 matched to the exact integer.)*

### Measured Sync Cost Reduction on Qwen3.8-27B (`decode16_net`, 16 tok)

| Component | `auto g=0` | `auto g=1` | Change | `strict g=0` | `strict g=1` | Change |
|---|---:|---:|---:|---:|---:|---:|
| Total command buffers | 3,856 | 2,832 | **−1,024 (−26.6%)** | 4,112 | 3,088 | **−1,024 (−24.9%)** |
| CPU `encode` (ms) | 18.3 | 19.3 | +1.0 (+5.3%) | 18.7 | 20.1 | +1.5 (+8.0%) |
| CPU `commit` (ms) | 12.3 | 8.7 | −3.7 (−29.8%) | 12.9 | 7.8 | −5.2 (−40.0%) |
| Queue delay `qdelay` (ms) | 413.3 | 348.9 | **−64.4 (−15.6%)** | 425.3 | 317.8 | **−107.5 (−25.3%)** |
| Post-GPU wake `postw` (ms) | 453.2 | 339.2 | **−114.1 (−25.2%)** | 474.9 | 363.2 | **−111.7 (−23.5%)** |
| **Total True Sync (ms)** | **896.7** | **715.5** | **−181.1 (−20.2%)** | **931.2** | **708.4** | **−222.8 (−23.9%)** |
| True sync per cmd (µs) | 232.5 | 252.7 | +20.1 (+8.7%) | 226.5 | 229.4 | +2.9 (+1.3%) |
| Download bytes (MB) | 251.1 | **108.5** | **−142.6 (−56.8%)** | 265.7 | **123.1** | **−142.6 (−53.7%)** |
| Upload bytes (MB) | 35.7 | **32.2** | **−3.5 (−9.9%)** | 40.9 | **37.4** | **−3.5 (−8.6%)** |

Notice that our Milestone 2 prediction (`−14.9 ms/tok` ≈ `−238 ms` over 16 steps from eliminating 64 waits × `232.5 µs`) tracked the measured `strict` saving (`−222.8 ms`) closely, and `auto` (`−181.1 ms`) captured 76% of the linear prediction because remaining `177` waits/token still pay `~252.7 µs` each (slightly higher per remaining cmd due to heavier per-command work and cold/queue variance).

### Remaining Blocking Synchronization (27B `auto g=1`: 177 waits/token)

| Boundary Category | Waits / Token | Why Still Present |
|---|---:|---|
| Full-attention pre-proj (`q_proj`, `k/v` on CPU) + `attn_output` | 32 | Full attention / RoPE / KV still CPU-resident |
| DeltaNet pre-proj (`attn_qkv/gate/beta/alpha`) + `ssm_out` | 96 | Conv1d + DeltaNet recurrence still CPU-resident |
| FFN chain (`quant_q8 -> up,gate -> silu -> quant_q8 -> down`) | **64** → **1 wait/block** | Single exit sync to CPU residual add & next RMSNorm |
| Output head (`output.weight` BF16) | 1 | Logit argmax / sampling on CPU |
| **Total** | **177** | Next major win: fuse `residual + rmsnorm` across layer boundaries |
