# R003.F.4A — Synchronization Analysis (Baseline vs. R003.F.4A)

*(Baseline section established in Milestone 2; R003.F.4A after-integration measurements will be appended in Phase B.)*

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
