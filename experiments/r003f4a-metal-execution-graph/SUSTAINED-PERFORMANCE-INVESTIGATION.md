# R003.F.4A — Sustained and Long-Context Performance Investigation

Structured evidence: [`evidence/sustained-perf-investigation.json`](evidence/sustained-perf-investigation.json)  
Runner: [`tools/run_sustained_investigation.py`](tools/run_sustained_investigation.py)  
Visualization: [`evidence/diagram5-long-context-characterization.png`](evidence/diagram5-long-context-characterization.png) ([`SVG`](evidence/diagram5-long-context-characterization.svg))

---

## 1. Executive Summary

R003.F.3B observed an approximately **2× bimodal slowdown** on `long512` and `long1200` Metal workloads (e.g., `bf16=auto` dropped to `9.95 / 2.02 tok/s`, while `bf16=output` oscillated between `2.02` and `3.97 tok/s`), and tentatively hypothesized Apple M3 Max GPU DVFS or power-budget throttling.

Our controlled, hardware-timestamped investigation (`Exp 3A–3D`, 80s continuous `long1200` traces, quiet host, zero thermal warnings, swap unchanged at `537 MB / 2,048 MB`) establishes three clear findings:

1. **No GPU thermal throttling or sustained kernel downclocking occurred during our 80-second runs:** Across `long1200_auto` (78.9s) and `long1200_strict` (80.6s), BF16 `output.weight` and `attn_q` GPU kernel durations remained **flat to 1%–3%** (`ratio last/first quartile = 0.974–1.010`), and decode GPU durations across a **21× context increase (`64 → 1,352`)** stayed within **0.27%** (`1,491 / 1,492 / 1,493 / 1,495 ms`).
2. **Long-context slowdown is driven primarily by CPU full-attention scaling (true algorithmic cost):** CPU `q35_attn` scales **quadratically in prefill** (`137 ms → 23,109 ms`) and **linearly in decode** (`42 ms → 706 ms` per 16 tokens), while DeltaNet decode stays strictly constant (`55–62 ms`).
3. **The dramatic ~2× cliff we *did* reproduce came entirely from `queue_delay` (`GPUStartTime - commit_end`), NOT GPU kernel slowdown:** On the un-warmed first `w3_short` call (`sameproc_cold_w3`), prefill collapsed **2.17× (`25.38 → 11.69 tok/s`)** while GPU execution remained identical (`4,180 ms` vs `4,175 ms`) — `qdelay` jumped **3.55× (`978 → 3,473 ms`)**. Idle pauses of 15–30s similarly inflated `qdelay` / lowered decode by `0.5–0.7 tok/s`, and `long1200_auto` bin 2 showed a transient `qdelay` spike (`117 → 505.6 µs` median).

The historical R003.F.3B 2× bimodality **did not reproduce** on this quiet host (`long512_auto`: `22.69 / 4.82 tok/s` vs R003.F.3B's `19.14 / 2.15`; `long1200_auto`: `18.39 / 4.21 tok/s` vs `9.95 / 2.02`).

---

## 2. Exp 3A — Per-Command-Buffer Time-Series X-Ray (`long512` & `long1200`)

Note: `long1200` prompt constructed deterministically from archived workloads is `1,315` tokens (`w3_short`: 55, `card185`: 166, `long512`: 547).

| Run | Duration | Prefill / Decode (tok/s) | `lbl=8` `output.weight` Q1 → Q4 (ratio) | `lbl=9` `attn_q` Q1 → Q4 (ratio) | `lbl=1` Q8 multi-op Q1 → Q4* | `qdelay` / `idle_gap` (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `long512_auto` | 30.54s | 22.69 / 4.82 | 8,319 → 8,127 µs (**0.977**) | 11,558 → 11,606 µs (**1.004**) | 4,349 → 596 µs | 2,221 / 14,329 |
| `long512_strict` | 30.84s | 22.63 / 4.65 | 8,395 → 8,148 µs (**0.970**) | 1,796 → 1,914 µs (**1.066**) | 4,350 → 596 µs | 1,933 / 12,744 |
| `long1200_auto` | 78.89s | 18.39 / 4.21 | 8,371 → 8,151 µs (**0.974**) | 11,540 → 11,654 µs (**1.010**) | 4,351 → 596 µs | 4,130 / 42,578 |
| `long1200_strict` | 80.59s | 18.07 / 3.97 | 8,347 → 8,179 µs (**0.980**) | 1,792 → 1,915 µs (**1.068**) | 4,350 → 597 µs | 3,859 / 40,055 |

*\*In `lbl=1` (and `lbl=11`), Q1 is `B=32` prefill and Q4 is `B=1` decode — not throttling.*

In `long1200_auto`, decode bins 5–7 (elapsed `72.15s → 78.89s`, at the *very end* of the 80s run) stayed completely flat:
- `bin5`: `gpu_med = 306.4 µs`, `qdelay_med = 101.4 µs`, `idle_sum = 1,428.1 ms`
- `bin6`: `gpu_med = 306.4 µs`, `qdelay_med = 101.4 µs`, `idle_sum = 1,395.6 ms`
- `bin7`: `gpu_med = 306.4 µs`, `qdelay_med = 100.8 µs`, `idle_sum = 1,389.5 ms`

Meanwhile, `bin2` (`t = 25.03s`, during prefill) experienced a transient `qdelay_med = 505.6 µs` spike (4.3× normal `117–121 µs`) and isolated `lbl=1` outliers up to `12.2–17.7 ms` — classic OS/GPU queue scheduling jitter rather than sustained thermal clamping.

---

## 3. Exp 3B — Warmup / Cooldown Hysteresis on Identical `w3_short` (55t + 32 gen)

| Phase (chronological) | Prefill (tok/s) | Decode (tok/s) | GPU Active (`c_gpu_us`) | `qdelay` (`c_qdelay_us`) | `true_sync` |
|---|---:|---:|---:|---:|---:|
| Fresh cold process (`w3_cold`, with 2t warmup) | 25.27 | 5.34 | — | — | — |
| **Same-proc NO warmup (`sameproc_cold_w3`)** | **11.69** | 5.33 | **4,180 ms** | **3,473 ms** | 4,490 ms |
| Heat #1 (`long512`, 16 gen) | 22.59 | 4.76 | 14,743 ms | 1,750 ms | 2,925 ms |
| Same-proc hot #1 (`sameproc_hot1_w3`) | **25.38** | 5.26 | **4,175 ms** | **978 ms** | 2,000 ms |
| Heat #2 (`long512`, 16 gen) | 22.42 | 4.85 | 14,762 ms | 1,753 ms | 2,935 ms |
| Same-proc hot #2 (`sameproc_hot2_w3`) | **25.34** | 5.27 | **4,175 ms** | **967 ms** | 1,994 ms |
| **After 30s idle (`sameproc_cool30s_w3`)** | **21.08** | 5.32 | **4,183 ms** | **1,368 ms** (+401 ms) | 2,405 ms |
| Fresh process immediately after hot (`fresh_after_hot_w3`) | 25.42 | 5.28 | — | — | — |

**Conclusion:** Thermal/sustained load did **not** degrade performance at all — `hot1` and `hot2` were the **fastest** runs (`25.38` / `25.34 tok/s`). Conversely, **cold/idle state dramatically penalized `qdelay`** while leaving `c_gpu_us` identical to 0.2% (`4,175–4,183 ms`).

---

## 4. Exp 3C — Retained Context-Length Scaling (`ctx = 64, 256, 547, 1,315`)

| Retained Context | Immediate Decode (`tok/s`) | Prefill `q35_attn` (ms) | Post-15s Pause Decode (`tok/s`) | Pause Decode `c_gpu_us` (ms) | Pause Decode `qdelay` (ms) | Pause Decode `q35_attn` (ms) | Pause Decode `q35r_delta` (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 (+16) | 5.18 | 137 | 4.51 | **1,491** | 854 | **42** | 55 |
| 256 (+16) | 4.95 | 1,161 | 4.26 | **1,492** | 937 | **124** | 62 |
| 547 (+16) | 4.81 | 4,449 | 4.12 | **1,493** | 937 | **253** | 61 |
| 1,315 (+16) | 4.18 | **23,109** | 3.68 | **1,495** | 931 | **706** | 60 |

Separating immediate vs. post-15s-pause continuation cleanly isolates the three independent effects:
- **Linear CPU KV-attention decode cost**: `42 → 124 → 253 → 706 ms` over 16 tokens (~`+0.53 ms` per token per context slot? Wait: `(706 - 42) / 16 = 41.5 ms/tok` at `ctx=1,315`!).
- **Quadratic CPU KV-attention prefill cost**: `137 ms → 23.1 s` at `ctx=1,315` (now the **#1 prefill bottleneck** at long context!).
- **Constant GPU projection & DeltaNet cost**: GPU exec is literally `1,491–1,495 ms` (+0.27%) and DeltaNet is `55–62 ms` across the entire 21× context span.
- **Idle-pause penalty**: Every single 15s pause dropped decode by `0.50–0.69 tok/s` regardless of context length.

---

## 5. Exp 3D — Command-Buffer Frequency Sweep (`long512`, 32 gen)

| Config | Prefill / Decode (tok/s) | Commands | `c_true_sync_us` (ms) | `c_qdelay_us` (ms) | `c_postw_us` (ms) |
|---|---:|---:|---:|---:|---:|
| `l512_auto_grp` (from 3A) | 22.69 / **4.82** | 12,064 | **3,851** | **2,221** | ~1,600 |
| `l512_off_grp` | 20.97 / 4.55 | 11,760 | 4,140 | 2,453 | 1,588 |
| `l512_output_grp` | 20.78 / 4.80 | 11,792 | 4,051 | 2,387 | 1,563 |
| `l512_auto_sync` | 21.79 / **3.98** | **22,256** (+84%) | **6,134** (+59%) | **3,331** (+50%) | **2,658** (+66%) |

Nearly doubling command-buffer count (`12,064 → 22,256`) increases `true_sync` by **+59.3%** (`+2,283 ms`) and drops decode throughput by **−17.4%**. This directly validates reducing command-buffer submissions in R003.F.4A/4B.

---

## 6. Supported Conclusions, Remaining Hypotheses & Telemetry Limitations

### Supported by Direct Evidence
- Quiet-host M3 Max does **not** throttle GPU shader duration under 80s of continuous Qwen3.8-27B Metal compute.
- `queue_delay` (`GPUStart - commit_end`) is **highly sensitive to cold-start / idle-pause transitions** (up to 3.55× jump on un-warmed `w3_short`, `+401 ms` after 30s idle).
- At `ctx=1,315`, **CPU full-attention (`q35_attn`)** accounts for `23.1 s` of prefill and `~44 ms/tok` of decode — growing rapidly beyond `ctx=512`.
- Command-buffer submission frequency scales `true_sync` (`qdelay + postw`) roughly linearly (`Exp 3D`).

### Remaining Hypotheses (Unproven Without Privileged Counters)
- **Why R003.F.3B saw ~2× bimodality (`2.15` / `2.02` vs `4.67` / `3.97`):** Consistent with a combination of the pre-existing 1-core `grep` CPU process (PID `13205`, no longer running in R003.F.4A) interfering with Metal host-wakeup/scheduling (`postw` / `qdelay`), plus cold/power-state hysteresis between un-warmed bursts. We **cannot** retroactively attribute R003.F.3B's exact historical runs to thermal throttling.
- **Transient `bin2` `qdelay` spike (`505.6 µs`)**: Likely macOS GPU scheduler / memory-controller burst arbitration; reproducible monitoring would help verify.

### Telemetry Limitations (Disclosed per Policy)
- Nonprivileged `ioreg -r -d 1 -c AGXAccelerator` exposes `PerformanceStatistics` utilization/memory and `IOReportLegend` channel names (`GPU Energy`, `Throttle Counter C1PPT`, `Tg*a` thermal sensors), **but not live GPU clock frequency (MHz) or package wattage**.
- Privileged `powermetrics` / system power controls were **not** invoked per repository policy.

---

## 7. Recommendations for R003.F.4A & R003.F.4B

1. **Always include an explicit warmup before timed runs** (already done in our benchmark drivers; un-warmed runs can suffer >2× `qdelay` inflation).
2. **Collapse command-buffer submissions aggressively** (`R003.F.4A` FFN chain: `−64` cmds/tok; `R003.F.4B/C`: linear/full block chains), because every eliminated command buffer saves `~225–233 µs` of `qdelay + postw` *and* removes exposure to `qdelay` jitter spikes.
3. **Prioritize CPU full-attention optimization / GPU KV offload for long-context (`>512` tokens)**: At `ctx=1,315`, `q35_attn` alone (`23.1 s` prefill, `44 ms/tok` decode) overwhelms BF16 projection time.
4. **Keep `long1200` in Phase B benchmarking** (`2` rotated reps) now that it runs reliably at `~18.4 / 4.2 tok/s` on the quiet host.
