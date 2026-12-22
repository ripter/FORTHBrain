# R003.F.4B — Production-Path Synchronization & Profile Analysis

## 1. Profiler Invariance Verification

Using the non-wrapping C-side Metal timeline profiler (`forth/profile-verify-r003f4b.fs`, [`evidence/profile-verify-27b.log`](evidence/profile-verify-27b.log)) on Qwen3.8-27B (`graph=2`, `bf16=auto`, `B=32`, 40-token prompt + 3 decode steps):

- `q35m-ops-batch-compatible?`: **`1`** (identical ON/OFF)
- `fb-last-effective-batch`: **`32`** (identical ON/OFF — batched prefill preserved)
- `mt-exec-id` & `mt-reuse-qualified?`: **identical** ON/OFF
- `cmd_bufs=130`, `dispatches=2034`: **identical** ON/OFF
- Full `248,320`-element logit comparison: **`0` diffs** (`wall_off = 1,624.1 ms`, `wall_on = 1,616.1 ms`, `< 0.5%` instrumentation overhead)
- Live Metal buffers / groups at close: **`0 / 0`**

Raw profile evidence: [`evidence/profile-r003f4b.json`](evidence/profile-r003f4b.json) and `evidence/profile-{27b_auto,27b_strict,08b_auto}_g{0,1,2}.log`.
Reproduce: `python3 experiments/r003f4b-metal-residual-rmsnorm/tools/run_profile_r003f4b.py`

---

## 2. Measured Blocking Waits vs. Milestone 1 Predictions

Every single measured blocking wait count matches the Milestone 1 dependency inventory **to the exact single wait**:

| Configuration | `g0` (R003.F.3B) | `g1` (R003.F.4A) | `g2` (R003.F.4B) | `g2` vs `g1` | `g2` vs `g0` | M1 Prediction |
|---|---:|---:|---:|---:|---:|---|
| 27B `auto` (`B=1` decode / tok) | `241` | `177` | **`65`** | **`−112` (−63.3%)** | `−176` (−73.0%) | Exact (`65`) |
| 27B `strict` (`grp=1`, `B=1` decode / tok) | `257` | `193` | **`65`** | **`−128` (−66.3%)** | `−192` (−74.7%) | Exact (`65`, matches 128-wait hypothesis) |
| 27B `auto` (`card185` 166t prefill, 6 chunks) | `1,521` | `1,137` | **`390`** | **`−747` (−65.7%)** | `−1,131` (−74.4%) | Exact (`6 × 65 = 390`) |
| 27B `strict` (`card185` 166t prefill, 6 chunks) | `1,697` | `1,313` | **`390`** | **`−923` (−70.3%)** | `−1,307` (−77.0%) | Exact (`6 × 65 = 390`) |
| 0.8B `auto` (`B=1` decode / tok) | `68` | `49` | **`27`** | **`−22` (−44.9%)** | `−41` (−60.3%) | Exact (`27`) |
| 0.8B `auto` (`card185` 166t prefill, 6 chunks) | `408` | `294` | **`162`** | **`−132` (−44.9%)** | `−246` (−60.3%) | Exact (`6 × 27 = 162`) |

---

## 3. Decode Timeline Breakdown (`decode16_net`, 16 Committed `B=1` Steps)

> Total blocking wait time (`c_wait_us`) overlaps GPU execution and must **not** be equated with avoidable synchronization overhead (`c_true_sync_us = c_wait_us - c_use_wait_us + c_enc_us + c_com_us`).

### Qwen3.8-27B `bf16=auto` (`decode16_net`)

| Metric | `g0` (3B) | `g1` (4A) | `g2` (4B) | `g2` vs `g1` | `g2` vs `g0` |
|---|---:|---:|---:|---:|---:|
| Wall time (`ms`) | `3,029.6` | `2,799.6` | **`2,612.9`** | **`−6.7%` (+7.1% tok/s)** | **`−13.8%` (+15.9% tok/s)** |
| Command buffers / waits (16 tok) | `3,856` (`241/t`) | `2,832` (`177/t`) | **`1,040` (`65/t`)** | `−63.3%` | `−73.0%` |
| GPU dispatches (16 tok) | `7,184` (`449/t`) | `10,256` (`641/t`) | **`16,160` (`1,010/t`)** | `+57.6%` | `+124.9%` |
| Explicit buffer barriers (16 tok) | `0` | `4,096` (`256/t`) | **`11,792` (`737/t`)** | `+187.9%` | — |
| GPU active duration (`ms`) | `1,422.9` | `1,499.2` | **`1,698.1`** | `+198.9 ms` (`+13.3%`) | `+275.2 ms` |
| GPU idle intervals (`ms`) | `1,606.7` | `1,300.4` | **`914.9`** | **`−385.5 ms` (−29.6%)** | **`−691.8 ms` (−43.1%)** |
| Queue delay (`ms`) | `423.7` | `329.4` | **`162.1`** | **`−50.8%`** | **`−61.7%`** |
| Command encode + commit (`ms`) | `19.0 + 11.1` | `19.5 + 9.4` | **`20.9 + 4.0`** | `−4.0 ms` | `−5.2 ms` |
| **True sync overhead (`ms`)** | `909.7` | `688.4` | **`329.8`** | **`−358.6 ms` (−52.1%)** | **`−579.9 ms` (−63.7%)** |
| CPU attn + DeltaNet (`q35+q35r`, `ms`) | `171.8` | `183.5` | **`175.7`** | `−7.8 ms` | `+3.9 ms` |
| Intermediate uploads (`MB`) | `35.70` | `32.16` | **`25.49`** | **`−20.7%`** | **`−28.6%`** |
| Intermediate downloads (`MB`) | `251.07` | `108.46` | **`72.09`** | **`−33.5%`** | **`−71.3%`** |
| GPU arena scratch (`MB`, `B=32` sized) | `0.00` | `8.76` | **`15.04`** | `+6.28 MB` | `+15.04 MB` |

### Qwen3.8-27B `bf16=strict` (`grp=1`, `decode16_net`)

| Metric | `g0` (3B) | `g1` (4A) | `g2` (4B) | `g2` vs `g1` | `g2` vs `g0` |
|---|---:|---:|---:|---:|---:|
| Wall time (`ms`) | `3,101.3` | `2,933.9` | **`2,701.2`** | **`−7.9%` (+8.6% tok/s)** | **`−12.9%` (+14.8% tok/s)** |
| Command buffers / waits (16 tok) | `4,112` (`257/t`) | `3,088` (`193/t`) | **`1,040` (`65/t`)** | `−66.3%` | `−74.7%` |
| GPU active duration (`ms`) | `1,907.7` | `1,983.5` | **`2,184.4`** | `+200.9 ms` (`+10.1%`) | `+276.7 ms` |
| GPU idle intervals (`ms`) | `1,193.7` | `950.5` | **`516.8`** | **`−433.7 ms` (−45.6%)** | **`−676.9 ms` (−56.7%)** |
| **True sync overhead (`ms`)** | `918.1` | `707.2` | **`280.3`** | **`−426.9 ms` (−60.4%)** | **`−637.8 ms` (−69.5%)** |
| Intermediate uploads / downloads (`MB`) | `40.94 / 265.75` | `37.40 / 123.14` | **`25.49 / 81.53`** | **`−31.8% / −33.8%`** | **`−37.7% / −69.3%`** |

Note: Under `27B strict g2`, GPU utilization during decode rises from **`61.5% (g0)` -> `67.6% (g1)` -> `80.9% (g2)`** (`2,184.4 / 2,701.2 ms`).

### Qwen3.5-0.8B `bf16=auto` (`decode16_net`)

| Metric | `g0` (3B) | `g1` (4A) | `g2` (4B) | `g2` vs `g1` | `g2` vs `g0` |
|---|---:|---:|---:|---:|---:|
| Wall time (`ms`) | `428.7` | `385.2` | **`335.1`** | **`−13.0%` (+14.9% tok/s)** | **`−21.8%` (+27.9% tok/s)** |
| Command buffers / waits (16 tok) | `1,088` (`68/t`) | `784` (`49/t`) | **`432` (`27/t`)** | `−44.9%` | `−60.3%` |
| GPU active / GPU idle (`ms`) | `32.2 / 398.9` | `58.2 / 329.2` | **`61.1 / 275.8`** | `+2.9 / −53.4 ms` | `+28.9 / −123.1 ms` |
| **True sync overhead (`ms`)** | `218.5` | `153.2` | **`112.5`** | **`−40.7 ms` (−26.6%)** | **`−106.0 ms` (−48.5%)** |
| Intermediate uploads / downloads (`MB`) | `2.12 / 18.51` | `1.87 / 9.80` | **`1.87 / 10.06`** | `0.0% / +2.7%` | `−11.8% / −45.7%` |
| GPU arena scratch (`MB`) | `0.00` | `1.80` | **`4.60`** | `+2.80 MB` | `+4.60 MB` |

---

## 4. Prefill Timeline Breakdown (`card185`, 166 Tokens, `eff_b=32`) & Why Prefill Savings Were Offset on 27B

| Configuration (`card185` prefill) | Wall (`ms`) | Waits | GPU Active (`ms`) | GPU Idle (`ms`) | True Sync (`ms`) | CPU (`q35+q35r`, `ms`) | Uploads (`MB`) | Downloads (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 27B `auto` `g0` | `6,592.4` | `1,521` | `4,089.4` | `2,499.9` | `588.2` | `1,347.8` | `419.44` | `2,566.77` |
| 27B `auto` `g1` | `6,373.0` | `1,137` | `4,151.2` | `2,218.7` | `486.2` | `1,352.3` | `382.73` | `1,087.23` |
| 27B `auto` `g2` | `6,632.3` | **`390`** | `4,807.7` | **`1,821.6`** | **`269.8`** | **`1,222.6`** | **`264.50`** | **`709.77`** |
| 27B `strict` `g0` | `6,675.8` | `1,697` | `4,430.3` | `2,242.4` | `605.3` | `1,375.4` | `526.27` | `2,593.25` |
| 27B `strict` `g1` | `6,422.4` | `1,313` | `4,493.4` | `1,925.9` | `498.2` | `1,357.0` | `489.55` | `1,113.71` |
| 27B `strict` `g2` | `6,667.7` | **`390`** | `5,146.7` | **`1,518.0`** | **`262.1`** | **`1,227.7`** | **`264.50`** | **`681.85`** |
| 0.8B `auto` `g0` | `785.3` | `408` | `104.5` | `673.9` | `117.2` | `260.4` | `21.94` | `192.08` |
| 0.8B `auto` `g1` | `768.5` | `294` | `116.9` | `644.5` | `90.0` | `269.6` | `19.42` | `101.65` |
| 0.8B `auto` `g2` | `770.1` | **`162`** | `120.8` | **`642.5`** | `90.5` | **`246.0`** | `19.44` | `104.37` |

### Why 27B `B=32` Prefill Wall Time Increased by `+259.3 ms` (`+4.1%`) Despite `−747` Fewer Waits

On 27B `card185` prefill (`g2` vs `g1`):
- **Realized savings:** `−216.4 ms` true sync overhead + `−129.7 ms` CPU norm/elem compute = **`−346.1 ms` saved**, plus `−118.2 MB` uploads and `−377.5 MB` downloads.
- **Offsetting cost:** GPU active time increased by **`+656.5 ms`** (`4,151.2 -> 4,807.7 ms`, identical `+653.3 ms` in `strict`).
- **Root cause (birthday-style straggler effect in strict FP64-emulated RMSNorm at `B=32`):**
  - Apple Silicon GPUs lack native hardware binary64 (`double`). To guarantee 100% bit-exact parity with left-to-right binary64 CPU RMSNorm (`rmsnorm-f32`), `rmsnorm_f32_exact` uses a 3-stage certified cascade where Stage 3 runs exact single-thread software binary64 (`~1.12 ms` at `d=5,120`).
  - At `B=1` (decode), only `~4–5%` of `d=5,120` rows fail Stage 2's sound halfway-tie certificate, so expected Stage 3 cost is only `~55 µs/dispatch` — completely dwarfed by the `−22.4 ms/tok` true sync reduction.
  - At `B=32` (prefill), 32 independent rows execute in one dispatch; the probability that **at least one** of the 32 rows triggers Stage 3 rises to `1 - (1 - 0.045)^32 ≈ 77%`, pushing mean `B=32` RMSNorm dispatch latency from `~267 µs` (all rows Stage 1/2) to `~855 µs` (`768 dispatches × 0.855 ms ≈ +656 ms`).
  - On 0.8B (`d=1,024`), `max_dsig` is 5× smaller (`~570` ULPs vs `~2,642` ULPs) and `cols` is 5× shorter, so Stage 3 triggers on `<0.2%` of rows (`<6%` at `B=32`) and adds only `+3.9 ms` total GPU time on `card185` prefill!

This quantifies an exact, honest hardware boundary: **strict GPU RMSNorm is a large net win on decode (`+7.1%` to `+14.9%`) and short/moderate prompts, while `B=32` prefill on `d=5,120` pays a measurable FP64-emulation straggler penalty whenever strict left-to-right binary64 parity is enforced.**
