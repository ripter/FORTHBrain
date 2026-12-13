# 009I.6 — CPU Optimization Closure Assessment

## 1. Before-vs-After Prefill Profile Reconciliation

### A. Measured Real `Qwen3.5-0.8B` Prefill (`B=8, nw=8`, 184-token Sera Voss card prompt)

Measured on clean host (`POOL_SYNC` median `1 us/call`, `vm.swapusage = 0.00M`, AC power, zero thermal warnings) from [`post-elem-profile-clean.log`](logs/post-elem-profile-clean.log) (matching the earlier baseline [`prefill-residual-profile.log`](logs/prefill-residual-profile.log)):

| Category | Incumbent Before (`ms` / `%`) | Native Elem After (`ms` / `%`) | R002 + Native Elem (`ms` / `%`) | Category Change |
|---|---:|---:|---:|---|
| **GEMM (`Q8_0` + `F16` + `q8_quant` + `lmhead`)** | `450.4 ms` (`43.47%`) | `412.3 ms` (`59.24%`) | `377.5 ms` (`55.95%`) | Combined R002 F16/BF16 + quant (`lmhead` = `4.4 ms`) |
| **Elementwise + Normalization (total)** | **`347.2 ms` (`33.51%`)** | **`55.0 ms` (`7.90%`)** | **`56.0 ms` (`8.30%`)** | **`6.31×` category speedup** (**`-292.2 ms` eliminated**) |
| — `op-rmsnorm` (all norms) | `110.8 ms` (`10.70%`) | `19.3 ms` (`2.78%`) | `19.8 ms` (`2.93%`) | **`5.74×` faster** |
| — `op-silu-mul` (FFN + GDN) | `189.7 ms` (`18.31%`) | `17.0 ms` (`2.44%`) | `18.4 ms` (`2.72%`) | **`11.15×` faster** |
| — `op-sigmoid-mul` | `15.0 ms` (`1.44%`) | `17.0 ms` (`2.44%`) | `16.1 ms` (`2.39%`) | Flat on 0.8B (`n=2048` 48×/chunk pool overhead); `3.38–4.99×` in microbench |
| — `op-vec-add` (`vec-add-f32`) | `31.6 ms` (`3.05%`) | `1.7 ms` (`0.24%`) | `1.7 ms` (`0.26%`) | **`18.5×` faster** |
| **SSM / Gated DeltaNet (total)** | **`177.0 ms` (`17.08%`)** | **`163.8 ms` (`23.54%`)** | **`173.7 ms` (`25.75%`)** | Dominant **non-GEMM residual** |
| — `ssm_split + q35r-l2` (portable) | `67.8 ms` (`6.54%`) | `67.1 ms` (`9.64%`) | `68.7 ms` (`10.19%`) | Largest single portable non-GEMM op left on 0.8B |
| — `ssm_delta` (`ssm-delta-f32-forth-neon`) | `63.5 ms` (`6.13%`) | `60.3 ms` (`8.67%`) | `61.9 ms` (`9.18%`) | Already native NEON (`B*nv` recurrence) |
| — `ssm_conv` (`ssm-conv1d-f32-forth-neon`) | `43.9 ms` (`4.23%`) | `34.7 ms` (`4.98%`) | `41.2 ms` (`6.11%`) | Already native NEON |
| **Attention + RoPE + KV write** | `57.3 ms` (`5.53%`) | `63.1 ms` (`9.07%`) | `65.1 ms` (`9.65%`) | Grows to **`14.69%`** at 328 tokens |
| **Measured prefill total** | **`1,036.2 ms` (`100%`)** | **`696.0 ms` (`1.489×`)** | **`674.7 ms` (`1.536×`)** | Unaccounted overhead **`0.19%`** |

### B. Reconciled `Qwen3.8-27B` `B=8, nw=10` Modeled Batch Comparison (Measured Kernel Timings + Existing `Q8_0`/`BF16` GEMM Budget)

Important: full 31.46 GB 27B weights were **not** loaded alongside the owner's ~54 GB resident `llama-server` (`AGENTS.md` host-memory policy). Below, all residual/elementwise timings are **measured** on exact 27B tensor dimensions with synthetic buffers (`post-elem-profile-clean.log`), while GEMM (`Q8_0` + `BF16`) totals come from Milestone 2's reconciled 27B batch model (`prefill-residual-profile.json`):

| 27B Batch Category (`L=100`, `B=8, nw=10`) | Incumbent Model Before (`us` / `%`) | Post-009I.6 Elem Model (`us` / `%`) | Notes (Measured vs Modeled) |
|---|---:|---:|---|
| `Q8_0` GEMM | `247,376 us` (`48.50%`) | `247,376 us` (`63.04%`) | **Dominant bottleneck (>63%)**; already batched (`4.4–5.4×` vs GEMV per 009I.5C.R) |
| `BF16` GEMM | `82,032 us` (`16.08%`) | `63,700–82,032 us` (`16.2–20.9%`) | R002 BF16 GEMM already achieves `~1.12–1.47×` kernel gain (`~18.3 ms` saved with `--gemm r002`) |
| **Elementwise + Norm (measured kernels)** | **`129,904 us` (`25.47%`)** | **`12,288 us` (`3.13%`)** | **`10.57×` faster** (`-117.6 ms` eliminated per `B=8` batch!): `silu_ffn 785->36 us`, `silu_gdn 273->22 us`, `sigmoid_mul 295->22 us`, `vecadd 130->6 us`, `rmsnorm 215/307/266->37/54/46 us` |
| `SSM / GDN` (measured kernels) | `27,984 us` (`5.49%`) | `27,984 us` (`7.13%`) | `ssm_delta 15.7 ms`, `ssm_split_l2 7.2 ms` (portable!), `ssm_conv 4.7 ms`, `gate 0.4 ms` |
| `Attn + RoPE` (measured kernels) | `20,576 us` (`4.03%`) | `20,576 us` (`5.24%`) | Scales linearly with context: grows to **`96,560 us` (`~20.6%` of post-elem `L=500` batch)** |
| `Q8_0` quantization | `2,176 us` (`0.43%`) | `2,176 us` (`0.55%`) | Already NEON |
| **Modeled 27B `L=100` Batch Total** | **`510,048 us`** | **`392,432 us` (`1.300×`)** / **`~374,100 us` w/ R002 (`~1.36×`)** | Modeled estimate combining measured 27B elementwise kernels with 009I.5C/R002 GEMM baseline |

---

## 2. Bottlenecks Eliminated vs Remaining

### Eliminated Portable Bottlenecks (009I.6 Complete)
All four remaining non-SSM, non-attention portable loops flagged in Milestone 2's operation inventory have been replaced cleanly with bit-exact ARM64 NEON implementations (`0` differing bytes across `598` Forth tests, `2,053` Python IEEE-754 binary64 checks, `33` Qwen3.5-0.8B logit cases, `5` SmolLM2 logit cases, and `50` benchmark runs):
1. `op-silu-mul` (+ contiguous `B * ff` FFN batching)
2. `op-rmsnorm` (preserving binary64 Pass 1 left-to-right sum + binary64 `sqrt`/`1/x` + single-rounding Pass 2)
3. `op-vec-add` (+ contiguous `B * d` batching)
4. `op-sigmoid-mul`

On real Qwen3.5-0.8B (`card_184`), this cuts the entire elementwise+normalization budget from **`33.51%` down to `7.91%` (`6.31×` reduction)** and increases complete-model CPU prefill throughput by **`1.430–1.469×`** (`elem_native`) and **`1.495–1.553×`** (`r002+elem_native`) — turning `0.8B` prefill from ~`180 tok/s` into **`260–279 tok/s`**.

### Remaining CPU Bottlenecks
1. **Matrix Multiplication (`~60–79%` of post-009I.6 prefill)**:
   - On 27B (`L=100`), `Q8_0` GEMM (`63%`) + `BF16` GEMM (`~16–21%`) account for **`~79%`** of prefill time.
   - `Q8_0` GEMM uses NEON batched kernels already yielding `4.4–5.4×` over sequential GEMV, with only one known shape outlier (`5120×6144` Q8_0 reported at `1.78×` opportunity in 009I.5C.R).
2. **`q35r-l2` + Split Normalization in GDN SSM (`~9.6–10.3%` on 0.8B; `~1.8%` on 27B `L=100`)**:
   - Remains portable scalar Forth (`~67 ms` on 0.8B `card_184`, `7.2 ms` per 27B `B=8` batch).
3. **Long-Context Attention (`~14.7%` on 0.8B at 328 tok; `~20.6%` modeled on 27B at `L=500`, growing super-linearly with `L`)**:
   - At `L >= 2000` (typical SillyTavern character-card roleplay history), attention becomes comparable to or exceeds residual GEMM/SSM overhead because `attn_cached` scales as `O(B * L)`.

---

## 3. Amdahl's Law Projections for Remaining CPU Work (Estimates Only)

The percentages below are **illustrative Amdahl's-law estimates** (not measured speedups):

- **Bounded Target A: Native `ssm-l2-f32` (vectorizing `q35r-l2` + `q35r-split`)**:
  - Max theoretical speedup (`∞×` on `split_l2`):
    - On **0.8B** (`~10%` of post-elem time): at most **`1.11×`** overall (~`67 ms -> ~8 ms` saves ~`59 ms` -> **`1.09×` estimated**).
    - On **27B** (`~1.8%` at `L=100`, `<1.5%` at `L=500`): at most **`1.018×`**.
  - **Verdict**: Negligible impact on 27B prompt latency (the owner's usability bottleneck); not worth an isolated CPU assignment before GPU work.
- **Bounded Target B: `5120×6144` Q8_0 GEMM Kernel Refinement (noted in 009I.5C.R)**:
  - Even if the isolated `1.78×` shape improvement on `5120×6144` (`ssm_out` / `ffn_down`-adjacent shapes, ~15–20% of 27B Q8_0 GEMM = ~10–13% of total 27B prefill) were fully realized on CPU, Amdahl's ceiling is **`~1.05–1.07×`** on overall 27B prefill (`~4.5–6%` faster).
  - Could be pursued later as a tiny bounded 1-kernel follow-up **only if** long-term CPU-only deployment requires an extra ~5%, not ahead of Metal GPU offload.
- **Long-Context Attention (`op-attn-cached`)**:
  - `attn_cached` is already natively implemented in `src/attn-cached-native.fs`; at `L=2000+` on CPU, memory bandwidth and dot-product throughput require tiling/FlashAttention-style execution — work that directly belongs in **R003 Apple Metal**, where unified-memory GPU compute has ~10–20× higher FLOP/s and ~400 GB/s bandwidth vs ~100 GB/s shared CPU DRAM.
- **Can CPU alone double (`2.0×`) clean-host Qwen3.5-0.8B / Qwen3.8-27B prefill from 009I.5C baseline without touching Q8_0 GEMM or Metal?**
  - Starting from `1.00×` incumbent: 009I.6 (`r002+elem_native`) reached **`1.495–1.553×`** (`0.8B` clean-host) and **`~1.30–1.36×`** (modeled `27B L=100`). With `~60–79%` of remaining time inside already-batched NEON GEMM kernels (`4.4–5.4×` over GEMV), reaching `2.0×` purely via remaining non-GEMM CPU code is mathematically blocked by Amdahl's Law (`1 / 0.79 = 1.27×` max even if non-GEMM dropped to zero on 27B `L=100`!). As the prompt (§16) notes, `2.0×` is a desirable milestone, **not** a mandatory gate before Metal GPU development.

---

## 4. Closure Recommendation

**Recommendation: CLOSE the current CPU optimization cycle now and proceed cleanly to R003 Apple Metal research.**

Justification against `009I.5C.R` closure criteria (`experiments/009i5cr-batched-gemm-verification/cpu-optimization-closure-criteria.md`):
1. **Validation defect fixed**: Independent W/X/Y pre/post guard verification, stack balance checks, and 7/7 negative fault-injection tests implemented (`009i6-gemm-validation-probe.fs` & `tests/r002-gemm-contract-009i5c.fs`) and committed (`4d4fe64`).
2. **Residual profile reconciled**: `009i6-prefill-profile.fs` accounted for **`99.86–99.89%`** of elapsed time and showed that Elementwise+Normalization (`33.5%` on 0.8B, `25.47%` on modeled 27B) — rather than scheduling overhead (`POOL_SYNC` = `0.7–1 us`) — was the largest remaining non-GEMM opportunity.
3. **All major portable elementwise/norm bottlenecks eliminated**: `op-rmsnorm`, `op-silu-mul`, `op-sigmoid-mul`, and `op-vec-add` now run Forth-authored ARM64 NEON with exact `0`-byte parity, reducing elementwise+norm from `33.5% -> 7.9%` (`0.8B`) and `25.5% -> 3.1%` (`27B`), yielding **`1.47–1.55×`** clean-host complete-model prefill speedup (`1.48–1.56×` server Turn 1 speedup).
4. **Diminishing CPU returns confirmed**: Remaining non-GEMM scalar Forth code (`q35r-l2`+split) represents `~1.8%` of 27B `L=100` prefill (`<=1.02×` Amdahl ceiling), while **`~79%`** (`Q8_0` + `BF16` GEMM) and growing long-context Attention (`~21%` at `L=500`, larger at `L=2000+`) will receive an order-of-magnitude larger speedup from **Apple Metal GPU compute (`R003`)** on the M3 Max's 128 GB unified memory than from further CPU micro-tuning.
