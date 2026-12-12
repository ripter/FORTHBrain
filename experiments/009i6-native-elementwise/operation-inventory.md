# 009I.6 — Prefill Residual Profile & Prioritized Operation Inventory

## 1. Host & Measurement Discipline

- **Host state:** M3 Max (12 P-cores + 4 E-cores, 128 GB unified RAM), AC Power,
  `vm.swapusage = 0.00M`, load average `2.02 / 1.86 / 1.93`.
- **Owner workload gate:** Owner-operated `llama-server` PID 2062 (`Qwen4-35B-A3B-UD-Q8_K_XL`)
  held ~54 GB resident (mostly file-backed pages, idle at `0.4%` CPU). Per `AGENTS.md`
  host-resource discipline, `Qwen3.8-27B` (31.46 GB) was **not** loaded so as not
  to evict owner file-backed pages or trigger memory pressure.
- **Measurement basis:**
  1. Real full-model `Qwen3.5-0.8B-UD-Q8_K_XL` prefill (`nw=8`, `B=8`, synthetic
     Sera Voss character-card prompt 184 tokens and longer 328-token prompt,
     incumbent and `r002` GEMM). Uninstrumented vs instrumented delta = `-0.13%` to
     `+0.45%`, `unaccounted = 0.11–0.14%`, `PROF_PARITY bytes_differ = 0`.
  2. Exact `Qwen3.8-27B` synthetic-buffer residual op measurements (`nw=10`, `B=8`)
     combined with 009I.5C.R's measured 27B GEMM/quant costs.
  3. Empty-task worker-pool synchronization (`pool-dispatch-empty`): `0.695 us/call`
     at `nw=8`, `0.855 us/call` at `nw=10` (only `~0.67%` of 0.8B prefill across
     10,074 pool dispatches).

## 2. Prioritized Prefill Operation Breakdown

### A. Real `Qwen3.5-0.8B` (`nw=8`, `B=8`, 184 tokens, `incumbent` GEMM, `1,046.4 ms`)

| Rank | Category | Median `us` | Share | Implementation & Notes |
|---|---|---|---|---|
| 1 | `F16 + Q8_0 GEMM` (`f16 28.65%`, `q8 13.93%`) | 445,476 | **42.57%** | Native ARM64 pooled (`8` workers) |
| 2 | **`op-silu-mul`** (`ffn 12.52%` + `gdn 5.61%`) | 189,755 | **18.13%** | **Portable single-threaded Forth** |
| 3 | **`op-rmsnorm`** (`dm 5.06%` + `ssm 3.73%` + `qk 1.65%`) | 109,224 | **10.44%** | **Portable single-threaded Forth** |
| 4 | `ssm_split_l2` (`q35r-l2` + copies) | 69,039 | 6.60% | Portable single-threaded Forth (`ssm-l2-f32`) |
| 5 | `ssm_delta` (`op-ssm-delta`) | 64,636 | 6.18% | Native ARM64 pooled |
| 6 | `attn_cached` (`op-attn-cached`) | 51,383 | 4.91% | Native ARM64 (`8.28%` at 328 tokens) |
| 7 | `ssm_conv` (`op-ssm-conv` + hist move) | 46,054 | 4.40% | Native ARM64 pooled |
| 8 | **`vec-add-f32`** | 31,745 | **3.03%** | **Portable single-threaded Forth** |
| 9 | **`op-sigmoid-mul`** | 14,988 | **1.43%** | **Portable single-threaded Forth** |
| 10 | Remaining (`q8_quant 0.60%`, `rope 0.46%`, `lmhead 0.41%`, `copy 0.30%`, `ssm_gate 0.15%`, `kvwrite 0.04%`, `ssm_exp 0.03%`, `embed 0.01%`, `unaccounted 0.12%`) | 24,105 | 2.30% | Mixed |

**Combined Elementwise + Normalization share on real 0.8B: `345,712 us` = `33.04%`.**

### B. Reconciled `Qwen3.8-27B` `B=8` Batch Model (`nw=10`, `L=100`, `510,048 us`)

Comparing 009I.5C.R's bottom-up estimate (`15.8%` elementwise+norm, `25.6%` unmeasured residual) against our complete measurement of the residual operations (`L=100` short-prompt regime; at `L=500`, `attn_cached` rises from `4.03%` to `16.48%`):

| Rank | Category | Modeled `us/batch` | Share (`L=100`) | Status |
|---|---|---|---|---|
| 1 | `Q8_0 GEMM` | 247,376 | **48.50%** | Native ARM64+SDOT pooled (`5120×6144` is `1.78×` weak shape) |
| 2 | `BF16 GEMM` (incumbent) | 82,032 | **16.08%** | Native ARM64 pooled (`70,992 us` with `r002`) |
| 3 | **`op-silu-mul`** (`ffn 50,240` + `gdn 13,104`) | 63,344 | **12.42%** | **Candidate 1 (Target)** |
| 4 | **`op-rmsnorm`** (`dm 27,520` + `ssm 12,768` + `qk 4,912`) | 45,200 | **8.86%** | **Candidate 2 (Target)** |
| 5 | `SSM (delta 15,744 + split/l2 7,200 + conv 4,656 + gate/exp 384)` | 27,984 | 5.49% | `delta`/`conv` native pooled; `l2` portable |
| 6 | `Cached GQA Attn + RoPE` (`attn 19,600` + `rope 976`) | 20,576 | 4.03% | `attn` native (`95,584 us` / `16.48%` at `L=500`) |
| 7 | **`vec-add-f32`** | 16,640 | **3.26%** | **Candidate 3 (Target, >1.5% threshold)** |
| 8 | **`op-sigmoid-mul`** | 4,720 | **0.93%** | **Candidate 4 (Target, per §7)** |
| 9 | `Q8_0 act quant` | 2,176 | 0.43% | Native ARM64 (`<0.5%`, not pursued) |

**Key finding:** Elementwise + normalization is **25.47%** (`129,904 us/batch`) on 27B at `L=100` (not 15.8% — 009I.5C.R omitted `silu_gdn`, `rmsnorm_ssm`, `rmsnorm_qk`, and `sigmoid_mul`), and **33.04%** on real 0.8B. Since `vec-add-f32` exceeds `3%` on both models, all four operations (`op-silu-mul`, `op-rmsnorm`, `vec-add-f32`, `op-sigmoid-mul`) qualify for Forth-authored native ARM64 implementation.

---

## 3. Detailed Candidate Specifications (Section 7 Checklist)

### Candidate 1: `op-silu-mul` (`silu-mul-f32`)
1. **Portable reference:** `src/nn-ops.fs:190-196` (`silu-mul-f32`).
2. **Call sites:**
   - `src/qwen35-block.fs:900` (single-token FFN), `1044` (batched FFN `B` loop over contiguous `[B, ff]`)
   - `src/qwen35-recurrent.fs:736` (single-token GDN out-gate), `914` (batched GDN step `vd`), `971` (batched FFN `B` loop over contiguous `[B, ff]`)
   - `src/kv-cache.fs:334` (SmolLM2 cached FFN), `src/transformer-block.fs:303` (SmolLM2 batched FFN)
   - `src/act-probe.fs` (intervention hook wraps `op-silu-mul`)
3. **Input/output formats:** Contiguous IEEE binary32 arrays `gate[n]`, `up[n]`, `dst[n]`; integer `n` (`4*n` bytes).
4. **Mathematical definition:** `dst[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]`.
5. **FP evaluation order:** `g = (double)gate[i]`; `t1 = exp(-g)`; `t2 = 1.0 + t1`; `t3 = g / t2` (division, NOT reciprocal multiplication); `u = (double)up[i]`; `res = t3 * u`; store `(float)res`.
6. **Intermediate precision:** IEEE binary64 throughout (`fexp`, `f+`, `f/`, `f*`), single rounding `fcvt s, d` on store.
7. **Rounding boundaries:** `exp(-g)` is platform `libm` `exp(double)` (same `_exp` used by Gforth `fexp`); `g / (exp(-g) + 1.0)` must remain binary64 division before multiplying by `(double)up[i]`.
8. **Aliasing / in-place:** `dst == gate` and `dst == up` are safe because both `gate[i]` and `up[i]` are read before `dst[i]` is written. Arbitrary partial overlap (`dst = gate + 4`) is unsafe under multi-worker partitioning -> guard falls back to serial.
9. **Alignment:** Arbitrary 4-byte-aligned FP32 addresses (`ldr s` / `ldr q` on ARM64 handle arbitrary byte alignment; no alignment restriction needed).
10. **Vector / scalar tail:** Exact loop over `i = 0..n-1`; `n <= 0` is a no-op.
11. **Exceptional values:** Preserves IEEE-754 `NaN`, `±Inf`, `-0.0`, subnormals identically to `silu-mul-f32` (for `+Inf`, `exp(-Inf)=0`, `Inf/1=Inf`; for `-Inf`, `exp(+Inf)=+Inf`, `-Inf/Inf=NaN`).
12. **Scratch:** Zero heap, zero stack scratch (register-only save of `x19-x22`, `x30`, `d8-d9`).
13. **Production domain:** `0.8B`: `n=2816` (`ffn`), `n=2048` (`gdn`); `27B`: `n=17408` (`ffn`), `n=6144` (`gdn`), and `B*ff = 139,264` when contiguous.
14. **Acceleration mechanism:** Eliminates Gforth VM loop dispatch + stack overhead (~5 ns/elem -> ~1–2 ns/elem native `_exp` loop) AND worker-pool threading across `n` when `n` is large enough to amortize `~0.85 us` pool barrier!

### Candidate 2: `op-rmsnorm` (`rms-norm-f32`)
1. **Portable reference:** `src/nn-ops.fs:20-32` (`rms-norm-f32`).
2. **Call sites:**
   - `src/qwen35-block.fs:829, 850, 864, 894, 964, 968, 1005, 1033`
   - `src/qwen35-recurrent.fs:731, 760, 799, 912, 930, 960`
   - `src/qwen35-model.fs:602` (`q35m-final-norm`)
   - `src/kv-cache.fs:292, 326, 407`, `src/transformer-block.fs:237, 286`, `src/model-forward.fs:206`
3. **Input/output formats:** Contiguous IEEE binary32 `x[n]`, `w[n]`, `y[n]`; scalar binary64 `eps` on FP stack.
4. **Mathematical definition:** `inv_rms = 1.0 / sqrt((sum_{i=0}^{n-1} x[i]^2) / n + eps)`, `y[i] = (x[i] * inv_rms) * w[i]`.
5. **FP evaluation order:** Pass 1 sums `(double)x[i] * (double)x[i]` strictly left-to-right `i = 0..n-1` into a single binary64 accumulator `sum`. Pass 2 computes `((double)x[i] * inv_rms) * (double)w[i]` (multiplying by `inv_rms` BEFORE `w[i]`).
6. **Intermediate precision:** Binary64 throughout Pass 1, scalar `inv_rms`, and Pass 2; single `fcvt s, d` on `y[i]` store.
7. **Rounding boundaries:** Exact `fsqrt` + `fdiv` (`1.0 / sqrt(...)` — **never** `frsqrte`); sequential left-to-right `fadd` in Pass 1 (4-lane tree reduction would alter ULP rounding!).
8. **Aliasing / in-place:** `x == y` and `w == y` are **explicitly used in production** (`q35-b-q` Q/K norm at `qwen35-block.fs:963-968`, `q35m-x` final norm at `qwen35-model.fs:602`). Pass 1 completes all reads of `x` before Pass 2 writes `y`, and Pass 2 reads `x[i], w[i]` before writing `y[i]`, so `x == y` and `w == y` are 100% safe.
9. **Alignment:** Unaligned-safe ARM64 loads/stores (`min_align = 0`).
10. **Vector / scalar tail:** Pass 1 loads 4 floats via `ldr q`, widens via `fcvtl`/`fcvtl2`, squares via `fmul.2d`, and adds strictly left-to-right (`lane0, lane1, lane2, lane3`), then 1-by-1 scalar tail. Pass 2 processes 8 floats/iter (`2x ldr q`), 4-float tail, 1-float scalar tail. `n <= 0` consumes `eps` (`fdrop`) and exits.
11. **Exceptional values:** Exact match to `rms-norm-f32` (`eps = 0` with `x = 0` yields `1/0 = +Inf`, `0 * Inf = NaN`; `x = 1e20` squares to `1e40` finitely in binary64).
12. **Scratch:** Zero heap, zero stack scratch.
13. **Production domain:** `0.8B`: `n=1024`, `128`, `256`; `27B`: `n=5120`, `256`, `128`.
14. **Acceleration mechanism:** NEON SIMD in Pass 2 (`8` floats/iter) + Pass 1 (`fcvtl` + `fmul.2d`) + elimination of Forth loop overhead. Single-vector `op-rmsnorm` stays single-threaded (Pass 1 sequential reduction cannot be split without changing semantics, and `n <= 5120` is <20 us natively anyway).

### Candidate 3: `vec-add-f32` (new `Defer op-vec-add`)
1. **Portable reference:** `src/nn-ops.fs:199-204` (`vec-add-f32`).
2. **Call sites:** `src/qwen35-block.fs:890, 905, 1029, 1051`; `src/qwen35-recurrent.fs:795, 810, 956, 978`; `src/kv-cache.fs:325, 351`; `src/transformer-block.fs:280, 334`.
3. **Input/output formats:** Contiguous IEEE binary32 `a[n]`, `b[n]`, `dst[n]`.
4. **Mathematical definition:** `dst[i] = (float)((double)a[i] + (double)b[i])`.
5. **FP evaluation order:** Widen `a[i]` and `b[i]` to binary64, `fadd`, narrow once to binary32.
6. **Intermediate precision / rounding:** Binary64 addition, single rounding to binary32.
7. **Aliasing / in-place:** Safe for `dst == a` or `dst == b`.
8. **Alignment / tails:** Unaligned-safe; 8-wide NEON loop + 4-wide + 1-wide scalar tail; `n <= 0` no-op.
9. **Exceptional values:** Exact IEEE-754 `fadd.2d` / `fcvt` (`±Inf`, `-0.0`, `NaN`, subnormals).
10. **Scratch:** Zero heap/stack.
11. **Production domain:** `0.8B`: `n=1024`, `8*1024=8192`; `27B`: `n=5120`, `8*5120=40960`.
12. **Acceleration mechanism:** Pure NEON SIMD memory streaming (8 floats/iter) + optional contiguous `B * d` call in batched blocks (`40,960` floats = `491 KB` total traffic — test serial vs pooled in Step 5!).

### Candidate 4: `op-sigmoid-mul` (`sigmoid-mul-f32`)
1. **Portable reference:** `src/nn-ops.fs:131-137` (`sigmoid-mul-f32`).
2. **Call sites:** `src/qwen35-block.fs:771` (`q35-sigmoid-mul`, called at lines `885` and `983`).
3. **Input/output formats:** Contiguous IEEE binary32 `x[n]`, `gate[n]`, `dst[n]`.
4. **Mathematical definition:** `dst[i] = x[i] * (1.0 / (1.0 + exp(-gate[i])))`.
5. **FP evaluation order:** `xv = (double)x[i]`; `gv = (double)gate[i]`; `t1 = exp(-gv)`; `t2 = 1.0 + t1`; `sig = 1.0 / t2`; `res = xv * sig`; store `(float)res`.
6. **Intermediate precision / rounding / aliasing / tails / scratch:** Same as `op-silu-mul`; reads `x[i]` and `gate[i]` before writing `dst[i]`.
7. **Production domain:** `0.8B`: `n=2048` (`8*256`); `27B`: `n=6144` (`24*256`).
8. **Acceleration mechanism:** Native `_exp` loop + worker-pool dispatch if Step 5 benchmarks show pooling beats serial at `n=6144`.
