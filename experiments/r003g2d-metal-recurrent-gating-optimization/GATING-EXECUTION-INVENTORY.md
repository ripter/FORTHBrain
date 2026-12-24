# R003.G.2D — Gating Execution Inventory (Milestone 1)

Scope: the strict recurrent gating/decay/sigmoid kernels used by the
GPU-resident graph=3/graph=4 linear-attention path on Apple M3 Max.

## 1. Source trace

| Operation | Production Metal kernel | Forth encoder / call site | Native CPU incumbent contract |
|---|---|---|---|
| `sigmoid(beta_pre)` | `ssm_sigmoid_f32_exact` (archived kernel in `r003g2c.../metal/kernels.metal`; corrected + optimized in `metal/r003g2d-gate-kernels.metal`) | `metal-backend-recgating.fs :: mt-rec-encode-core` → `gx-rec-ssm-sigmoid` | `src/qwen35-recurrent.fs :: ssm-sigmoid-f32` (`1/(exp(-(double)x)+1)`, f32 RNE) |
| `softplus(alpha+dtb)*a -> g`, `exp((double)g) -> decay` | `ssm_gate_decay_f32_exact` / `ssm_gate_decay_f32_opt` | same recorder, `gx-rec-ssm-gate-decay[-opt]` | `ssm-gate-f32` (binary64 `f+`, `fdup 20e f>`, `fexp 1e f+ fln`, `f*`) + `fexp` on g |
| `decay = exp((double)g)` after `GX-TAP-SSM-G` intervention | `ssm_decay_from_g_exact` | `mt-rec-encode-core` tap branch, `gx-rec-ssm-decay-from-g` | Forth `g sf@ fexp` |
| `silu(z) * ssm_norm` (recurrent output gate) | `silu_mul_f32_exact` | `gx-rec-silu-mul` | `silu-mul-f32`; separate kernel, not changed here |
| full-attention gate sigmoid | `r4d_attn_gate_sigmoid_mul_f32_exact` | `g4-rec-gate` | native sigmoid_mul NEON; separate full-attention category |

The 18.7 % modeled decode category "recurrent gating / decay / sigmoid" is
built by the archived R003.G.1/G.2B category model from **48 calls per forward**
of each of `ssm_sigmoid_f32_exact`, `ssm_gate_decay_f32_exact`, and
`silu_mul_f32_exact` (on `value_dim=6144`, 27B); the full-attention gate is a
separate category. `ssm_decay_from_g_exact` executes only when a
`GX-TAP-SSM-G` intervention is active.

## 2. Dimensions and execution counts

| Model | Linear layers | `n_v` | `d_model` | `value_dim` | `conv_dim` | `s_k` |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 48 | 48 | 5,120 | 6,144 | 10,240 | 128 |
| Qwen3.5-0.8B | 18 | 16 | 1,024 | 2,048 | 6,144 | 128 |

* Per forward and linear layer: `B * n_v` sigmoid elements and `B * n_v`
  gate/decay elements; `B * value_dim` SiLU elements (separate kernel).
* Supported execution batches: `B = 1..32` (graph=4 effective batch 32;
  partial final prefill chunks; graph=3 also B=1..32).
* 27B decode (B=1): 48 × 48 = 2,304 gate elements + 2,304 sigmoid elements per
  forward; 48 layers × 32 × 48 = 73,728 gate elements per full B=32 prefill
  chunk.
* 0.8B decode: 18 × 16 = 288 gate elements per forward; B=32 chunk 18×32×16 =
  9,216 gate elements.
* Dispatch geometry: 1D grid `ceil(count/128)*128`, threads `(128,1,1)`;
  one dispatch per kernel per layer. graph=4 encodes all layers into one
  command buffer and one blocking wait per forward; gating kernels add no host
  round trips.
* Dependencies: `beta` sigmoid and `gate/decay` both consume pre-projection
  outputs (`PRE2` / `PRE3`) and are independent of each other. Decay feeds the
  DeltaNet recurrence (`GX-SLOT-DECAY`); the G tap is the only operation that
  recomputes decay after intervention. No cross-layer dependency; no
  cross-head communication; all elements are independent.

## 3. What the 18.7 % category actually costs (measured, 27B shape)

Fresh isolated measurements of the archived R003.G.2C production shader
(`evidence/baseline-isolated.json`, `evidence/baseline-isolated.log`):

| Kernel | B=1 median µs | B=32 median µs | Notes |
|---|---:|---:|---|
| `ssm_gate_decay_f32_exact` | 696.5 | 692.9 | 48 elements / 1536 elements per layer |
| `ssm_sigmoid_f32_exact` | 8.7 | 230.2 | B=32 straggler: 1 exact fallback in 1536 |
| `ssm_decay_from_g_exact` | 234.3 | 230.0 | tap-only in production |
| 48× gate_decay per forward | 33.4 ms | 33.3 ms | 18.7 % modeled decode share |
| 48× sigmoid per forward | 0.42 ms | 11.0 ms | B=32 includes rare 300 µs stragglers |

The gate cost is overwhelmingly **one-thread serial latency of software
binary64 exact arithmetic**, not bandwidth/occupancy: B=1 (48 elements, 1
SIMD group) and B=32 (1,536 elements, 12 groups) have the same 693–697 µs
duration. Diagnostic probes on the same inputs isolate:

| Component probe (27B B=1 / B=32) | µs | Interpretation |
|---|---:|---|
| `sd_exp_exact_hi(x)` alone | 237.2 / 233.5 | software Sd binary64 exp |
| `sd_add_ieee(exp,1)+sd_ln_exact` (softplus) | 480.5 / 476.6 | exp + add + software Sd log |
| softplus + multiply by `a` (`g`) | 479.8 / 476.7 | multiply is free relative to exp/log |
| `sd_exp_exact_hi(g_f32)` alone | 233.9 / 229.2 | software Sd binary64 exp of rounded g |
| full `ssm_gate_decay_f32_exact` | 696.5 / 692.9 | ≈ softplus (69 %) + decay exp (31 %) |

Attribution (measured probe-derived): softplus (exp + add + log) ≈ **68.9 %**,
decay exponential ≈ **31.1 %**; gate multiply/conversion/output materialization
is noise; dispatch overhead is ~5–10 µs per call and is inside the probe
separations; no fast-path fallback exists in the gate/decay kernel (it is
always exact Sd). Sigmoid's steady-state fast path is ~8–20 µs; its B=32
230 µs is dominated by a rare exact fallback thread (per-thread exact cost
~230–300 µs) triggered by the incumbent margin (`1e-11`).

Repeated computation/occupancy/register pressure are not the cause: one
element per thread, independent outputs, one wave; the dominant cost is the
serial SdDD/Sd software emulation of binary64 `exp` and `log` (plus the second
`exp` for decay) executed per element.
