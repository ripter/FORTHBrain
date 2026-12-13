# 009I.6.R — CPU Optimization Closure Assessment

**Model used for this review:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no
Claude/Anthropic model or subagent.

## 1. Closure criteria from 009I.5C.R

| Criterion | Status | Basis |
|---|---|---|
| **C1** — prefill profile measured, not modelled | **Met for Qwen3.5-0.8B; partially met for Qwen3.8-27B** | 0.8B: instrumented end-to-end profile, 99.86–99.89 % of time accounted (009I.6, archived; not re-run here). 27B: the per-component composition was measured on synthetic buffers at exact 27B shapes and combined with the 009I.5C.R GEMM budget; this review measured the real 27B end-to-end totals and the end-to-end effect of the elementwise replacement (1.25–1.35× measured versus 1.30× modelled), which is consistent with the modelled 25.5 % elementwise share. An instrumented real-27B per-component profile was not run. |
| **C2** — elementwise/normalization work done, byte-identical, 0.8B logit equivalence across `B` and `nw` | **Met; independently verified** | `numerical-contract-review.md`; 33/33 (0.8B), 5/5 (SmolLM2), 14/14 (27B, two runs) complete-logit cases with 0 differing bytes. |
| **C3** — reliable warm, load-free baseline with `n ≥ 5`, min/median/max, throughput distinguished from elapsed time | **Met** | 0.8B: 5 repetitions (archived and this review). 27B: run B has 5 repetitions per configuration on both prompts with min/median/max/CV and TTFT. Throughput and elapsed time are reported separately throughout. |
| **C4** — every opt-in optimization justified by a measured end-to-end gain, or documented as available | **Met** | `--elem native`: 1.45–1.49× (0.8B) and 1.25–1.35× (27B) prefill. `--gemm r002`: 1.015× alone on the 0.8B; +0.8–5.0 % on top of native elementwise. `--strict`: +3 % decode on the 0.8B; not measured on the 27B, so it is documented as available and not recommended. Defaults unchanged. |
| **C5** — numerical evidence base sound; no weakened contract; negative self-tests | **Met; independently verified** | `gemm-validation-review.md`; `numerical-contract-review.md` (598 + 106-case adversarial checks, 21 negative injections re-run). |
| **C6** — known limitations recorded | **Met** | §5 and the findings in this archive. |
| Stop conditions | **None triggered** | The measured share agrees with the model within 2 % (run A); two consecutive assignments without a clean-host gain did not occur (009I.5C clean-host 1.036×, then 009I.6 1.47×); no contract was weakened. |

## 2. Verified native operations at HEAD

| Operation | Native word(s) | Verification |
|---|---|---|
| RMS normalization | `rms-norm-f32-forth-neon` | 0-byte parity; adversarial left-to-right binary64 reduction checks |
| SiLU-gated multiply | `silu-mul-f32-forth-neon`, `pool-silu-mul` | 0-byte parity; `ELEM-EXP-POOL-MIN` boundary cases |
| Sigmoid-gated multiply | `sigmoid-mul-f32-forth-neon`, `pool-sigmoid-mul` | 0-byte parity |
| Vector addition | `vec-add-f32-forth-neon` (`pool-vec-add` available, unbound) | 0-byte parity |
| Q8_0 / Q4_0 / Q4_1 GEMV, F16 / BF16 GEMV, Q8_0 quantization | `gemv-*-forth-fused2`, `quantize-f32>q8_0-forth-neon`, … | 009I.5A–009I.5B, 009I.4D archives |
| Batched GEMM (Q8_0 SDOT, F16/BF16) | `gemm-*-forth-neon` | 009I.4D; corrected harness (7,628 cases) |
| R002 BF16/FP16 batched GEMM (opt-in `--gemm r002`) | `r002-gemm-*-forth-neon` | corrected harness; complete-logit parity |
| R002 strict-parity GEMV (opt-in `--strict`) | `r002-strict-*-forth-neon` | 009I.5B, 009I.5B.R |
| Cached attention, Gated DeltaNet delta, causal conv | `attn-cached`, `ssm-delta`, `ssm-conv` | 009H.1, 009I.4D archives |

## 3. Remaining portable operations

| Operation | Location | Share of post-009I.6 prefill (0.8B, measured) | Share of a 27B `B=8`, `L=100` batch (modelled) |
|---|---|---|---|
| `q35r-l2` and split normalization (Gated DeltaNet) | `src/qwen35-recurrent.fs` | 9.6–10.2 % (≈67 ms of ≈696 ms) | ≈1.8 % (7.2 ms of ≈392 ms) |
| `softmax-f32` inside cached attention | `src/attn-cached-native.fs` | part of attention: 9.1 % at 185 tokens, 14.7 % at 328 tokens | part of attention: 5.2 % at `L=100`, ≈20.6 % at `L=500` |
| `rope-norm-f32` | `src/nn-ops.fs` | 0.46 % (pre-009I.6 profile) | 0.25 % |
| `op-ssm-gate`, `op-ssm-sigmoid`, SSM `exp` | `src/qwen35-recurrent.fs` | 0.15 % + 0.03 % | ≈0.1 % |
| Embedding lookup, tokenizer, sampling | engine | not separately profiled | — |

## 4. Deferred Q8_0 research opportunities

* **The `5120 × 6144` Q8_0 shape** (`ssm_out` on 48 GDN layers, `attn_output` on 16 attention
  layers) achieves only 1.78× per-token efficiency against GEMV, versus 4.4–5.4× at the FFN and
  QKV shapes (009I.5C.R). 009I.6 estimated an Amdahl ceiling of 1.05–1.07× on 27B prefill for a
  full fix. It is a kernel-efficiency problem on an already-batched, already-SDOT, already-pooled
  kernel with a high numerical risk (any reduction-tree change requires full `TIER-FUSED2`
  re-qualification).
* **R002.C candidates not integrated:** `q8.r002.f2_prfm` (qualified, pending one measurement),
  SMMLA (rejection retained), rowloop-parity Q8_0 kernels (not recommended).
* Q8_0 GEMM remains the largest single CPU cost (≈63 % of the modelled post-009I.6 27B batch),
  which is an argument for GPU offload rather than for further CPU kernel work.

## 5. Remaining runtime stability issues

1. Historical intermittent worker-slice mismatch (unresolved; no reproducer).
2. Historical wider-module native-loading failure inside `libcc` (unresolved; avoided by
   running from the repository root).
3. A cold `libcc` cache can leave ambient stack garbage at `require` time (test hygiene; the
   durable test scripts purge both stacks).
4. The pooled elementwise wrappers are not reentrant (protected by the non-reentrant pool lock).
5. The native loader does not fall back to portable when the binding libraries cannot be linked
   (`developer-preview-readiness.md` RB-1).
6. The SmolLM2 strict/gemm-only server path created by the 009I.6 loader change has no test.
7. Benchmark sensitivity to host memory state: after a 55.8 GB process the native 27B
   configurations ran 4–5 % slower in the next run.

## 6. Model-specific performance limitations

| Model | Limitation |
|---|---|
| Qwen3.8-27B | Text trunk only (no MTP, no vision). Prefill 13.6–13.9 tok/s (incumbent) and 17.1–18.9 tok/s (native elementwise, with or without `--gemm r002`); generation 3.7–4.1 tok/s; multi-thousand-token prompts take minutes. |
| Qwen3.5-0.8B | Prefill 171–177 tok/s (incumbent) and 249–276 tok/s (native); decode 70–83 tok/s. Still far behind `llama.cpp` on this model (historical 627 tok/s prefill, 83 tok/s decode). |
| SmolLM2-135M | No batched prefill; native elementwise speed not measured. |
| All | Attention cost grows with context (0.8B: 14.7 % at 328 tokens; 27B: ≈21 % modelled at `L=500`). Portable execution is much slower than native. |

## 7. Measured versus modelled bottlenecks (27B, `B=8`, `nw=10`)

| Category | Post-009I.6 modelled share (`L=100`) | Status |
|---|---:|---|
| Q8_0 GEMM | 63.0 % | modelled (009I.5C.R measurements + 009I.6 reconciliation) |
| BF16 GEMM | 16–21 % | modelled; R002 kernels measured in isolation |
| Elementwise + normalization | 3.1 % | modelled; end-to-end effect now measured (1.25–1.35×) |
| Gated DeltaNet | 7.1 % | modelled from exact-shape measurements |
| Attention + RoPE | 5.2 % (≈20.6 % at `L=500`) | modelled from exact-shape measurements |
| Q8_0 activation quantization | 0.55 % | modelled |
| **Batch total** | **≈392 ms** | the end-to-end totals for the W3 and card prompts are now measured (`qwen27b-qualification.md`); the per-category split is not. |

## 8. Recommendation

**Close the current CPU optimization cycle.**

* No material correctness, dispatch or lifecycle defect is open (CPU implementation assessment
  **A** in `REPORT.md`).
* The remaining CPU opportunities are bounded by Amdahl estimates at ≤1.02× (native SSM L2) and
  ≤1.05–1.07× (Q8_0 weak shape), both with numerical risk, while the dominant remaining costs
  (Q8_0 and BF16 GEMM ≈79 % of a 27B batch, attention at long context) are the natural targets
  of GPU work.
* Two measured facts support closure: the 0.8B prefill improved 1.45–1.49× and the real 27B
  prefill improved 1.25–1.35× with bit-identical output.

**Recorded caveat.** C1 is met for the 27B only in the sense of "exact-shape component
measurements plus measured end-to-end totals". A fully instrumented real-27B per-component
profile would be a bounded follow-up if the owner wants it; it is not a reason to keep the
cycle open.

**Intended sequence after closure:** public developer preview preparation (011A) → independent
release readiness review → owner-authorized publication → community announcements → R003 Apple
Metal research → broader model and architecture support.
