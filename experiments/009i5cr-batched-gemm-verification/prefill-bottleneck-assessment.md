# 009I.5C.R — Qwen3.8-27B Prefill Bottleneck Assessment

## 1. What this assessment is and is not

**It is** a bottom-up model of Qwen3.8-27B batched prefill built from:

- per-operation costs measured on this host with the **real production dispatch
  paths** (pooled, `nw = 10`, `B = 8`) on synthetic buffers at the **exact 27B
  tensor shapes** (`probes/cost-probe.fs`, `probes/lmhead-probe.fs`);
- the **GGUF header tensor inventory** (`probes/gguf_inventory.py`, header only —
  no tensor data read);
- the archived clean-host reference total from 009I.4D.

**It is not** a measured end-to-end 27B prefill. The 27B model was **not loaded**,
because an owner-operated `llama-server` held ~54 GB resident and loading a
31.46 GB model would have risked material interference with the owner's workload
(AGENTS.md host-resource discipline). The resulting uncertainty is stated in §6.

Every number below is either a **measured per-operation cost** or a **labelled
model output**. Nothing is presented as a measured end-to-end result.

## 2. Architecture and tensor inventory

From the GGUF header (`data/tensor-inventory-27b-summary.json`):

| Property | Value |
|---|---|
| Trunk layers | 64 |
| Gated DeltaNet (recurrent) layers | 48 |
| Full-attention layers | 16 |
| MTP/nextn layers (not executed) | 1 |
| `embedding_length` | 5120 |
| `feed_forward_length` | 17408 |
| `attention.head_count` / `head_count_kv` | 24 / 4 |
| `attention.key_length` / `value_length` | 256 / 256 |
| `ssm.inner_size` / `state_size` / `group_count` / `time_step_rank` / `conv_kernel` | 6144 / 128 / 16 / 48 / 4 |
| `full_attention_interval` | 4 |
| `rope.dimension_count` | 64 |

Tensor counts and bytes:

| Type | Tensors | Bytes (GiB) |
|---|---|---|
| Q8_0 | 453 | 24.487 |
| BF16 | 53 | 4.790 |
| F32 | 360 | 0.010 |

Per-token GEMM work, derived from the shapes:

| Format | MACs per token | Share of GEMM MACs |
|---|---|---|
| Q8_0 | 23.18 G | **95.2%** |
| BF16 | 1.18 G | **4.8%** |

This confirms the 009I.5C report's Q8_0-dominance claim **quantitatively and much
more precisely than tensor counts**: Q8_0 is 95.2% of GEMM arithmetic, not merely
the majority of tensors. The report's own phrasing ("tensor counts alone do not
establish runtime proportions") is addressed by §4.

## 3. Measured per-operation costs

`nw = 10`, `B = 8`, Apple M3 Max, AC power, no concurrent owner compute load.
Medians of three blocks. Full log: `logs/cost-probe.log`.

| Operation | Shape | us per `B = 8` batch |
|---|---|---|
| Q8_0 GEMM | `M=17408 K=5120` (ffn_gate, ffn_up) | 927 |
| Q8_0 GEMM | `M=5120 K=17408` (ffn_down) | 995 |
| Q8_0 GEMM | `M=10240 K=5120` (attn_qkv) | 547 |
| Q8_0 GEMM | `M=6144 K=5120` (attn_gate) | 330 |
| Q8_0 GEMM | `M=5120 K=6144` (ssm_out, attn_output) | 324 |
| Q8_0 GEMM | `M=48 K=5120` (ssm_alpha, ssm_beta) | 23 |
| BF16 GEMM (incumbent) | `M=12288 K=5120` (attn_q) | 4,399 |
| BF16 GEMM (incumbent) | `M=1024 K=5120` (attn_k, attn_v) | 364 |
| BF16 GEMM (r002) | `M=12288 K=5120` | 3,925 |
| BF16 GEMM (r002) | `M=1024 K=5120` | 256 |
| Q8_0 activation quantization | `K=5120` | 6 |
| Q8_0 activation quantization | `K=6144` | 8 |
| Q8_0 activation quantization | `K=17408` | 22 |
| BF16 activation prepare | `K=5120` | **0** (passthrough on the native path) |
| RMS norm | `n=5120` | 214 |
| RMS norm | `n=256` | 10 |
| RMS norm | `n=128` | 5 |
| SiLU-mul | `n=17408` | 701 |
| Vector add | `n=5120` | 130 |
| BF16 LM head | `M=248320 K=5120`, `B=1` | 20,001 |
| BF16 LM head | `M=248320 K=5120`, `B=8` | 86,337 |

## 4. Prefill profile (model, per `B = 8` batch)

Per-batch totals computed from the per-layer composition
(48 GDN layers, 16 full-attention layers):

| Component | us / batch | Share of 009I.4D reference total |
|---|---|---|
| **Q8_0 GEMM** | **247,376** | **43.6%** |
| **BF16/FP16 GEMM** | **82,032** | **14.4%** |
| SiLU gated elementwise | 44,864 | 7.9% |
| RMS normalization | 27,952 | 4.9% |
| Vector add (residual) | 16,640 | 2.9% |
| Activation quantization | 3,840 | 0.7% |
| **Measured component total** | **422,704** | **74.4%** |
| **Unmeasured residual** | **145,296** | **25.6%** |
| Reference total (009I.4D, 71 ms/token × 8) | 568,000 | 100% |

With the R002 GEMM substitution the BF16/FP16 component falls to `70,992 us`,
giving a measured-component total of `411,664 us` and a component-level speedup of
**1.0268×**. This matches both the independently measured clean-host 0.8B
end-to-end gain (`1.036×`) and the archived 27B server gain (`+0.8%` to `+3.5%`).
Three independent lines now agree.

### 4.1 Elementwise and normalization operations

`op-rmsnorm`, `op-silu-mul` and `op-sigmoid-mul` are bound to **portable Forth**
implementations (`rms-norm-f32`, `silu-mul-f32`, `sigmoid-mul-f32` in
`src/nn-ops.fs`). `backends/apple-arm64/backend.fs` does **not** rebind them.

Measured cost per element:

| Operation | ns/element | Implied cycles/element at ~4 GHz |
|---|---|---|
| RMS norm (`n=5120`) | 5.2 | ~21 |
| SiLU-mul (`n=17408`) | 5.0 | ~20 |

These are **unvectorized and single-threaded**. They run serially alongside the
10-worker GEMMs and are therefore a serialized Amdahl bottleneck.

Note that the 009I.4D archive's elementwise figures (`silu-mul-f32 ~11.5 ms/tok`,
`rms-norm-f32 ~6.3 ms/tok`, `vec-add-f32 ~2.1 ms/tok`) are **stale by roughly two
orders of magnitude** relative to this host's measurements (`87.6 us/tok`,
`26.8 us/tok`, `16.3 us/tok`). The 009I.4D figures were almost certainly taken
under the binary64 `precision` profile and/or under load. They should not be used
for planning.

### 4.2 The LM head is not a prefill cost

`q35m-prefill-batched` calls `q35m-logits` exactly **once per prefill**, and
`q35m-logits` dispatches a `B = 1` GEMV (`src/qwen35-model.fs:609-616`). The
27B BF16 LM head therefore costs ~20.0 ms **per prefill**, not per batch — about
`0.14%` of a 169-token prefill. It is not a material target.

### 4.3 Activation quantization

`3,840 us` per batch = `0.7%`. The same post-norm activation vector is
re-quantized for each Q8_0 GEMM that consumes it (up to 4 times per GDN layer at
`K = 5120`). Caching would save at most ~0.35%. **Not worth pursuing.**

## 5. Q8_0 batching: is prefill genuinely batched?

**Yes, for the dominant shapes — but one shape is a clear outlier.**

| Shape | Batched us/token | GEMV us/token | Per-token speedup vs GEMV |
|---|---|---|---|
| `ffn_gate` `17408×5120` | 115.9 | 629.0 | **5.43×** |
| `ffn_up` `17408×5120` | 115.9 | 629.0 | **5.43×** |
| `ffn_down` `5120×17408` | 124.4 | 654.0 | **5.26×** |
| `attn_qkv` `10240×5120` | 68.4 | 301.0 | **4.40×** |
| `ssm_out` / `attn_output` `5120×6144` | 40.5 | 72.0 | **1.78×** |

The existing Q8_0 batched path genuinely reuses weights across input tokens:
at the FFN shapes, eight tokens cost `927 us` where eight sequential GEMVs would
cost `5,032 us`. **A new native Q8_0 batched implementation is not needed to
obtain batching; it already exists.**

The weak spot is `5120 × 6144`, used by `ssm_out` (48 GDN layers) and
`attn_output` (16 full-attention layers) — **64 calls per token-batch**, achieving
only `1.78×` per-token efficiency. That is the clearest remaining inefficiency in
the existing Q8_0 batched path.

### 5.1 Headroom in the existing Q8_0 kernel

At `B = 8`, `M = 17408`, `K = 5120`:

- **Bandwidth:** `94.7 MB / 927 us = 102 GB/s` against an M3 Max DRAM bandwidth of
  roughly `400 GB/s` → **not bandwidth-bound** (26% of peak).
- **Compute:** `713.8 M MACs / 927 us = 770 GMAC/s` against a 10-worker SDOT
  ceiling of roughly `2.6 TMAC/s` → **~30% of the compute ceiling**.

Aggregated across the whole prefill, `24.6 GB` of Q8_0 weights are streamed per
batch: `24.6 GB / 400 GB/s = 61.5 ms` DRAM floor versus `247 ms` measured, i.e.
**4× above the bandwidth floor**. The prefill is compute-bound at the current
kernel efficiency, not DRAM-bound.

This means a better Q8_0 kernel has real headroom, but realizing it requires new
kernel work (blocking, prefetch, better SDOT scheduling), not a change of
algorithm.

## 6. The unmeasured residual (25.6%)

| Item | Status |
|---|---|
| Gated DeltaNet recurrent computation (conv1d, delta-rule state update, gating) | **Not measured** |
| Cached causal GQA attention (16 full-attention layers) | **Not measured** |
| RoPE and position-related computation | **Not measured** |
| `sigmoid-mul` gating in the GDN path | **Not measured** |
| Worker synchronization and dispatch overhead beyond the isolated GEMM timings | **Not measured** |
| Memory copying and temporary buffers | **Not measured** |

`145,296 us` per batch under the 009I.4D clean-host reference (`25.6%`);
`256,496 us` (`37.8%`) under the load-contaminated 009I.5C server reference. The
true value is most likely near the 009I.4D figure, because the 009I.4D measurement
was taken on a clean host and its elementwise component, though stale, is the only
component it measured.

**This is the single largest gap in the current understanding of 27B prefill.**
It is 1.8× larger than the BF16/FP16 GEMM share and 3.3× larger than the SiLU
share. Any plan that reaches for a 2× throughput milestone without measuring it is
speculating.

### 6.1 Short-prompt versus long-context behaviour

The residual is **not** context-length-independent:

- The **GDN recurrent** component is O(context) in state traffic but O(1) in
  attention, so it dominates at short prompts.
- The **cached causal GQA attention** component grows with context length. The
  009I.4D `remaining-limitations.md` already flags single-threaded cached attention
  becoming noticeable at `L >= 2048`, and 009I.4A records the same.
- The **GEMM** components are context-independent at fixed `B`.

Therefore the shares in §4 are valid for a representative ~170–250-token
character-card prompt at `B = 8`. At 2,000–4,000 tokens the attention share will
rise and the GEMM shares will fall. **Do not extrapolate §4 to long context.**

## 7. Optimization target ranking

| Rank | Target | Measured share | Why |
|---|---|---|---|
| 1 | **Q8_0 batched GEMM efficiency** | **43.6%** | Largest single component by a wide margin; 4× above the DRAM floor and ~30% of the SDOT compute ceiling; one shape (`5120×6144`) is only 1.78× efficient versus GEMV |
| 2 | **Unmeasured residual (GDN + attention + RoPE + sync)** | **25.6%** | Second largest, and entirely uncharacterized. Cannot be targeted until measured |
| 3 | **BF16/FP16 GEMM** | **14.4%** | Already improved by 009I.5C (`1.0268×` component speedup); `attn_q` at `1.121×` is near its limit on this hardware |
| 4 | **SiLU gated elementwise** | **7.9%** | Portable single-threaded Forth; a NEON implementation plus batch parallelization is low-risk and well-understood |
| 5 | **RMS normalization** | **4.9%** | Same as above |
| 6 | **Vector add (residual)** | **2.9%** | Same as above |
| 7 | Activation quantization | 0.7% | Not worth pursuing |
| 8 | BF16 LM head | ~0.14% per prefill | Not worth pursuing |

## 8. Answers to the assignment's specific questions

### A. Native Q8_0 batched GEMM

- **Is current Q8_0 prefill genuinely batched?** Yes. 4.4–5.4× per-token efficiency
  versus GEMV at the dominant shapes (§5).
- **Does it efficiently reuse weights across input tokens?** Yes at the FFN/qkv
  shapes; weakly at `5120 × 6144` (`1.78×`).
- **Could a new native batched implementation materially improve performance?**
  Plausibly, but not because batching is missing. The existing kernel runs at
  ~30% of the 10-worker SDOT ceiling and 4× above the DRAM floor, so there is
  headroom — but capturing it means a better kernel, not a batched one. The
  specific, evidence-backed opportunity is the `5120 × 6144` shape.
- **Should previously rejected Q8_0 decode candidates be reconsidered?** The
  rejection reasons for decode (B=1) candidates do not transfer to batched
  prefill, and this assessment does not rely on them. But the measured evidence
  shows the *batching* question is already settled; only kernel efficiency
  remains.

### B. Native elementwise and normalization

- **Which operations merit native implementations?** `op-rmsnorm`,
  `op-silu-mul` and `op-sigmoid-mul` — all three are portable Forth and are not
  rebound by the native backend (§4.1). `vec-add-f32` is a smaller fourth target.
- **Opportunities to reduce repeated memory traversal and temporary allocations
  while preserving numerical semantics?** Yes: the current batch loop calls each
  elementwise op once per token, traversing the same buffers `B` times
  single-threaded. A batched NEON implementation that processes all `B` tokens in
  one pass, optionally partitioned across the existing worker pool, would reduce
  both traversal count and serialization. Numerical semantics are preserved
  trivially because these ops are elementwise and independent across tokens.
- **Measured share:** `15.7%` combined (SiLU 7.9% + RMS 4.9% + vec-add 2.9%).

### C. Recurrent computation and attention

- **Are these material bottlenecks at representative context lengths?** They are
  inside the `25.6%` unmeasured residual, which is the second-largest bucket. At
  ~170–250-token prompts the GDN recurrent part likely dominates that bucket; at
  longer contexts the attention part grows.
- **Short-prompt versus longer-context performance:** §6.1. The §4 shares are
  short-prompt shares and must not be extrapolated.
- **Should substantial architecture work be recommended?** **No.** The residual is
  unmeasured. The correct next step is a bounded measurement, not an architecture
  change. Recommending GDN or attention restructuring on the present evidence
  would be speculative.

## 9. What would most improve this assessment

A bounded profiling experiment that measures the residual directly. Two viable
approaches:

1. **Instrumented 0.8B run** — wrap the elementwise, attention and recurrent
   boundaries with timers in an isolated workspace and run a real 0.8B prefill.
   This assignment attempted a contract-level timing proxy
   (`probes/gemm-share-08b.fs`); invocation counting worked (11,316 F16 GEMM
   dispatch calls in a 185-token `B = 8` prefill) but the per-call `utime` delta
   returned zero, so it was not completed. A different timer or a
   `q35r-block-batch-inner` / `op-attn-cached` wrapper would likely work.
2. **27B run on a quiet host** — when the owner's `llama-server` is not resident,
   load the 27B model and time the same boundaries directly. This removes the
   model uncertainty entirely.

Both belong in the next assignment, not this one.
