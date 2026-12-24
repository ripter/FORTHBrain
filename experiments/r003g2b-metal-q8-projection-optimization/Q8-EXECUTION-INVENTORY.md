# R003.G.2B — Q8_0 Execution Inventory

Evidence: `evidence/model-inventory.json`, `evidence/model-inventory.log`,
`evidence/baseline-q8.json`, `evidence/final-isolated-bench.json`,
`evidence/profile/profile-categories.json` (current R003.G.2B profile logs under
`evidence/profile/`). Logical bytes are derived from kernel access patterns /
GGUF metadata; they are **not** hardware DRAM counters.

## 1. Supported model Q8_0 projection shapes

The inventory counts one invocation per trunk Q8_0 tensor per ordinary forward
pass; production KPROF counts in R003.G.1 confirmed 448 Q8 projections per 27B
decode forward and 93 per 0.8B forward (full Q8-eligible path).

### Qwen3.8-27B (`Qwen3.8-27B-UD-Q8_K_XL.gguf`, 31,457,991,680 bytes)

| Tensor shape family | Calls/forward | M×K | Blocks/row (`K/32`) | Weight bytes/tensor | Logical weight bytes/forward | Logical FLOPs/forward |
|---|---:|---|---:|---:|---:|---:|
| `ffn_down` | 64 | 5120×17408 | 544 | 94,699,520 | 6,060,769,280 | 11,388,354,560 |
| `ffn_up` | 64 | 17408×5120 | 160 | 94,699,520 | 6,060,769,280 | 11,388,354,560 |
| `ffn_gate` | 64 | 17408×5120 | 160 | 94,699,520 | 6,060,769,280 | 11,388,354,560 |
| `attn_qkv` (linear) | 48 | 10240×5120 | 160 | 55,705,600 | 2,673,868,800 | 5,033,164,800 |
| `attn_gate` (linear) | 48 | 6144×5120 | 160 | 33,423,360 | 1,604,321,280 | 3,019,906,560 |
| `ssm_out` (linear) | 48 | 5120×6144 | 192 | 33,423,360 | 1,604,321,280 | 3,019,906,560 |
| `attn_output` (full) | 16 | 5120×6144 | 192 | 33,423,360 | 534,773,760 | 1,006,632,960 |
| `ssm_alpha` (linear) | 48 | 48×5120 | 160 | 261,120 | 12,533,760 | 23,592,960 |
| `ssm_beta` (linear) | 48 | 48×5120 | 160 | 261,120 | 12,533,760 | 23,592,960 |
| **Total** | **448** | | | | **24,624,660,480** | **46,352,302,080** |

All 453 Q8_0 tensors in the GGUF have 64-byte-aligned file offsets and
`row_bytes = 34 * (K/32)` divisible by 64 for these real K values; 64 are in
the excluded trailing MTP block (`blk.64` → 448 trunk assignments).
The 27B Q8 trunk weight bytes are 24.62 GB decimal; the other active projection
weights (BF16 Q/K/V and BF16 output) are separate categories.

### Qwen3.5-0.8B (`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`, 1,186,443,520 bytes)

| Shape family | Calls/forward | M×K | Weight bytes/call | Logical bytes/forward |
|---|---:|---|---:|---:|
| `attn_qkv` (linear) | 18 | 6144×1024 | 6,684,672 | 120,324,096 |
| `ffn_down` | 19 | 1024×3584 | 3,899,392 | 74,088,448 |
| `ffn_up` | 19 | 3584×1024 | 3,899,392 | 74,088,448 |
| `ffn_gate` | 19 | 3584×1024 | 3,899,392 | 74,088,448 |
| `attn_output` (full) | 6 | 1024×2048 | 2,228,224 | 13,369,344 |
| `attn_q` (full, Q8 subset) | 3 | 4096×1024 | 4,456,448 | 13,369,344 |
| `attn_v` (full, Q8 subset) | 6 | 512×1024 | 557,056 | 3,342,336 |
| `attn_k` (full, Q8 subset) | 3 | 512×1024 | 557,056 | 1,671,168 |
| **Total** | **93** | | | **374,341,632** |

## 2. Current production dispatch (incumbent `opt` selector)

All kernels are strict `fused2` order, compile with `fastMathEnabled = NO`,
use 2-byte-aligned `half`/`short` loads, and accumulate integer sub-dots in
32-bit signed `int`. Forth owns dispatch selection and geometry
(`mt-select-dispatch*` in `forth/metal-backend-q8opt.fs`); the Objective-C
bridge contains no Q8 arithmetic.

| Batch `B` | Kernel | Mapping | Grid `(gx,gy,sz)` | Threadgroup | SIMD groups / row | Total threads/row |
|---:|---|---|---|---:|---:|---:|
| 1 | `q8_0_projection_fused2_s32_r1` | 32 threads/row, 8 blocks (272 B) per main-loop iteration; lanes 0..7 hold 4 even/odd sub-dot accumulators; uniform `simd_shuffle_down(8/16/24)` | `(M*32, B, 1)` | `128×1×1` | 1 | 32 |
| 2–3 | `q8_0_projection_fused2_t8_r2_b8` | 8 threads / (2 rows × 8 tokens); sub8 0..3 even blocks, 4..7 odd; zero inner-loop shuffles | `(ceil(M/16)*64, ceil(B/8), 1)` | `64×1×1` | 2 per 2 rows | 4 per row/token tile |
| 4–31, and 32 outside policy | `q8_0_projection_fused2_t8_r4_b4` | 8 threads / (4 rows × 4 tokens), 16 FP32 accumulators/thread; 4× W and 4× X register reuse | `(ceil(M/32)*64, ceil(B/4), 1)` | `64×1×1` | 2 per 4 rows | 2 |
| 32, M≥1024, K≥4096 (new `q8opt` prefill policy) | `q8_0_projection_fused2_t8_r4_b8` (existing qualified kernel) | 8 threads / (4 rows × 8 tokens), 32 FP32 accumulators/thread | `(ceil(M/32)*64, ceil(B/8), 1)` | `64×1×1` | 2 per 4 rows | 2 |

`q8opt` replaces only B=1 with `q8_0_projection_fused2_s32_r1_u16` (same 32
threads/row but 16 blocks/544 B per iteration with two independent 8-block
groups and the identical ascending even/odd FMA chain); B=2..3 and B<32 remain
the incumbent kernels, and B=32 with small M (`M<1024`, e.g. 27B
`ssm_alpha/beta` M=48) or small K (`K<4096`, all 0.8B Q8 shapes) stays on
`r4_b4` because measured `r4_b8` regressed those domains.

### Resource / reuse observations

- **Threadgroup memory / scratch:** none of the incumbent or new Q8 kernels use
  threadgroup memory or barriers; all state is in registers. Register/occupancy
  counters are not exposed by non-privileged Metal tools; compile-time
  spill behavior is inferred from measured speedups/regressions (e.g. larger
  4×8 tile wins only for long K and enough threadgroups).
- **Input activation reuse:** `s32_r1`/`u16` reload the same 5–18 KB activation
  row once per output row (served by cache; not DRAM); `t8_r2_b8` reuses each
  activation block across 2 rows; `t8_r4_b4` across 4 rows and 4 tokens;
  `t8_r4_b8` across 4 rows and 8 tokens.
- **Weight reuse:** `B=1` reads each weight byte once; tiled GEMM reads weight
  block once per `MR×BT` register tile and reuses it across 4 rows × 4/8 tokens
  in registers (no global repacking, no weight copy; all weights zero-copy
  mmap-wrapped).
- **Per-token traffic:** 27B Q8 projection reads 24.625 GB logical weight bytes
  per decode token plus BF16/state/KV traffic. At a given context, Q8 weight
  traffic is independent of context length; Q8 is ~35.6% of measured decode GPU
  active at 166t under R003.G.2A profile, while prefill Q8 batched GEMM is
  ~43–45% of prefill GPU active.

## 3. Rank by actual whole-model contribution

Using the final-isolated fast-state B=1 measurements (paired grouped GPU time,
identical buffers) × per-forward call count, the **optimized** 27B decode Q8
budget is 76.45 ms/token across 448 calls (24.625 GB / 76.45 ms = 322.1 GB/s
logical):

| Rank | Shape | Calls | Optimized GPU ms/token | Share of Q8 decode time | Optimized logical GB/s |
|---:|---|---:|---:|---:|---:|
| 1 | `ffn_down` (5120×17408) | 64 | 18.69 | 24.4% | 324.3 |
| 2 | `ffn_up` (17408×5120) | 64 | 18.48 | 24.2% | 328.0 |
| 3 | `ffn_gate` (17408×5120) | 64 | 18.47 | 24.2% | 328.2 |
| 4 | `attn_qkv` (10240×5120) | 48 | 8.23 | 10.8% | 324.8 |
| 5 | `attn_gate` (6144×5120) | 48 | 5.13 | 6.7% | 312.7 |
| 6 | `ssm_out` (5120×6144) | 48 | 5.10 | 6.7% | 314.7 |
| 7 | `attn_output` (5120×6144) | 16 | 1.70 | 2.2% | 315.2 |
| 8 | `ssm_beta` (48×5120) | 48 | 0.33 | 0.4% | 38.0 |
| 9 | `ssm_alpha` (48×5120) | 48 | 0.33 | 0.4% | 38.1 |

The three FFN shapes account for **72.9%** of Q8 decode time and 73.8% of Q8
weight bytes; `attn_qkv/gate/ssm_out/attn_output` add another 26.4%. The M=48
`ssm_alpha/beta` family has high per-call latency overhead (12 threadgroups at
`tx=128`; 6.9–7.0 µs for only 261 KB) but only 0.8% of Q8 time. This ranking
(not tensor dimensions alone) drove prioritizing 27B large-shape GEMV and
B=32 large-shape GEMM.

For 0.8B B=1, final-isolated optimized weighted time is 1.282 ms/token for
300.25 MB of Q8 weights (234.3 GB/s logical), dominated by
`attn_qkv/ffn_up/ffn_gate/ffn_down`; the smaller shapes see more fixed
overhead and lower logical bandwidth (108–243 GB/s).

### Shape-specific bottlenecks

- **Large 27B B=1 GEMV:** DRAM-bandwidth-dominated; 310–328 GB/s logical in
  fast host state (368 GB/s contextual streaming read). 32-thread coalesced
  272-byte row reads; the 16-block unroll reduces loop/address overhead and
  exposes two independent block-group load chains while preserving the strict
  reduction. Remaining gap is memory access efficiency plus strict integer/
  shuffle instruction overhead (see `PERFORMANCE-ANALYSIS.md`).
- **Tiny 27B M=48 B=1:** latency/launch/threadgroup underfill dominates
  (12 threadgroups at tx=128), not bandwidth.
- **27B B=32 prefill GEMM:** compute/instruction-throughput dominated at
  ~1.6–2.0 TFLOP/s logical (32 tokens reuse weights). `r4_b8` raises
  weight/activation reuse for long-K large-M shapes; tiny M=48 and all 0.8B
  shapes are occupancy-limited and stay on `r4_b4`.
- **0.8B:** small K (1024–3584) and M; fixed overhead and short loops dominate
  (logical BW ~109–243 GB/s), and the `r4_b8` tile regresses 8–38%.

## 4. Cache and bandwidth interpretation

- Logical effective bandwidth = weight bytes / GPU kernel time. It is not
  hardware memory-controller traffic; repeated same-tensor isolated runs can
  benefit from L2 residency (especially 33 MB tensors), whereas a full decode
  forward streams 24.6 GB sequentially. Paired incumbent/optimized measurements
  use identical buffers/timing boundaries, so relative speedups remain valid.
- Client-visible synchronous command time (`command_ms`) includes encode/
  commit/wait overhead and is much larger than GPU active time for isolated
  small shapes (e.g. 0.8B tensors); it is reported separately in
  `evidence/final-isolated-bench.json`, not used as kernel bandwidth.
