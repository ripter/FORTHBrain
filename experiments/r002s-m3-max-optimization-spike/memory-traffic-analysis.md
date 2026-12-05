# Memory Traffic Analysis — R002.S

## 1. Weight traffic per generated token (27B decode)

From 009I.4A environment/analysis (verified applicable):

| Quantity | Bytes |
|---|---|
| Trunk weight bytes per token | 26,984,032,256 (~26.98 GB) |
| Decode weight bytes per token (trunk + LM head) | 29,526,829,056 (~29.53 GB) |
| Recurrent state RW per token | 301,989,888 (~302 MB) |
| Conv state RW per token | 11,796,480 (~11.8 MB) |
| Theoretical CPU DRAM floor @ 127.15 GB/s | 234.6 ms/token → 4.26 tok/s max |

**Achieved (009I.4A):** decode 812.7 ms/token @ 1 worker (36.3 GB/s = 28.6% of
ceiling) → 289.0 ms @ 6 workers (102.2 GB/s = 80.4%) → **10 workers ≈
3.65–3.69 tok/s**, i.e. ~270–275 ms/token ≈ 107–110 GB/s ≈ **~84–86% of the
measured CPU DRAM ceiling**. Fresh R002.S measurement: decode 3.70 tok/s
(≈271 ms/step), confirming ~85% of ceiling.

**Conclusion:** 27B single-token decode is primarily **DRAM-bandwidth-bound**.
The remaining ~15% gap to the ceiling is worker tail/sync, E-core participation,
portable elementwise latency, and non-streaming access patterns. This is the
dominant decode bottleneck (86.6% of decode step is weight GEMVs).

## 2. Effective bandwidth by worker count (009I.4A memory-bandwidth-results.json)

| Threads | Median GB/s (2 GiB probe) |
|---|---|
| 1 | 90.95 |
| 2 | 123.45 |
| 4 | 126.08 |
| 6 | 125.31 |
| 8 | 126.37 |
| 10 | **127.15** |
| 12 | 125.37 |
| 16 | 122.72 |

The 10-worker ceiling (127.15) is the CPU-accessible reference; adding E-core
workers beyond 10 slightly reduces aggregate bandwidth (16 workers → 122.72).

## 3. Fresh kernel-level bandwidth (R002.S, real 0.8B tensors, median 3)

| Kernel | Shape | nw=1 GB/s | nw=8 GB/s |
|---|---|---|---|
| Q8_0 ffn_gate | 3584×1024 | 62.9 | 100.0 |
| F16 attn_q | 4096×1024 | 21.3 | 108.9 |
| BF16 attn_q | 4096×1024 | 21.6 | 104.9 |

- Single-worker F16/BF16 GEMV is dramatically slower (21 GB/s) than Q8_0
  (63 GB/s) — consistent with the binary64 widening/accumulation serialization.
- At 8 workers all three reach ~100–109 GB/s, i.e. near the streaming ceiling
  for these small (≤8 MB) tensors.

## 4. Resident vs scratch memory (009I.4D memory-results.json / 27B decode run)

- Peak RSS (27B): ~29.77 GB (dominated by mmap of the 31.46 GB GGUF + KV +
  recurrent state + scratch). 128 GB unified memory leaves ample headroom.
- Batch arena (B=8): 2,477,568 B (2.36 MiB) for 27B; 610,304 B (596 KiB) for
  0.8B. Batch 16 doubles this with <2.4% throughput gain.
- Recurrent state: 301,989,888 B RW per token (48 recurrent layers); conv
  state 11,796,480 B. These are small vs weights but add ~1.4% memory traffic.
- No duplicate weight buffers: weights are read-only mmap, converted values
  (e.g., Q8_0 block scales, widened BF16 rows) are not persisted.

## 5. Avoidable traffic opportunities (candidate E evidence)

| Item | Status | Opportunity |
|---|---|---|
| Weight repacking | None at inference (weights used in native layout) | Keep; any repack must prove complete-model benefit |
| Duplicate weight buffers | None observed | — |
| Activation copies | Elementwise ops read+write separate buffers (silu-mul: gate/up/dst) | Fusion (candidate D) can remove intermediate round-trips |
| Q8_0 activation prep | Per-token quantize of x (op-quant-q8_0) is 0.07% of decode — negligible | Prefill: batch quantize already amortized |
| BF16/F16 conversion | Re-widened per row per call | Reuse converted rows across tokens in batched GEMM (already MR×NR); wider reuse must not blow memory |
| Worker-local scratch | Small per-token scratch; no overflow observed | — |
| Cache-unfriendly traversal | Weight rows streamed once per token; no re-read within a token | Row fusion reduces per-row instruction overhead, not bytes |
| LM head (vocab 248,320) | ~2.67 GB per token projection | Same bandwidth-bound class |

**Key distinction:** reducing *memory traffic* (bytes moved) and reducing
*resident memory* (RSS) are different objectives. Decode improvements must cut
bytes/token or raise achieved % of the DRAM ceiling; the model size already
forces ~29.5 GB/token read, so the ceiling analysis (4.26 tok/s theoretical)
bounds the upside of any decode optimization to ~1.15× of current 3.70 tok/s
**unless effective bandwidth itself improves** (better access patterns,
prefetch, higher % of ceiling).

## 6. Summary

- Decode: bandwidth-bound at ~85% of the 127 GB/s CPU DRAM ceiling; max
  realistic decode upside ≈ 4.1–4.3 tok/s (100% ceiling, no other overhead).
- Prefill: batched GEMM amortizes weight reads across B tokens (effective
  logical bandwidth > physical), so elementwise/normalization portable work
  dominates (28% 27B / 55% 0.8B of batched prefill time).
- Memory headroom is ample (128 GB vs ~30 GB working set); scratch is small.
