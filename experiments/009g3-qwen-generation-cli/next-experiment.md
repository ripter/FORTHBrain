# Next Experiment — 009H

**Recommended scope:** native acceleration of the already-validated Qwen3.5-0.8B
path, followed by a conservative prefill/response-reconstruction improvement.

Ordered work:

1. Execution-matched NEON F16 GEMV for the tied vocabulary projection (largest
   single cost; validate top-1/top-5 and complete-model logits).
2. Execution-matched Q8_0 activation/weight GEMV for Qwen trunk and FFN shapes.
3. NEON cached GQA attention for 8/2 heads × 256 head_dim with f32 KV.
4. Vectorized RMSNorm/SiLU/sigmoid/softmax primitives, op-by-op validated.
5. Batched prefill or an engine-level prefix cache with explicit hybrid-state
   invalidation; measure prompt reconstruction separately from decoding.

Keep the portable path as the reference, preserve every existing tolerance, and
keep the 5-position acceptance run plus the 19-position sensitivity study in the
regression set. Do not attempt 27B execution, MTP/speculation, tools, vision, an API
server, or multi-model concurrency.

A quick secondary deliverable: document/verify `gforth-fast cli.fs` as the
recommended interactive entry point for Qwen and quantify the `gforth` vs
`gforth-fast` difference on a fixed one-token workload.
