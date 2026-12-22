# R003.F.4D → R003.F.4G Handoff

## State delivered

- Production graph=4 (`FORTHBRAIN_METAL_GRAPH=4`/`attn`/`attn-full`/
  `full-attention`, `METAL_GRAPH=4`, CLI `/graph 4`, server `--graph 4`)
  executes strict exact full attention and persistent KV-cache updates
  GPU-resident on Apple M3 Max, on top of the existing graph=3 connected
  residual/RMSNorm/Conv1D/Gated DeltaNet path.
- Forth owns selection, eligibility, command-buffer scheduling, per-context
  KV ownership, taps, fallback, resets, lifecycle and diagnostics; kernels
  are MSL and `bridge.m` remains thin Objective-C interop.
- Thin numerical contract: exact IEEE f32/binary64 software arithmetic with a
  guarded normal-domain hardware-fma fast path; exact macOS libm exp port; exact
  Gforth-compatible softmax; exact native-ordered scores/Vsum/gate; exact
  bit-copy KV storage. Qualified 21 kernel fixtures + negative controls and
  17 whole-model cases per model (0.8B + 27B, 248,320 logits each) with zero
  differences; persistent KV/conv/rec state comparisons zero differences.
- Per-context KV buffers and ownership (`INVALID/CPU/GPU/BOTH`), bounded
  reset, invalidation, independent contexts and fault cleanup: 58/58 state-unit
  checks, tap/custom non-bypass tests and full fault/cancellation/lifecycle
  scripts on both models.
- Real 27B CLI and OpenAI-compatible server demos (health, models,
  non-streaming, SSE streaming, incremental prefix reuse, edited history,
  cancellation/recovery, clean shutdown) archived in `evidence/cli-server/`.
- Bounded 3-rep rotated benchmark campaign on 27B CPU R002 vs graph=3 vs
  graph=4 (55/166/547/1352 tokens) and 0.8B bounded workloads, independent
  recalculation, raw structured evidence, performance comparison chart and
  sync-history progression chart; historical R003.F.3B llama.cpp numbers
  verified and kept clearly labelled as not re-run.
- Defaults preserved: ordinary CPU remains the non-Metal default; graph=2
  remains the Metal default; graph=4 is explicit opt-in. Graph=3 remains
  opt-in. No approximate tier or reduced KV precision was introduced.

## Recommended next work (not authorized/done here)

1. **Graph=4 performance optimization:** profile strict attention kernels
   (scores/Vsum FMA chains, exact exp/softmax normalization, sigmoid gate) and
   the remaining graph=3 recurrent GPU cost; investigate lower-overhead exact
   arithmetic/fused kernels. Compare against the graph=3/graph=2/CPU medians in
   `PROFILE-ANALYSIS.md`; do not relax exactness or reduced KV precision.
2. **0.8B full-attention coverage:** the three F16 Q/K full-attention blocks
   fall back to CPU. Add a qualified exact F16 projection path (or a certified
   conversion route) if GPU coverage on 0.8B is desired; until then report
   `attn_fallbacks` honestly and do not claim full 0.8B GPU attention.
3. **Attention kernel fusion:** merging score/softmax/Vsum stages or reducing
   scalar thread serialization may improve long-context scaling; re-run
   `run_kernel_qualification.py` and whole-model 27B/0.8B gates for any change.
4. **GPU-generation coverage:** the arithmetic probe/exact kernels are
   certified only on Apple M3 Max; untested Apple GPU generations must re-probe
   and re-qualify before claiming certified paths.
5. **Deployment memory/latency:** measure steady-state memory and long-context
   serving behavior in the actual target deployment, especially with
   owner-operated background workloads present; observed host RSS/RSS-change
   and swap/load conditions should be recorded with any published claim.
6. Keep graph=2 as the Metal default until an exact graph=4 path demonstrates a
   clear measured win without weakening correctness/lifecycle/programmability
   gates. Do not promote historical llama.cpp context numbers to current claims.
