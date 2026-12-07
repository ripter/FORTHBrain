# 009I.5B — Candidate dispositions

Disposition of each authorized Step-2 candidate, decided on the measured
evidence in this archive.

## r002-bf16-f2-pw-ldnp — BF16 strict fused2 pre-widened LDNP

**Disposition: INTEGRATED.**

| Aspect | Result |
|---|---|
| Numerical contract | `FUSED2`; 96/96 canary edge cases, 0 differing bytes vs `gemv-bf16-f32-forth-fused2`; adversarial binary64 fixture exact; worker-invariant at nw=8 and nw=10 including odd M=1025 |
| Performance (vs production incumbent, paired alternating) | 27b_attn_q nw=1: 1.224–1.292 (19 rounds); nw=8: 1.081–1.164; nw=10: 1.135–1.253; 27b_output_slice nw=10: 1.147–1.228; 08b_attn_q nw=8: 1.166–1.354; nw=1: 1.188–1.197 — supported in every configuration (min > 1.0) |
| Complete-model | 0 differing logit bytes on 0.8B and 27B prefill and decode (w2 and long32); decode gains ~+1% measured; prefill at parity (GEMM-limited) |
| Restrictions | none beyond the documented contract fields; no heap, pool-safe, no alignment/K/M parity requirements |
| R002C reference | preferred BF16 GEMV candidate; the nw=1 gain is re-measured at 1.224–1.292 (R002C: 1.221–1.293) |

## r002-f16-f2-pw-ldnp — FP16 strict fused2 pre-widened LDNP

**Disposition: INTEGRATED. The outstanding performance qualification is
CLOSED.**

The R002.C gap (paired alternating A/B at `27b_attn_q nw=1`,
`27b_output_slice nw=10`, `08b_attn_q nw=8`, against the production
`gemv-f16-f32-forth-fused2` — **not** `fused4`) is closed:

| Configuration | Paired speedup (min / med / max) | Rounds |
|---|---|---:|
| 27b_attn_q nw=1 | 1.214 / 1.241 / 1.264 | 19 |
| 27b_output_slice nw=10 | 1.180 / 1.232 / 1.251 | 11 |
| 08b_attn_q nw=8 | 1.166 / 1.212 / 1.212 | 11 |
| 27b_attn_q nw=8 (production 0.8B count) | 1.079 / 1.148 / 1.207 | 11 |

Every configuration is supported beyond variability (minimum paired speedup
> 1.0). Byte parity against the production incumbent: 96/96 edge cases,
adversarial fixture exact, worker invariance at nw=8 and nw=10 including odd
M=1025. Complete-model parity: 0 differing logit bytes on both models.

## Incumbents retained

| Incumbent | Retained as | Why |
|---|---|---|
| `gemv-bf16-f32-forth-fused2` | production default binding (`forthbrain-use-native` / `forthbrain-parallel-on` / engine defaults) | the production default must not change without explicit selection; the strict selection is a deliberate configuration action with the same single-family contract |
| `gemv-f16-f32-forth-fused2` | production default binding | same; also the correct incumbent for all FP16 comparisons (R002C E3) |
| `gemm-bf16-f32-raw` / `gemm-f16-f32-raw` / `gemm-*-forth-neon` | both records' GEMM tokens | R002.C Step 2 does not change GEMM; batched prefill and the GEMV/GEMM numerical pair stay incumbent |
| Q8_0 family | untouched | no Q8_0 kernel is integrated (R002.C Step 5) |

## Not integrated (deliberately)

- `row1_8acc` / `row1_4acc` (BF16/FP16) — different accumulation tree; would
  require an explicit numerical profile; not part of Step 2.
- All Q8_0 experimental kernels — out of scope and none is fused2-parity
  unconditionally except `f2_prfm`, which shows no supported gain.
- R002 GEMM candidates (`gemm_b4_pw`, `gemm_l1tile`) — R002.C Step 3,
  explicitly out of scope for this assignment.
- SMMLA — rejected for B=1 GEMV (R002C E7).

## Way that was not taken

A silent default swap of the op bindings was rejected deliberately: R002.C
Step 2 requires selection through an explicit mechanism, the state signature
must keep reflecting the active configuration, and a documented
`forthbrain-parallel-r002-strict` / `forthbrain-use-r002-strict` selection
with the incumbent defaults intact satisfies every pinned requirement while
keeping a practical rollback path.