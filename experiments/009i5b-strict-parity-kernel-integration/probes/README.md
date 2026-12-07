# 009I.5B — Probes and reproduction

All probes and tools run with this environment (as the archived 009I.5A
tooling):

```
export FORTHBRAIN_LIBDIR=/Users/<user>/dev/FORTHBrain/build
export XDG_CACHE_HOME=/Users/<user>/dev/FORTHBrain/build/gforth-cache-009
export TERM=dumb            # probes only; the broad regression uses xterm-256color
export GFORTH=/Users/<user>/local/gforth-1.0.2/bin/gforth-fast
```

Build the candidate dylibs first (whole script is byte-stable for the
existing libraries):

```
sh backends/apple-arm64/build.sh
```

## Model-free probes

| Probe | What it verifies |
|---|---|
| `probes/smoke.fs` | backend load, pooled and single-worker selection, record publication (candidates in the slots, GEMM tokens unchanged, tier FUSED2), family-level gate eligibility, a real pooled dispatch with finite output, and incumbent restoration |
| `probes/invocation.fs` | the production pool wrappers execute the token installed in the pool slot: counting-proxy slots record one invocation per worker slice; slots then restored to the candidates |
| `tools/009i5b-canary.fs` | 96 edge shapes per candidate vs production fused2 with canary guards; worker invariance at nw=8/nw=10; selftests: `009I5B_SELFTEST=canary` and `009I5B_SELFTEST=numeric` must exit 1 |
| `tools/009i5b-adversarial.fs` | exact 3.875 binary64 fixture; `wrong.bf16.f32acc` control must mismatch on all rows, candidates/incumbents/portable must match exactly |

## Kernel-level A/B

```
env 009I5B_AB_ONLY=<1..11> gforth tools/009i5b-ab-bench.fs
# each comparison as its own process; default 11 rounds; more with 009I5B_AB_ROUNDS
```

Comparison index map: 1–6 BF16 (27b_attn_q nw1/nw8/nw10, 27b_output_slice
nw10, 08b_attn_q nw8/nw1); 7–11 FP16 (same family). The tool alternates
incumbent/candidate per round through the actual production op bindings and
performs a strict byte-parity self-check per comparison.

## Model-level captures and bench

```
# complete logit captures (prefill + decode), production entry points
env I5B_MODEL=08b I5B_PROMPT=w2 I5B_CFG=candidate I5B_BATCH=8 \
    I5B_OUT=$OUT ... gforth tools/009i5b-capture.fs

# ABBA complete-model timing
env I5B_MODEL=27b I5B_PROMPT=w2 I5B_TRIALS=2 I5B_GEN=8 \
    gforth tools/009i5b-model-bench.fs

# bounded 27B runner
python3 tools/run_27b_bounded.py --out $OUT
```

## State and batch-size parity

```
env TEST_STATE_CASE=cand-fresh TEST_STATE_ORDER=fresh TEST_STATE_BATCH=16 \
    REVIEW_MODEL=.../Qwen3.5-0.8B-UD-Q8_K_XL.gguf REVIEW_LARGE=0 \
    TEST_LOGITS=$OUT/case.bin gforth tests/r002-strict-state-009i5b.fs
```

Cases: `unchanged` (incumbent control), `cand-fresh` (candidate from the
start), `cand` (candidate selected mid-sequence; expects signature mismatch,
invalidated cache, refused pending continuation, full replay). The durable
suite `tests/test_009i5b_acceptance.py` runs the full matrix and compares all
captures pairwise.

## Evidence layout

- `evidence/captures/` — all complete logit vectors (0.8B capture matrix,
  27B bounded captures) and gate probes.
- `evidence/logs/` — raw tool outputs: canary, adversarial, all 11 A/B
  comparisons (plus 19-round repeats for the two nw=1 comparisons), the ABBA
  model benches, state-driver logs, invocation probes, and capture logs.
- Raw measurements are additionally preserved under `build/tmp/009i5b/`
  (disposable duplicate).