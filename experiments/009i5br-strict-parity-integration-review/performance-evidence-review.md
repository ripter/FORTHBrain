# 009I.5B.R — Performance evidence review

Review of the 11 archived paired kernel comparisons, the outstanding FP16
qualification, the complete-model timing evidence, and a small independent
alternating A/B reproduction.

## 1. Method review

`experiments/009i5b-strict-parity-kernel-integration/tools/009i5b-ab-bench.fs`
was read to verify the measurement method rather than to re-derive it:

- Buffers are allocated and deterministically filled **once** per comparison
  (`r002e-seed`, `r002e-fill-w-u16-finite`, `fill-x-f32`).
- A strict byte-parity self-check runs **before** timing: the incumbent and
  candidate outputs are compared and `bytes_differ` is reported
  (`009I5B_PARITY`).
- Both libcc bindings are primed on the main thread before any worker runs them
  (lines 113–116), which is required because Gforth patches `c-function` words
  lazily and that is not thread-safe.
- Both configurations are warmed up, then per round the incumbent is timed
  first and the candidate immediately after, back to back (interleaved A/B).
- **Speed-ratio calculation is correct.** Line 166 stores the per-round paired
  ratio `A_us * 1000 / B_us`, and the reported
  `paired_speedup_{min,med,max}` are the min/median/max **of those per-round
  paired ratios** (lines 172, 180–182), not a ratio of medians.
- `ranges_overlap` is `A_min <= B_max` — a conservative raw-range overlap test.
- Each comparison ran as its own process with a fresh pool (`009I5B_AB_ONLY`).
- Incumbents are the correct production fused2 pair:
  `gemv-bf16-f32-forth-fused2` and `gemv-f16-f32-forth-fused2` (lines 113, 115)
  — **not** `fused4`, per R002C E3.

## 2. Cross-validation of the 11 reported results against their raw logs

Every entry in `kernel-performance-results.json` was re-checked field by field
against the corresponding indexed raw log in `evidence/logs/ab-*.out`
(`A_min/med/max`, `B_min/med/max`, `paired_speedup_min/med/max`, `wbytes`, `M`,
`K`, `workers`, `rounds`, and `ranges_overlap`):

| Comparison | Raw log | Rounds | Result |
|---|---|---:|---|
| c01 BF16 27b_attn_q nw=1 | `ab-1-r19.out` | 19 | **MATCH** |
| c02 BF16 27b_attn_q nw=8 | `ab-2.out` | 11 | **MATCH** |
| c03 BF16 27b_attn_q nw=10 | `ab-3.out` | 11 | **MATCH** |
| c04 BF16 27b_output_slice nw=10 | `ab-4.out` | 11 | **MATCH** |
| c05 BF16 08b_attn_q nw=8 | `ab-5.out` | 11 | **MATCH** |
| c06 BF16 08b_attn_q nw=1 | `ab-6.out` | 11 | **MATCH** |
| c07 FP16 27b_attn_q nw=1 | `ab-7-r19.out` | 19 | **MATCH** |
| c08 FP16 27b_attn_q nw=8 | `ab-8.out` | 11 | **MATCH** |
| c09 FP16 27b_output_slice nw=10 | `ab-9.out` | 11 | **MATCH** |
| c10 FP16 08b_attn_q nw=8 | `ab-10.out` | 11 | **MATCH** |
| c11 FP16 08b_attn_q nw=1 | `ab-11.out` | 11 | **MATCH** |

All 11 entries match their raw logs exactly. Correct incumbents, matched worker
configurations, correct speed-ratio arithmetic, and `bytes_differ = 0` in every
comparison are confirmed.

## 3. Recorded variability — the unfavourable raw measurement is preserved

`evidence/logs/ab-1.out` is an 11-round repeat of c01 that contains one
system-noise round:

```
ab-1.out      rounds=11  sp_min=0.986  sp_med=1.231  sp_max=1.274  ranges_overlap=-1
ab-1-r19.out  rounds=19  sp_min=1.224  sp_med=1.248  sp_max=1.292  ranges_overlap=0
ab-7.out      rounds=11  sp_min=1.215  sp_med=1.255  sp_max=1.341  ranges_overlap=0
ab-7-r19.out  rounds=19  sp_min=1.214  sp_med=1.241  sp_max=1.264  ranges_overlap=0
```

The `0.986` minimum is **below** the stated support rule (`min > 1.0`). It is
preserved in the archive and explicitly explained in
`kernel-performance-results.json` (`bf16_nw1_single_worker` note), and the
reported c01 figure is taken from the 19-round run. This satisfies the AGENTS.md
requirement to preserve raw measurements and failed attempts. No measurement was
discarded or re-labelled.

## 4. Independent alternating A/B reproduction

Four representative comparisons were re-run as independent processes with 7
rounds each (`evidence/logs/indep-ab-{1,5,7,10}.out.gz`; raw SHA-256 recorded in
`indep-ab-raw-sha256.txt`). The host was **not** quiet: `[redacted desktop monitor]` at
~19.6% CPU and `[redacted unrelated desktop app]` at ~8.3% CPU were running throughout (no stray
`gforth` processes were present).

| Index | Shape | nw | Rounds | `bytes_differ` | Incumbent µs (min/med/max) | Candidate µs (min/med/max) | Paired speedup min/med/max | Archive min/med/max |
|---|---|---:|---:|---:|---|---|---|---|
| 1 | BF16 27b_attn_q 12288×5120 | 1 | 7 | 0 | 6305 / 6367 / 6464 | 5184 / 5211 / 5246 | **1.203 / 1.222 / 1.244** | 1.224 / 1.248 / 1.292 |
| 5 | BF16 08b_attn_q 4096×1024 | 8 | 7 | 0 | 56 / 60 / 200 | 47 / 48 / 121 | **1.107 / 1.191 / 3.076** | 1.166 / 1.212 / 1.354 |
| 7 | FP16 27b_attn_q 12288×5120 | 1 | 7 | 0 | 6332 / 6428 / 6499 | 5140 / 5181 / 5197 | **1.222 / 1.240 / 1.255** | 1.214 / 1.241 / 1.264 |
| 10 | FP16 08b_attn_q 4096×1024 | 8 | 7 | 0 | 56 / 57 / 161 | 47 / 48 / 135 | **0.992 / 1.191 / 2.439** | 1.166 / 1.212 / 1.212 |

Complete numerical parity (`bytes_differ = 0`) held in all four independent
comparisons.

### Assessment

- **Large shape (27b_attn_q, nw=1, ~5–6 ms per call):** both formats reproduce
  the archived result closely. BF16 min 1.203 vs archived 1.224; FP16 min 1.222
  vs archived 1.214, median 1.240 vs 1.241. `ranges_overlap = 0` in both. The
  kernel gain is real and repeatable.
- **Small shape (08b_attn_q, nw=8, ~50 µs per call):** medians reproduce well
  (1.191 vs 1.212 for both formats), but the **paired minimum is noise-dominated
  at 7 rounds on a busy host**. One round in each run shows a 3–4× outlier
  (`A_max` 200 µs and 161 µs against `A_med` 60 µs and 57 µs), which drags the
  paired minimum down — to 1.107 for BF16 and to **0.992 for FP16**, i.e. below
  the archive's own `min > 1.0` support rule.

### Finding P-1 (non-blocking, methodological)

The archive's support rule ("a claim is supported only if the MINIMUM paired
speedup exceeds 1.0") is fragile for the small `08b_attn_q` shape at low round
counts. This review's independent 7-round sample of **c10 (FP16 08b_attn_q
nw=8)** yields a paired minimum of **0.992**, which would fail the rule as
written, while the median (1.191) matches the archived 1.212 within 2%.

This is **not** evidence against the candidate: the archived c10 result is an
11-round measurement on a quiet machine (min 1.166), and the archived c01
11-round repeat already shows the same phenomenon in the other direction
(`ab-1.out`, min 0.986). It is evidence that the minimum-of-paired-ratios
statistic on a ~50 µs kernel is dominated by single-round host noise, and that
the small-shape support claim rests on the archived quiet-host 11-round run
rather than on a robust statistic.

Recommended (small, non-blocking): for the two `08b_attn_q` comparisons, report
the median paired speedup and the round count alongside the minimum, and state
the host-quiescence precondition explicitly, rather than treating `min > 1.0`
as a scale-free criterion. No re-measurement of the campaign is required; the
archived raw data already supports this.

## 5. FP16 outstanding qualification — closure confirmed

The R002.C-required FP16 gap was: paired alternating A/B at `27b_attn_q nw=1`,
`27b_output_slice nw=10` and `08b_attn_q nw=8` against the production
`gemv-f16-f32-forth-fused2`. The archived results are:

| Configuration | min / med / max | Rounds | Supported |
|---|---|---:|---|
| 27b_attn_q nw=1 | 1.214 / 1.241 / 1.264 | 19 | yes |
| 27b_attn_q nw=8 (0.8B production count) | 1.079 / 1.148 / 1.207 | 11 | yes |
| 27b_output_slice nw=10 | 1.180 / 1.232 / 1.251 | 11 | yes |
| 08b_attn_q nw=8 | 1.166 / 1.212 / 1.212 | 11 | yes |
| 08b_attn_q nw=1 | 1.166 / 1.191 / 1.204 | 11 | yes |

All five configurations pass with minima above 1.0, against the **correct**
incumbent (`fused2`, not `fused4`). The closure is confirmed, subject to the
Finding P-1 caveat on the small-shape minimum. This review independently
reproduced the two FP16 configurations it re-ran (indices 7 and 10) with
`bytes_differ = 0`.

## 6. Complete-model timing evidence

`model-performance-results.json` was reviewed against the method it documents
(`tools/009i5b-model-bench.fs`: ABBA order — incumbent, candidate, candidate,
incumbent — through `fb-generate-tokens`, using the engine's own
prefill/decode/total microsecond counters; the first sample of each process is
cold and excluded).

| Model | Metric | Incumbent | Candidate | Effect |
|---|---|---:|---:|---|
| Qwen3.5-0.8B (nw=8, w2) | warm prefill median | 79,400 µs | 79,219 µs | −0.2% (parity) |
| Qwen3.5-0.8B (nw=8, w2) | decode median | 85,068 µs | 83,985 µs | −1.3% |
| Qwen3.8-27B (nw=10, w2) | prefill median | 1,374,797 µs | 1,373,862 µs | parity (GEMM-dominated, GEMM unchanged) |
| Qwen3.8-27B (nw=10, w2) | decode-8 median | 2,031,300 µs | 2,019,479 µs | ≈ +0.6%, candidate faster in all four pairs |

**Kernel-level gains are correctly distinguished from model-level gains.** The
archive states this explicitly (`statements_not_made`, `conclusion`) and gives
the reconciliation: BF16 GEMV is roughly 15% of the 27B nw=10 decode step
(R002C E5), so a ~20% GEMV kernel gain bounds the achievable model-level decode
gain near +1–2%; the measured ~+0.6–1% is consistent with that bound. Prefill
parity is correctly explained as GEMM-dominated with the GEMM implementations
unchanged. No DRAM-bandwidth ceiling is claimed and no R002 headline figure is
repeated.

The 27B timing used the **w2** fixture. This matters: see Finding N-1 in
`REPORT.md` — the 27B **long32** fixture does not exercise the decode path at
all, so w2 is the only 27B fixture that can support a decode timing claim. The
archived 27B timing is therefore based on a fixture that does commit 8 decode
tokens (independently confirmed: 8 generated tokens, stop reason MAX, 918,256
differing logit bytes between prefill and post-decode).

## 7. Conclusion

The 11 archived comparisons are internally consistent, use the correct
production fused2 incumbents, invoke the actual candidates through the
production op bindings, use matched worker configurations, compute speed ratios
correctly, preserve the unfavourable raw measurement, and maintain complete
numerical parity during every comparison. The FP16 outstanding qualification is
closed. The modest model-level gains are accurately distinguished from isolated
kernel improvements.

One non-blocking methodological finding (**P-1**) is recorded: the `min > 1.0`
support rule is noise-dominated for the ~50 µs `08b_attn_q` shape at low round
counts on a busy host.
