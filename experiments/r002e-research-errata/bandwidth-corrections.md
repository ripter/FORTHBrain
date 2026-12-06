# R002.E — Bandwidth reporting corrections

Two archived tools reported bandwidth with an incorrect unit conversion. This
document records the defect, the dimensional correction, the corrected tools,
the deterministic unit test, and the reconciliation of the R002.S JSON summary
against its own archived raw evidence.

Historical files are preserved byte-for-byte; the corrected tools live in this
experiment.

## 1. The defect

Both tools computed:

```forth
bytes / median_us * 1000
```

and labelled the result `GB/s`. That expression is `bytes / millisecond`, i.e.
**10⁶ times** decimal GB/s:

| Quantity | Value |
|---|---|
| Printed by the historical tools for `3,899,392` B in `64 µs` | `60928000. GB/s` |
| Correct decimal GB/s | `60.928 GB/s` |
| Correct binary GiB/s | `56.7436 GiB/s` |

Affected archived tools:

| Tool | Status |
|---|---|
| `experiments/r002s-m3-max-optimization-spike/tools/bench-kernels-small.fs` | preserved unchanged |
| `experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs` (and its `ref_gbs`/`cand_gbs` fields) | preserved unchanged |

`R002.S`'s JSON summary normalised the scale when it was written, so its
*values* are in GB/s; the raw logs it archived are mislabelled, and any reader
working from the raw evidence would be off by 10⁶.

## 2. Dimensional correction

| Quantity | Formula |
|---|---|
| Decimal GB/s | `bytes / (microseconds × 1000)` |
| Binary GiB/s | `bytes / (microseconds × 1073.741824)` |
| Historical expression | `bytes / microseconds × 1000` = bytes/ms = `10⁶ ×` decimal GB/s |

Both corrected tools always echo the raw `(bytes, microseconds)` pair next to
every derived value, so no reader has to trust the derivation.

## 3. Corrected tools

| Corrected tool | Replaces |
|---|---|
| `tools/r002e-kernel-bench.fs` | `bench-kernels-small.fs` (same model, tensors, worker counts, warmup + median-of-3) |
| `tools/r002e-harness.fs` + `tools/r002e-common.fs` | `r002p-harness.fs` + `r002p-common.fs` |

Both report `wbytes` (weight bytes touched per call), `bytes` (weights plus
activations plus outputs), `med_us`, `w_gbs` (weight-only decimal GB/s), `gbs`
(total decimal GB/s) and `gibs` (total binary GiB/s).

## 4. Deterministic unit-conversion test

`tests/test_bandwidth_units.py` checks:

1. known quantities — `1 GB` in `1 s` → `1 GB/s`; `1 GiB` in `1 s` → `1 GiB/s`
   and `1.073741824 GB/s`; `2 GiB` in `15.625 ms` → exactly `128 GiB/s` and
   `137.438953472 GB/s`; the archived R002.S case `3,899,392 B / 64 µs` →
   `60.928 GB/s`;
2. the historical expression is exactly `10⁶ ×` the corrected value;
3. every value printed by the R002.E unit self-test and by every corrected
   kernel-benchmark row agrees with an independent recomputation from the raw
   `(bytes, microseconds)` pair the tool echoed;
4. `corrected-measurements.json` flags exactly the four unreconcilable R002.S
   JSON entries.

Self-test evidence (`evidence/units-selftest.log`):

| bytes | µs | tool GB/s | tool GiB/s | recomputed GB/s |
|---:|---:|---:|---:|---:|
| 1,000,000,000 | 1,000,000 | 1. | 0.931322574615479 | 1.0 |
| 1,073,741,824 | 1,000,000 | 1.073741824 | 1. | 1.073741824 |
| 2,147,483,648 | 15,625 | 137.438953472 | 128. | 137.438953472 |
| 3,899,392 | 64 | 60.928 | 56.7436218261719 | 60.928 |
| 8,388,608 | 360 | 23.3016888888889 | 21.7013888888889 | 23.3016888888889 |

## 5. Reconciliation of the R002.S JSON summary

`experiments/r002s-m3-max-optimization-spike/current-bottlenecks.json`
(`fresh_r002s_kernel_measurements_small_model`) does **not** correspond to the
archived raw capture `evidence/kernel-bench-small.log` for four of six GEMV
entries. Both are reproduced below; neither is silently preferred.

| Entry | R002.S JSON (GB/s) | Archived raw printed | Archived raw → corrected GB/s | Implied median µs (JSON / raw) | Status |
|---|---:|---:|---:|---:|---|
| `q8_0_ffn_gate_M3584_K1024_nw1` | 62.89 | 60928000. | **60.928** | 62 / 64 | **UNVERIFIED** |
| `q8_0_ffn_gate_M3584_K1024_nw8` | 99.98 | 99984410.2564103 | 99.98441 | 39 / 39 | consistent |
| `f16_attn_q_M4096_K1024_nw1` | 21.29 | 23301688.8888889 | **23.301689** | 394 / 360 | **UNVERIFIED** |
| `f16_attn_q_M4096_K1024_nw8` | 108.94 | 110376421.052632 | **110.376421** | 77 / 76 | **UNVERIFIED** |
| `bf16_attn_q_M4096_K1024_nw1` | 21.56 | 21129994.9622166 | **21.129995** | 389 / 397 | **UNVERIFIED** |
| `bf16_attn_q_M4096_K1024_nw8` | 104.86 | 104857600. | 104.8576 | 80 / 80 | consistent |

Elementwise entries at `n = 17,408`:

| Entry | R002.S JSON (ns) | Archived raw (ns) | R002.B fresh (ns) | Status |
|---|---:|---:|---:|---|
| `silu_mul` | 75 | **line absent** | 73 | JSON unverifiable from the archived log |
| `vec_add` | 56 | 57 | 57 | inconsistent by 1 ns |
| `rms_norm` | 117 | 113 | 93 | inconsistent |

**Reconstructibility.** The four inconsistent JSON values cannot be reconstructed
from any archived raw capture: the archived log implies different medians
(`62` vs `64 µs`, `394` vs `360 µs`, `77` vs `76 µs`, `389` vs `397 µs`). They are
therefore marked **unverified**, not corrected. The only archived raw evidence is
the log, so the *archived-raw* column is the corrected value for archive-based
work.

## 6. Targeted fresh measurement

Because four JSON values cannot be reconstructed, a small targeted measurement
was run with the corrected tool (three runs, identical configuration; this is not
a repeat of the 53-step round). Medians and observed spread:

| Entry | weight bytes | median µs (3 runs) | median `w_gbs` | min–max `w_gbs` |
|---|---:|---:|---:|---:|
| `q8_0_ffn_gate_M3584_K1024_nw1` | 3,899,392 | 56 | 69.63 | 61.90–69.63 |
| `q8_0_ffn_gate_M3584_K1024_nw8` | 3,899,392 | 42 | 92.84 | 64.99–125.79 |
| `f16_attn_q_M4096_K1024_nw1` | 8,388,608 | 360 | 23.30 | 19.88–23.37 |
| `f16_attn_q_M4096_K1024_nw8` | 8,388,608 | 86 | 97.54 | 73.58–102.30 |
| `bf16_attn_q_M4096_K1024_nw1` | 8,388,608 | 389 | 21.56 | 19.15–21.62 |
| `bf16_attn_q_M4096_K1024_nw8` | 8,388,608 | 75 | 111.85 | 66.58–116.51 |

These are small-tensor microbenchmarks (`3.9–8.4 MB`) on a host with background
activity; the pooled (`nw=8`) cases in particular vary by up to ~2× between
runs. Any single archived number — JSON or log — should therefore be read as one
sample, not as a stable reference.

## 7. Does the correction change the interpretation or the candidate ranking?

`R002.S` concluded: "BF16/FP16 single-worker deficit: `21.3–21.6 GB/s` vs Q8_0
`62.9 GB/s`".

- **Interpretation: unchanged in direction.** Using the archived raw evidence,
  single-worker weight bandwidth is Q8_0 `60.93 GB/s`, FP16 `23.30 GB/s`, BF16
  `21.13 GB/s`; the fresh R002.E medians are Q8_0 `69.63`, FP16 `23.30`, BF16
  `21.56`. In every capture the BF16/FP16 single-worker path is roughly `2.6–3.2×`
  slower than the Q8_0 path, which is the finding the optimization ranking rests
  on.
- **Range wording: corrected.** The quoted `21.3–21.6 GB/s` band is not supported
  by the archived raw log (`21.13–23.30 GB/s`) and should be restated as
  approximately `21–23 GB/s`.
- **FP16 versus BF16 ordering: flips between captures.** The JSON has BF16
  (`21.56`) marginally above FP16 (`21.29`); the archived raw log and the fresh
  R002.E runs have FP16 above BF16 (`23.30` vs `21.13`, `23.30` vs `21.56`).
  Neither ordering is established; the two should be treated as one target class.
- **Candidate ranking: unchanged.** BF16/FP16 binary64-preserving projection
  acceleration remains the primary Neon target; Q8_0/SMMLA remains the fallback.

## 8. Weight traffic and headroom (corrected inputs)

`tools/verify_weight_traffic.py` recomputes the per-token decode weight traffic
from the GGUF tensor directory (`evidence/weight-traffic.json`):

| Quantity | R002.S | Recomputed | Delta |
|---|---:|---:|---:|
| Decode weight bytes per token (64-layer trunk + LM head) | 29,526,829,056 | 29,526,849,536 | +20,480 B (+0.0001%) |
| Q8_0 share | — | 24.6247 GB | |
| BF16 share | — | 4.8916 GB | |
| Theoretical floor at 127.15 GB/s | 234.6 ms/token | 232.221 ms/token | |
| Theoretical maximum at 127.15 GB/s | 4.31 tok/s | 4.3063 tok/s | |
| Theoretical maximum at 125.4 GB/s (R002.B ceiling) | — | 4.247 tok/s | |

`R002.S`'s weight-traffic figure is confirmed. The DRAM ceiling itself was
re-measured in `R002.B` at `123.35–126.00 GB/s` across `4–16` threads (peak
`126.00` at 8 threads, `125.42` at 10 threads) against the archived
`127.15 GB/s` at 10 threads, so the realistic arithmetic ceiling is
approximately `4.25 tok/s`, not `4.31 tok/s`.

## 9. Reproduction

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export OPENBLAS_NUM_THREADS=1 TERM=dumb

# corrected unit self-test
FB_R002E_UNIT_SELFTEST=1 gforth-fast experiments/r002e-research-errata/tools/r002e-harness.fs

# corrected small-model kernel benchmark
gforth-fast experiments/r002e-research-errata/tools/r002e-kernel-bench.fs

# reconciliation artifact and focused tests
python3 experiments/r002e-research-errata/tools/build_corrected_measurements.py
python3 experiments/r002e-research-errata/tools/verify_weight_traffic.py
python3 -m unittest discover -s experiments/r002e-research-errata/tests -v
```
