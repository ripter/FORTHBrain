# R002.B — Benchmark Round at `R002.P` HEAD

**FORTHBrain — the programmable neural computer.**

A fresh benchmark round across the repository's existing benchmark surfaces,
added to the archived rounds (`003A`, `009H`, `009H.1`, `009I.4A`, `009I.4D`,
`R002.S`) so that the current numbers can be compared against the baselines
those experiments recorded. No production source file was modified; every
measurement uses an existing archived tool or a small new tool archived here.

- **Starting commit (actual):** `85910b8d793cd46783f0df2a2434119146996cd7`
- **Final commit:** recorded in the completion report.
- **Model used:** MiniMax-M4 (`openrouter`, `minimax/minimax-m4`) through the
  OpenCode harness. No Claude or Anthropic model was used and no subagent was
  delegated (`AGENTS.md` model authorization respected).
- **Hardware:** Apple M3 Max (`12` P + `4` E cores, `128 GiB` unified memory),
  macOS `27.2.1`. See [`environment.json`](environment.json).
- **Brains:** `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (SHA-256 `167183ae…`) and
  `Qwen3.8-27B-UD-Q8_K_XL.gguf` (SHA-256 `af36ecb6…`); both digests re-verified
  in `R002.V`.
- **Independent competitor:** pinned `llama.cpp`
  `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (CPU-only), driven by the archived
  `009I.4A` harness `llama-bench-all.c` rebuilt from source in this round.

## 1. Methodology

Inherited from `009I.4A` and `R002.S`:

- CPU-only execution; no GPU; no local LLM server, model advisor, or competing
  benchmark during timed passes.
- **One timed process at a time.** `tools/run_round.py` runs the steps strictly
  sequentially and records the load average before and after each step.
- Warm steady-state kernels with explicit warmup; complete-model passes report
  per-pass values plus medians.
- **Configuration matching.** The complete-model worker sweeps use the same
  configuration as the `009I.4A` "after optimizations" scaling table they are
  compared against: `FB_MODE=0` (`W1`+`W2`), `FB_REPS=3`, `FB_SPIN=30000`,
  `FB_CAP=128`, for both models. The `R002.S`-style decode benches
  (`model-08b-decode-8w`, `model-27b-decode-10w`) keep the engine-default spin
  (`5000`) so that they compare against the `R002.S` fresh numbers instead.
  Isolated-kernel steps use the archived tools' own hardcoded spin values
  (`5000` for `bench-isolated-scaling.fs`, `30000` for
  `bench-kernels-009i4d.fs`), exactly as in the rounds that archived them.
- Units: `GB/s` are decimal (`10^9 B/s`), matching the archived rounds.
- Stability gates precede every timed measurement (section 2).
- Failed or timed-out steps are recorded in `evidence/steps.jsonl` with their
  exit status; nothing is discarded or retried silently.

Environment note: a pre-existing orphaned bare `gforth-fast` process (PID
`46634`, PPID `1`, no script argument, no model open) had been spinning at 100%
CPU for ~95 minutes before this round. It was terminated with user approval
before any timed measurement so that the round satisfies the "no competing
load" requirement. Details are archived in
[`evidence/00-pre-round-orphan-process.txt`](evidence/00-pre-round-orphan-process.txt).

## 2. Stability gates (precondition for timed results)

| Gate | Source | Result |
|---|---|---|
| Pool-safety regressions (`6` probes) | `tests/test_pool_safety_009i4r3.py` in the `R002.V` suite | **6/6 pass** (part of the `273/273` broad run) |
| `27B` `1w`-vs-`10w` byte identity | `tests/test_performance_009i4a.py::test_04`, run twice here (once in the `R002.V` suite) | **3/3 pass** (`gate-27b-1w-vs-10w-identity-a`, `-b`, plus the suite run) |
| Wide-config full-stack greedy identity across `8/12/16/1` workers | `R002.S` `stability-probe.fs` | **PASS** — `R002S_STABILITY_OK`; four `nw=8` baselines plus `nw=12`, `nw=16`, `nw=1` all byte-identical token streams |

`R002.S` ran the full-stack probe five times; this round ran it once. No SIGILL
or identity failure occurred in any step of this round.

## 3. What was measured

`53` steps in five groups, all captured raw under `evidence/` with a
machine-readable manifest (`evidence/steps.jsonl`) recording the exact argv,
environment overrides, exit status, wall time, and load average of every step.

| Group | Steps | Surfaces |
|---|---:|---|
| build | 4 | Rebuild `insn_probe`, `insn_bench`, `dram-bw-ref`, and `llama-bench-all` from archived sources |
| gates | 3 | Full-stack identity probe; two `27B` `1w`-vs-`10w` identity runs |
| hardware | 3 | ISA capability probe; instruction throughput medians; DRAM read ceiling `1…16` threads |
| kernels | 21 | Real-`0.8B`-tensor GEMV bandwidth + portable elementwise; isolated kernel scaling for `0.8B` (`8` worker counts) and `27B` (`6` worker counts); batched GEMM vs sequential GEMV (`B=1…16`); `R002.P` harness self-check and its four claim-verification configurations |
| model | 20 | `0.8B` and `27B` decode benches; portable-vs-native `0.8B` decode at `1` worker on identical inputs; complete-model worker sweeps (`W1`+`W2`) for `0.8B` and `27B` at `1,2,4,6,8,10,12,16` workers |
| reference | 2 | Pinned `llama.cpp` CPU `W1`+`W2` for `0.8B` (`1`, `8` threads) and `27B` (`10`, `12` threads) |

Results are parsed from the raw logs by `tools/collect_results.py` into
[`benchmark-results.json`](benchmark-results.json); no value in that file is
computed from anything other than a captured log line.

## 4. Results

All values below are parsed from the raw captures by `tools/collect_results.py`
into [`benchmark-results.json`](benchmark-results.json); per-step argv,
environment, exit status, wall time, and load averages are in
[`evidence/steps.jsonl`](evidence/steps.jsonl).

### 4.1 Hardware

ISA capability by execution (`hw-insn-probe`): `insn_probe OK` — SDOT, SMMLA
(`FEAT_I8MM`), BF16 FMA, FP16 FMA, and FP64 FMA all executed, matching the
`R002.S` capability set.

Instruction throughput medians (`hw-insn-bench`, ns per instruction):

| probe | R002.B | R002.S |
|---|---:|---:|
| `sdot` 1 chain | 0.574 | 0.406 |
| `sdot` 4 independent accumulators | 0.216 | 0.204 |
| `smmla` 1 chain | 0.744 | 0.814 |
| `smmla` 4 independent accumulators | 0.373 | 0.406 |
| FP64 FMA, 1 chain / 2 lanes | 0.495 | 0.542 |
| FP64 FMA, 4 chains | 0.248 | 0.270 |
| FP32 FMA, 4 lanes | 0.229 | 0.267 |
| BF16 FMA, 2 pairs | 0.228 | 0.267 |
| FP16 FMA, 4 pairs | 0.247 | 0.255 |

Eight of nine probes are within `±15%`; the single-chain `sdot` probe is `+41%`,
which is the measurement most sensitive to core frequency and code alignment.

CPU DRAM read ceiling (`hw-dram-read-bw`, `2 GiB` NEON streaming, median of 7):

| threads | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| median GB/s | 88.70 | 123.03 | 125.84 | 125.71 | 126.00 | 125.42 | 123.35 | 125.47 |

The ceiling in this round is `~125–126 GB/s`, against `127.15 GB/s` recorded by
`009I.4A` at 10 threads (`-1.4%`).

### 4.2 Kernels

`0.8B` real-tensor GEMV bandwidth (`kern-small-08b-real-tensors`, normalised to
decimal GB/s — the tool's printed number is `10^6` times larger, see section 6):

| tensor / format | nw=1 | nw=8 |
|---|---:|---:|
| `blk.0.ffn_gate` Q8_0 `3584×1024` | 63.92 | 97.48 |
| `blk.3.attn_q` FP16 `4096×1024` | 23.30 | 110.38 |
| `blk.3.attn_q` BF16 `4096×1024` | 20.12 | 113.36 |

Portable elementwise at `n = 17,408`: `silu-mul` `73 ns`, `vec-add` `57 ns`,
`rms-norm` `93 ns`.

Isolated kernel scaling (`kern-iso-*`): `14` `0.8B` and `20` `27B` tensor/kernel
combinations at each worker count, `3` reps each. The large-weight cases are
stable against the archive — e.g. `27B` `output_248320x5120` BF16 `fused2`
`21,278 µs` at `nw=8` versus `21,521 µs` archived (`-1.1%`), and `27B`
`ffn_gate_17408x5120` Q8_0 `fused2` `734 µs` versus `738 µs` (`-0.5%`). Small
tensors (`ssm_alpha_48x5120`, `261 KB`) show large relative swings at
`nw ≥ 10` because their absolute times are `1–60 µs` and dispatch overhead
dominates.

Batched GEMM versus sequential GEMV (`kern-batched-gemm-vs-gemv-sweep`,
`B = 1…16`, real `0.8B`/`27B` tensors), speedup of batched over sequential:

| group | B=2 | B=4 | B=8 | B=16 |
|---|---:|---:|---:|---:|
| `27B` Q8_0 `ffn_gate` `17408×5120` | 1.76x | 3.22x | **4.63x** | 4.48x |
| `27B` Q8_0 `attn_qkv` `10240×5120` | 1.61x | 2.83x | 3.83x | **3.86x** |
| `27B` BF16 `attn_q` `12288×5120` | 1.62x | **1.89x** | 1.89x | 1.91x |
| `0.8B` Q8_0 `ffn_gate` `3584×1024` | 1.28x | **1.66x** | 1.56x | 1.63x |
| `0.8B` FP16 `attn_q` `4096×1024` | 1.06x | **1.30x** | 1.27x | 1.21x |

`B=1` is at or below parity everywhere (`0.77x–1.03x`), which is the expected
shape: batching only pays once the weight read is amortised.

`R002.P` harness (`kern-r002p-*`): self-check `19/19` PASS with
`bytes_differ=0` in every case; oracle gate `19/19` PASS; the three
wrong-candidate runs **crashed with SIGSEGV** — see section 6.

### 4.3 Complete model

Decode benches (`R002.S` tools, engine-default spin, batch 8):

| bench | warmup | pass 1 | pass 2 | archived `R002.S` |
|---|---:|---:|---:|---|
| `0.8B` 8 workers, 8 tokens | 69.82 tok/s | 70.29 | 69.57 | 68.7–69.9 |
| `27B` 10 workers, 8 tokens | 3.63 tok/s | 3.63 | 3.65 | 3.63–3.70 |

Portable versus native on identical inputs (`bench-08b-mode-decode.fs`: same
13-token prompt, `6` generated tokens, 1 worker, batch 1, 3 passes):

| backend | prefill (13 tok) | decode ms/token | generated ids |
|---|---:|---:|---|
| portable Forth | 30.08–30.41 s | **4,730–4,778** | `9419,0,2500,628,353,1438` |
| native ARM64 | 0.433–0.439 s | **53.5–55.2** | `9419,0,2500,628,353,1438` |

The two backends produce **identical greedy token streams** for this bounded
prompt, and the portable figure reproduces the `009H` baseline
(`4.82 s/token`, `30.95–32.06 s` prefill) within `1.2%`. The portable→native
ratio at 1 worker is `~89x`; at the production 8-worker configuration native
decode is `14.2 ms/token`.

Complete-model worker sweeps (`bench-workloads.fs`, `W1`+`W2`, `FB_REPS=3`,
`FB_SPIN=30000`, `FB_CAP=128` — the `009I.4A` configuration), medians:

| nw | `0.8B` prefill tok/s | `0.8B` decode ms/tok | `27B` prefill tok/s | `27B` decode ms/tok |
|---:|---:|---:|---:|---:|
| 1 | 34.97 | 54.04 | 1.468 | 802.8 |
| 2 | 60.53 | 30.18 | 2.651 | 439.9 |
| 4 | 89.86 | 18.47 | 3.554 | 323.8 |
| 6 | 102.82 | 15.11 | 3.554 | 301.8 |
| 8 | 108.96 | **14.04** | 3.845 | **281.2** |
| 10 | 100.45 | 14.72 | **3.857** | 292.4 |
| 12 | 102.23 | 15.45 | 3.457 | 311.8 |
| 16 | 53.28 | 24.23 | 3.539 | 303.0 |

Generated token ids match the `009I.4A` records exactly for both models at every
worker count (`0.8B`: `9419,0,2500,628,353,1438,488,3242,30,25677,232,248046`;
`27B`: `9419,0,2500,628,353,1438,488,3242,30,248046`).

### 4.4 Independent competitor (pinned `llama.cpp`, CPU-only)

`llama-bench-all.c` rebuilt from the `009I.4A` archive against the pinned
`fe14cad5` build (`repack=1`):

| model / threads | load | max RSS | W2 prefill (batch) | W2 decode ms/tok |
|---|---:|---:|---:|---:|
| `0.8B` 1 thread | 0.27 s | 1.67 GB | 0.15 s | 28.5 |
| `0.8B` 8 threads | 0.27 s | 1.67 GB | 0.03 s | 11.8 |
| `27B` 10 threads | 9.83 s | 56.16 GB | 1.97 s | 402.8 (seq prefill) / 418.0 (batch prefill) |
| `27B` 12 threads | 9.83 s | 56.16 GB | 1.74 s | 411.1 (batch) / 450.1 (seq) |

At the same workload, FORTHBrain's `0.8B` 8-worker decode (`14.04 ms/token`) is
`1.19x` slower than `llama.cpp` (`11.8 ms/token`), and FORTHBrain's `27B`
10-worker decode (`275.4 ms/token` in the decode bench, `292.4 ms/token` in the
sweep) is `1.38–1.52x` faster than `llama.cpp` at 10 threads — the same
direction and magnitude as the `009I.4A` comparison (`1.20x` and `1.32–1.45x`).
Both engines produce identical W2 token ids.

## 5. Comparison against archived baselines

Produced by `tools/compare_to_archives.py` into
[`comparison.json`](comparison.json). Only like-for-like rows are compared.

| Surface | Agreement with archive |
|---|---|
| DRAM read ceiling (`8` thread counts) | within `±2.5%` |
| `0.8B` complete-model sweep (`8` worker counts) | within `±3.3%` |
| `27B` complete-model sweep | within `±2.6%` at `nw = 1, 2, 4, 8, 16`; `+4.4%` at `nw=6`, `+5.5%` at `nw=10`, `+10.1%` at `nw=12` |
| `27B` isolated kernels, large tensors | within `~1–8%` (`119` matched rows, median delta `-0.2%`) |
| `0.8B` real-tensor GEMV bandwidth | within `±9.5%` of `R002.S` |
| Decode benches | `0.8B` `70.29/69.57` vs `68.7–69.9`; `27B` `3.63/3.65` vs `3.63–3.70` |
| Instruction throughput | `8/9` probes within `±15%` |

The `27B` deviations are concentrated exactly where worker counts approach or
exceed the `12` P-cores (`nw = 6, 10, 12`) and coincide with the external load
documented in section 6. In this round the `27B` decode optimum is at `8`
workers (`281.2 ms/token`) rather than the archived `10` (`277.1 ms/token`);
`009I.4A`'s own `nw=8` and `nw=10` values differ by only `0.6%`, so "10 workers
is optimal" should be read as "`8–10` workers, effectively tied". A separate
`nw=10` decode bench in this same round (different spin and warmup regime)
measured `275.4 ms/token`, matching the archive — which points at run-order and
system state rather than an engine change.

## 6. Limitations and defects found

1. **External load during the round (methodology violation).** The round ran
   while an unrelated workload was intermittently active on the same host —
   another agent session working in a different project (its command lines were
   captured in `evidence/../build/r002b/post-round.log`, including a `make lint`
   and a `make test-unit` run) plus a long-running `gateway.py`. Per-step load
   averages are archived in `evidence/steps.jsonl`; the baseline load was `~2.3`
   even during single-threaded steps, and the `llama.cpp` `27B` reference step
   recorded `8.94 → 14.04`. This does not affect any correctness result
   (identity gates, digests, token streams), but it does affect timings, and it
   is the most likely cause of the `27B` `nw = 6/10/12` deviations and of the
   small-tensor isolated-kernel outliers at `nw ≥ 10`.
2. **`R002.P` archived reproduction command crashes.** The three
   wrong-candidate steps failed with `SIGSEGV` (`exit 139`) at the first `nw=8`
   case; details and the recovered driver diff are in `R002.V` section 7.1 and
   `evidence/r002p-harness-wrong-variant.diff`. Re-running the same
   demonstration through the `nw=1`-only working-copy variant reproduces
   `5/5` GEMV FAIL for both incorrect kernels and for the oracle-gate variant
   (`evidence/kern-r002p-*-nw1.log`).
3. **Unit mislabelling in two archived tools.** `bench-kernels-small.fs` and the
   `R002.P` harness print `bytes/median_us × 1000` under the label `GB/s`
   (`10^6` times the decimal GB/s). The collector normalises it and keeps the raw
   printed value.
4. **Intra-run spread at `27B` `nw=10`.** The three `W2` reps spanned `9%`
   (`2,451,016 / 2,631,273 / 2,670,620 µs`), versus `2.3%` at `nw=8` and `1.3%`
   at `nw=12`.
5. **`R002.S` JSON/log mismatch.** `current-bottlenecks.json` does not correspond
   to the archived `kernel-bench-small.log` capture for four of six GEMV entries
   and two of three elementwise timings; the archived log also lacks the
   `SILU_MUL` line that a fresh run emits.
6. **Not re-run in this round.** Long-context attention scaling (`W4`),
   `cap`-dependent allocation/reset probes, the `W3`/`W5` workloads, spin-window
   ablations, cold-start page-fault probes, and the `009I.4A` `llama.cpp`
   `repack=0` variant were outside this round's scope; the archived values
   remain the reference for those surfaces.

## 7. Reproduction

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export OPENBLAS_NUM_THREADS=1 TERM=dumb

python3 experiments/r002b-benchmark-round/tools/run_round.py --list      # plan
python3 experiments/r002b-benchmark-round/tools/run_round.py             # run all
python3 experiments/r002b-benchmark-round/tools/collect_results.py --print
python3 experiments/r002b-benchmark-round/tools/capture_environment.py
```

`run_round.py` skips steps that already have a recorded result, so an
interrupted round resumes where it stopped; `--force` re-runs them.
