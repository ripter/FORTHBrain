# Experiment 009H.1 — Native Gated DeltaNet and Convolution Acceleration

- **Starting commit:** `bd7099f3a42bbdcf90a79696a4771bc993aa891b`
- **Implementation checkpoint:** `f993a84815fe8c70407523101f25cba609472d6d`
- **Archive commit:** `4cee26fb8a8bbf22fd6823d8f2d288769aaa5be0` (this commit-hash line is recorded in the following docs-only commit)
- **Development duration:** ~6 hours 20 minutes (`2026-12-02T13:00Z` to `2026-12-02T19:20Z`)
- **Model assistant used:** DeepSeek Flash Latest (`openrouter`, `~deepseek/deepseek-flash-latest`; no Claude or Anthropic model used)
- **Pinned independent reference:** `llama.cpp` `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (CPU only, no Metal/BLAS)
- **Reference Brain (executed):** `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B, SHA256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`)
- **Target Brain (metadata and synthetic 27B dimensions only; not executed):** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)

**Result: complete.** Forth-authored ARM64 NEON implementations of the Gated DeltaNet
recurrent update and the causal depthwise convolution now replace the two remaining
portable hot spots through FORTHBrain's modular `backends/apple-arm64` package. On the
same 13-token prompt + 6-token greedy workload, the 009H incumbent decodes at **82.31
ms/token on 4 workers** (114.18 ms/token on 1 worker); both-native execution decodes at
**22.46 ms/token on 4 workers** and **19.94 ms/token on 8 workers** — **3.66x** and
**4.13x** faster, with complete-response time falling from **1,406 ms** to **312 ms**
(**4.50x**). Every intermediate, recurrent state, convolution history, final hidden
state and logit is **bit-identical** to the portable reference on captured tokens, all
unchanged `009G.2` bounds pass, and greedy generation is unchanged. Single-thread
pinned `llama.cpp` is now slightly slower than FORTHBrain on decode (`28.99` vs `19.94`
ms/token); 4-thread pinned `llama.cpp` remains faster (`12.87` ms/token).

---

## 1. Baseline and profiling

The 009H baseline was re-measured in the same session rather than trusting stale
numbers. The host was not idle: a user `llama-server`, macOS `ArchiveService`
(~100% of one core), and browser activity were present throughout. A/B/C/D
configurations were therefore always compared in the same run; absolute numbers are
slightly above the idle 009H archive. Host load is recorded in `environment.json`.

In-context profiling of one layer over 23 captured tokens (the scale that matters):

| Component (one linear layer, one token) | Portable | Native | Speedup |
|---|---:|---:|---:|
| `q35r-delta` (decay + prediction + correction + output) | 3,350 µs | **125 µs** | **26.8x** |
| `q35r-conv-step` + split + L2 norm | 218 µs | **80 µs** | **2.75x** |
| Convolution history commit (`move`) | 1.7 µs | 1.7 µs | — |

Across 18 linear layers this removes roughly **60 ms/token** (delta ~60.3 ms → ~2.25 ms;
conv+split ~3.9 ms → ~1.4 ms), matching the observed complete-model change.

---

## 2. Contracts and modular boundary

The two operations are now explicit DEFER boundaries in `src/qwen35-recurrent.fs`:

- `op-ssm-delta ( state q k v decay beta out n-v n-k s-k -- )`
- `op-ssm-conv  ( x hist out newhist w conv-dim kernel -- )`

The architecture still owns allocation, zeroing, lifetime, the convolution hook, the
history commit, rollback and invalidation. Decay is passed as **binary64** `exp(g)`;
the kernel keeps the established binary64 state/output accumulation and rounds once to
FP32 at each store. Full contracts, including the eight-register native ABI and the
`dims` descriptor, are in `delta-native-contract.md` and
`convolution-native-contract.md`.

`backends/apple-arm64/backend.fs` registers `apple.ssm.delta` and `apple.ssm.conv`.
Loading the package only records candidates; it never replaces an active operation.
`forthbrain-use-native` activates them explicitly; `q35m-use-portable` restores
`ssm-delta-f32` / `ssm-conv-f32`. Both operations are in `q35r-sig` and `q35m-sig`,
so replacement invalidates persistent hybrid state. No Apple identifier entered
`src/qwen35-*.fs` or `architectures/qwen35/`.

---

## 3. Numerical correctness (acceptance criteria fixed before evaluation)

Criteria: synthetic DeltaNet output and state must match portable **bit-for-bit**;
independent Python references must agree within `1e-6`; actual-model convolution output
and new history must be **bit-exact**; multi-token state/history must have **0 byte
differences**.

| Check | Result |
|---|---|
| DeltaNet, `2x2x4`, 4 steps | out `0`, state `0` |
| DeltaNet, `16x16x128`, 4 steps | out `0`, state `0` |
| DeltaNet, `48x16x128` (27B 3:1), 1 step | out `0`, state `0` |
| DeltaNet, `48x16x128`, 8 steps | out `0`, state `0` |
| Independent Python f64 reference, `16x16x128` / `48x16x128` | out `0` / state `0` |
| Convolution kernels 1, 2, 4, 5 vs independent reference | ≤ `9.3e-10`, new history exact |
| Actual 0.8B convolution weights | output `0`, new history `0` |
| Layer 0 and layer 4, 23/8 captured tokens | every stage, state and conv history `0` byte diffs |

The complete-model A/B/C/D runs produce **identical final hidden-state and logit
bytes** and satisfy the unchanged `009G.2` bounds:
final `max_abs 0.1930 ≤ 0.5`, `max_rel 0.0064 ≤ 0.02`, cosine `0.999905 ≥ 0.9995`;
logits `max_abs 0.1971 ≤ 0.5`, `max_rel 0.0113 ≤ 0.03`, cosine `0.999889 ≥ 0.9995`;
top-1 `888`; six-token greedy ids `9419, 0, 2500, 628, 353, 1438`.

---

## 4. Isolated kernel performance

Actual Qwen3.5-0.8B layer-22 buffers, repeated (delta 1,000 reps, conv 5,000 reps);
delta includes the architecture-layer `exp(g)` precompute, conv is the op only:

| Kernel | Portable | Native | Speedup |
|---|---:|---:|---:|
| DeltaNet per layer | 3,687 µs | **122 µs** | **30.2x** |
| Causal conv per layer | 180 µs | **30 µs** | **6.0x** |

---

## 5. Complete-model performance

Medians of 5 repetitions (3 for the incumbent at 4 workers), same session,
`cap=64`, 13-token chat prompt + 6 greedy tokens:

| Configuration | Workers | Prefill 13 (ms) | TTFT (ms) | Decode (ms/tok) | Decode (tok/s) | Total 6 (ms) | Speedup vs A@4w |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A. 009H incumbent** (SSM portable) | 1 | 1,166.0 | 1,166.8 | 114.18 | 8.76 | 1,746.3 | 0.81x |
| **A. 009H incumbent** (SSM portable) | 4 | 989.1 | 990.0 | 82.31 | 12.15 | 1,406.4 | 1.00x |
| **B. Native delta, portable conv** | 1 | 418.0 | 419.0 | 56.51 | 17.70 | 705.9 | 1.99x |
| **C. Portable delta, native conv** | 1 | 1,127.6 | 1,128.6 | 110.98 | 9.01 | 1,687.2 | 0.83x |
| **D. Both native** | 1 | 384.8 | 385.8 | 54.23 | 18.44 | 662.1 | 2.12x |
| **D. Both native** | 2 | 256.9 | 257.9 | 32.15 | 31.10 | 423.3 | 3.32x |
| **D. Both native** | 4 | 209.1 | 210.1 | 22.46 | 44.52 | 327.0 | 4.30x |
| **D. Both native (selected)** | **8** | **206.3** | **207.3** | **19.94** | **50.14** | **312.3** | **4.50x** |
| **D. Both native** | 12 | 251.1 | 252.1 | 23.49 | 42.56 | 374.4 | 3.76x |
| **E. Pinned llama.cpp** | 1 | 157.5 | 157.7 | 28.99 | 34.49 | 304.9 | 4.61x |
| **E. Pinned llama.cpp** | 4 | 45.5 | 45.8 | 12.87 | 77.73 | 111.5 | 12.61x |

**Selection:** 8 workers. It has the best complete-model total6 (312.3 ms) and decode
(19.94 ms/token); 4 workers is within 5% on total (327.0 ms), 12 workers regresses.
The 009H natural-language answer is unchanged (`"Hello! How can I help"`).

**Worker scaling (both-native):** 1w 54.23, 2w 32.15, 4w 22.46, 8w 19.94, 12w 23.49
ms/token. The SSM kernels run on the calling worker and add no pool dispatch; the
existing worker pool still only partitions the Q8_0/FP16/BF16 GEMVs.

**Memory:** no new large allocations. The binary64 decay buffer is `n_v * 8` bytes per
linear layer (144 B for 0.8B, 384 B for 27B); model/state RSS remains at the 009H
level: **1,243,873,280 B (1,186.3 MB)** maximum RSS for both A and D at 8
workers, measured with `/usr/bin/time -l` (`evidence/rss-*.txt`).

---

## 6. Rounding investigation (secondary)

`rms-norm-f32-ggml` is implemented separately, and Qwen norms now dispatch through
`op-rmsnorm` so the mode is explicit. Default remains the mathematical portable
single-rounding reference. On the archived 19-position workload:

| Metric | Portable default | GGML-matched two-node |
|---|---:|---:|
| Top-1 | 19/19 | 19/19 |
| Max rel | 0.029415 | **0.028495** |
| Max abs | 0.820072 | **0.765183** |
| Min cosine | 0.998079 | **0.998924** |
| Abs > 0.5 | 6, 9, 10 | 6, 9, 10 |
| Cosine < 0.9995 | 6, 8, 10 | **6, 10** |

The variant improves agreement and resolves position 8, but the late-position
discrepancies **remain**. No historical tolerance was changed; see
`rounding-investigation.md` and `rounding-results.json`.

---

## 7. Programmability and state preservation

- Loading `apple-arm64` preserves user-defined `op-ssm-delta`/`op-ssm-conv`; explicit
  `backend-activate-op` replaces them, and direct restoration returns to portable.
- Native and portable executions are bit-identical, so observation-only hooks,
  reset/replay, prefill-vs-step, rebuild and 1w-vs-4w remain identical.
- Replacement of either operation invalidates `q35r-sig`/`q35m-sig`; the focused
  driver verifies the backend never silently swaps an active operation.
- The convolution hook is still called after the operation, before split/L2.

---

## 8. Regressions

- Focused 009H.1 suite: **8/8** passed (synthetic 0.8B/27B dims, independent
  references, actual conv weights, multi-token bit identity, A/B/C/D, RMSNorm
  variant, archive integrity).
- Broad `unittest discover`: **161/161** passed (`153` previous + `8` new), in
  `715.6` s.
- All historical `experiments/` files from `bd7099f` are unchanged; only
  `experiments/009h1-native-recurrent/` is new. Archive manifest and regression log
  are in `regression-results.json` and `evidence/`.

---

## 9. Limitations and negative results

- The 27B model was **not executed**. The `48:16` arithmetic is exercised on synthetic
  `nv=48, nk=16, sk=128` data and an independent f64 reference under the established
  portable `h mod n_k` mapping. Whether pinned `llama.cpp` uses that or a grouped
  `h / (n_v/n_k)` mapping is not verified without 27B execution and remains 009I.
- 12 workers regress (23.49 vs 19.94 ms/token); 8 workers is selected.
- Single-threaded SSM kernels are not parallelized across heads. At 0.8B they are
  ~2.2 ms/token total; on 27B they may become the bottleneck and are a candidate for
  the head-partitioned pool in 009I.
- Convolution still calls the platform binary64 `exp` per channel to reproduce the
  established SiLU rounding. A hand-vectorized exponential was not attempted; it is
  unnecessary at ~30 µs/layer.
- GGML-matched RMSNorm reduces but does not eliminate late-position discrepancies.
- No candidate was rejected for correctness; the rejected designs were the FP32
  decay boundary (failed `009G.2`) and the ten-argument libcc ABI (crashed).

---

## 10. Reproduction

```sh
# Build both native libraries and the pinned reference helpers
sh backends/apple-arm64/build.sh

# Focused 009H.1 acceptance suite (8 tests, ~10 s)
python3 -m unittest -v tests.test_qwen_ssm_009h1

# Existing native acceptance suite (8 tests, ~55 s)
python3 -m unittest -v tests.test_qwen_native_009h

# Broad regression discovery
python3 -m unittest discover -s tests -p 'test_*.py' -v

# Evidence drivers (archived under experiments/009h1-native-recurrent/tools/)
#   bench-iso-009h1.fs       isolated per-layer kernels
#   bench-model-009h1.fs     A/B/C/D + worker scaling
#   rmsnorm-19-009h1.fs      portable vs GGML-matched 19-position logits
#   compare-layers-009h1.py  multi-token portable/native block dumps
#   check-complete-009h1.py  A/B/C/D complete-model bounds
```
