# 009I.6.R — Actual Qwen3.8-27B Qualification (bounded real-model validation)

**Result: the 009I.6 native elementwise and normalization integration is verified on the actual
27B Brain. The 009I.6 projection of `1.30–1.36×` complete-prefill improvement is confirmed in
direction and approximately in magnitude: two independent runs measured `1.32–1.35×`
(`--elem native` / `--gemm r002 --elem native`, run A, memory-rich host state) and
`1.25–1.31×` (run B, immediately after a 55.8 GB `llama.cpp` process, with about 7 GB in the
memory compressor). The honest measured range is therefore `1.25–1.35×` prefill and
`1.09–1.10×` generation.**

**Model used:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no Claude/Anthropic model or subagent.
**Starting HEAD:** `b986f5661a6c65921f27caec1127ef951031f41b`.

## 1. Host-resource decision

009I.6 did not load the 27B because an owner-operated `llama-server` was resident. This review
re-examined the host before deciding:

| Check (2026-12-13, 16:06 local) | Value |
|---|---|
| Owner service | `llama-server` PID 2062, `Qwen4-35B-A3B-UD-Q8_K_XL.gguf`, `-ngl 999`, port 8080, RSS 46.27 GB |
| Owner service activity | 0.0–0.1 % CPU, no established connections (LISTEN only) |
| Memory | `memory_pressure`: system-wide free 94 %; `vm.swapusage` used 20.44 MB (unchanged before and after) |
| Power / thermal | AC power, battery 100 %; no thermal or performance warning recorded |
| Competing compute | none beyond this review's own sequential runs |

Decision: the 27B (31.46 GB mmap, about 30 GB resident) could be loaded without memory pressure
while leaving the owner service untouched, so a **bounded** real-model validation was run. The
run was sequential (never overlapping another heavy process), the owner service was never
signalled, and port 8080 was never bound. Host snapshots before and after:
`logs/host-state-qwen27b-qualification-009i6r-{pre,post}.txt`.

## 2. Configuration

| Item | Value |
|---|---|
| Model | `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (31,457,991,680 bytes; SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`, recomputed during this review and identical to the 009I.4A/009I.4D/README records; `logs/qwen27b-model-sha256.txt`) |
| Loader | ordinary `fb-open` (no experimental flag); open time 0.150 s |
| Workers / batch | 10 / 8 |
| Context capacity | 4096 (explicit; the owner's 16384 production capacity was not used, to bound memory) |
| Sampling | greedy, stream off, state reuse on |
| Prompts | W3: the historical 55-token token sequence used by the pinned `llama.cpp` comparison; card: the synthetic "Sera Voss" character-card prompt from 009I.6 (185 tokens) |
| Comparison | complete logits: all 248,320 logits (993,280 bytes) per case |
| Probe | `probes/009i6r-qwen27b-qualification.fs` (new; written for this review; first exercised on the 0.8B model) |
| Runs | **Run A:** 3 timed repetitions per configuration, 347 s, memory free 94 %, swap 20.44 MB. **Run B:** 5 timed repetitions, 469 s, memory free 91 %, swap 26.38 MB, about 7 GB in the compressor (it followed the 55.8 GB `llama.cpp` repack run). Both runs repeated all 14 parity cases. |

## 3. Numerical equivalence and production invocation

**14/14 complete-logit cases: `bytes_differ = 0`.**

| Case | Configuration | Result |
|---|---|---|
| `elem.w3.pre` | elem native, B=8 | 0 differing bytes |
| `elem.w3.dec2` | elem native, B=8, 2 generated tokens | 0 |
| `elem.card.pre` | elem native, B=8, 185 tokens | 0 |
| `r002elem.w3.pre` | `--gemm r002 --elem native` | 0 |
| `r002elem.w3.dec2` | same, 2 generated tokens | 0 |
| `r002elem.card.pre` | same, 185 tokens | 0 |
| `strictr002elem.w3.pre` | strict + r002 + elem native | 0 |
| `incumbent.B1.w3.pre` | incumbent, sequential B=1 (reference path) | 0 |
| `r002elem.B16.partial.w3.pre` | B=16 with partial final batch (55 = 3×16 + 7) | 0 |
| `incr.card.pre` | incremental reuse: 32 tokens reused, no replay | 0 |
| `edited.replay.w3.pre` | edited history forces full replay | 0 |
| `cont.w3.step2` | committed decode continuation | 0 |
| `sw.inc2elem.w3.pre` | incumbent → elem-native mid-conversation (state invalidated, replay) | 0 |
| `dyn.w3.pre` | dynamic-context dirty-slot reset | 0 |

Additional assertions inside the probe (the probe exits non-zero on any failure; it exited 0):
signature and cache invalidation in both directions, rejection of an unqualified custom
`op-matmul-f16`, dirty-slot reset byte counts proportional to dirty slots, and intact KV tails
beyond the dirty range. Dynamic-context reset: 55 dirty slots → 7,209,400 bytes cleared;
185 dirty slots → 24,249,800 bytes; 131,080 bytes per slot.

**Actual production invocation** (counting proxies around the bound native words, W3 prefill of
55 tokens at `nw=10`, `B=8`):

| Operation | Invocations | Consistency check |
|---|---:|---|
| `op-rmsnorm` | 158,401 | 2,880 per token across 64 layers |
| `op-silu-mul` | 3,088 | 6 full batches × (64 contiguous `B·ff` + 48×8 GDN) + one 7-token batch = 3,088 |
| `op-sigmoid-mul` | 880 | 16 full-attention layers × 55 tokens |
| `op-vec-add` | 896 | 2 residual adds × 64 layers × 7 batches |

The elementwise and normalization operations are therefore genuinely executed by the new
kernels during 27B prefill, and the batched contiguous `B·ff` and `B·d` call sites are in use.

**Not verified on the 27B in this bounded run:** portable fallback (`fb-use-portable`; portable
27B prefill is impractical), `nw = 1`, and context capacities other than 4096. All three are
covered on the 0.8B model (see `persistent-state-verification.json`).

## 4. Measured performance (clean host, sequential)

Each timed run generates 8 greedy tokens and is checked for 0-byte logit parity against the
incumbent reference; **all timed runs in both runs had `bytes_differ = 0`** (18 runs in A,
30 runs in B). All 15 W3 timed runs of run B generated the token IDs
`9, 256, 2972, 10327, 7428, 770, 20675, 92217`, the same sequence printed by the pinned
`llama.cpp` driver on the identical token sequence (see `matched-cpu-benchmark.md`).

### Run A (3 repetitions; memory free 94 %)

W3 (55 prompt tokens):

| Configuration | Prefill median (ms) | min–max (ms) | CV | Prefill tok/s | Speedup | Decode median (ms, 8 tokens) | Decode tok/s (7 forwards) |
|---|---:|---|---:|---:|---:|---:|---:|
| incumbent | 3,930.9 | 3,927.3–3,936.4 | 0.10 % | 13.99 | 1.000 | 1,872.4 | 3.74 |
| `--elem native` | 2,987.2 | 2,936.3–2,995.2 | 0.88 % | 18.41 | **1.316** | 1,711.5 | 4.09 |
| `--gemm r002 --elem native` | 2,917.3 | 2,876.8–2,922.1 | 0.70 % | 18.85 | **1.347** | 1,708.9 | 4.10 |

Card prompt (185 prompt tokens):

| Configuration | Prefill median (ms) | min–max (ms) | CV | Prefill tok/s | Speedup | Decode median (ms, 8 tokens) | Decode tok/s (7 forwards) |
|---|---:|---|---:|---:|---:|---:|---:|
| incumbent | 13,528.9 | 13,520.5–13,530.0 | 0.03 % | 13.67 | 1.000 | 1,896.8 | 3.69 |
| `--elem native` | 10,263.5 | 10,200.1–10,468.5 | 1.11 % | 18.03 | **1.318** | 1,731.5 | 4.04 |
| `--gemm r002 --elem native` | 10,187.0 | 10,161.8–10,373.9 | 0.92 % | 18.16 | **1.328** | 1,733.4 | 4.04 |

### Run B (5 repetitions; memory free 91 %, about 7 GB in the compressor)

W3 (55 prompt tokens):

| Configuration | Prefill median (ms) | min–max (ms) | CV | Prefill tok/s | Speedup | Decode median (ms, 8 tokens) | Decode tok/s (7 forwards) |
|---|---:|---|---:|---:|---:|---:|---:|
| incumbent | 3,955.9 | 3,934.4–3,974.8 | 0.39 % | 13.90 | 1.000 | 1,883.1 | 3.72 |
| `--elem native` | 3,102.8 | 3,011.8–3,116.4 | 1.53 % | 17.73 | **1.275** | 1,731.0 | 4.04 |
| `--gemm r002 --elem native` | 3,028.6 | 2,956.7–3,049.5 | 1.07 % | 18.16 | **1.306** | 1,729.6 | 4.05 |

Card prompt (185 prompt tokens):

| Configuration | Prefill median (ms) | min–max (ms) | CV | Prefill tok/s | Speedup | Decode median (ms, 8 tokens) | Decode tok/s (7 forwards) |
|---|---:|---|---:|---:|---:|---:|---:|
| incumbent | 13,600.3 | 13,583.8–13,621.0 | 0.09 % | 13.60 | 1.000 | 1,908.8 | 3.67 |
| `--elem native` | 10,845.2 | 10,565.3–10,865.0 | 1.04 % | 17.06 | **1.254** | 1,757.8 | 3.98 |
| `--gemm r002 --elem native` | 10,573.8 | 10,435.5–10,713.5 | 0.88 % | 17.50 | **1.286** | 1,749.5 | 4.00 |

### Run-to-run difference

Between run A and run B the incumbent prefill moved by 0.6 % (W3) and 0.5 % (card), while the
native configurations moved by 3.8–5.7 %. The host snapshots show that run B started with
`PhysMem: 103G used (3493M wired, 6952M compressor), 24G unused` versus
`121G used (3460M wired, 3879M compressor), 6312M unused` for run A — the state left by the
55.8 GB `llama.cpp` repack run immediately before it. The most plausible explanation is memory
compression and page-cache re-faulting of the mmap'd weights affecting the faster
configurations more (they are closer to the memory-bandwidth limit). No thermal warning was
recorded in either run. This is a benchmark-integrity observation: **large processes leave the
host in a state that costs the native configurations about 4–5 % for at least one subsequent
27B run.** Public numbers should use the conservative range and state the host state.

Decode convention: the `llama.cpp` reference driver reports `forward_calls / decode_time` with
`forward_calls = generated − 1`; the same convention is used here (7 forwards for 8 generated
tokens). Using 8/decode instead would give 4.19–4.27 / 4.55–4.67 / 4.55–4.68 tok/s on W3.

### Generation non-regression

Decode improved by `1.09–1.10×` in every configuration of both runs; there is no decode
regression. The committed decode continuation (`cont.w3.step2`) is bit-identical.

## 5. Projection versus measurement

| Quantity | 009I.6 modeled (synthetic shapes) | 009I.6.R measured (real 27B) |
|---|---|---|
| Elementwise + norm share of a 27B `B=8` batch before | 25.47 % (`129,904 µs`) | not separately instrumented in this run |
| Prefill improvement, `--elem native` | 1.300× | **1.254–1.318×** (two runs, four prompt/config cells) |
| Prefill improvement, `--gemm r002 --elem native` | ≈1.36× | **1.286–1.347×** |

The projection was accurate to within about 2 % in run A and optimistic by about 4–6 % in run
B. From this point the 27B improvement is a **measured** result in the range `1.25–1.35×`, not
a projection. The earlier 009I.6 statement that 27B numbers "come from exact synthetic tensor
shapes + reconciled batch model" now applies only to the per-operation breakdown, not to the
end-to-end speedup.

The incumbent baseline also reproduces the historical 009I.4D measurement of the same W3 prompt
at `B=8`, `nw=10` (3.916 s, 14.05 tok/s, decode 3.67 tok/s) within 0.4–1.0 % (prefill) and
1.4–1.9 % (decode), which supports using the historical `llama.cpp` comparison as a baseline
for the updated one in `matched-cpu-benchmark.md`.

## 6. Limitations of this qualification

1. Three (run A) and five (run B) timed repetitions per configuration; the 009I.5C.R closure
   criterion C3 asks for `n ≥ 5`, which run B satisfies for both prompts.
2. Run B executed in a host memory state left by a preceding 55.8 GB process and shows 4–5 %
   lower native-configuration throughput (see above). A dedicated clean-host run with nothing
   else loaded beforehand is still the right basis for a headline number.
3. Context capacity 4096, not the owner's 16384. Capacity affects KV allocation, not the
   measured short-prompt prefill; a 16K run was not performed.
4. One host, one model file, one operating-system build; the owner service was resident but idle.
5. `nw = 1`, portable fallback and other capacities were not run on the 27B.

Raw logs: `logs/qwen27b-qualification-009i6r.log` (run A) and
`logs/qwen27b-qualification-reps5-009i6r.log` (run B); summarized in
`independent-performance-results.json` (`qwen38_27b_complete_model`).
