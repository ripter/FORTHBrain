# Experiment 007D — Native Cached Attention Optimization (`SmolLM2-135M-Instruct-Q4_0.gguf`)

## 1. Executive Summary

Experiment 007D eliminates the dominant remaining inference bottleneck identified by Experiment 007C — portable scalar cached attention (`94.6%` of decode time at `ctx = 512`) — by implementing Forth-authored ahead-of-time ARM64 NEON cached attention kernels (`src/arm64/generate-attn-cached.fs` → `build/libforth_attn_cached.dylib`) integrated cleanly through the existing `Defer op-attn-cached` boundary, while preserving the portable reference implementation, cache validity guarantees, and live interactive programmability.

Key measured outcomes on Apple M3 Max (`gforth 1.0.2 arm64`, macOS, AC power, `15` samples/config, zero thermal throttling):

1. **`24×–27×` Faster Per-Layer Cached Attention — Matching/Beating Optimized C at `ctx <= 64`**:
   - Isolated 1-layer cached attention drops from `137.9 → 5.3 µs` at `ctx = 32` (`26.0×`, faster than C NEON `7.0 µs`), `275.2 → 10.2 µs` at `ctx = 64` (`27.0×`, faster than C NEON `10.4 µs`), `2,367 → 94.8 µs` (`CandC`) / `106.6 µs` (`CandB`) at `ctx = 512` (`22.2×–25.0×`), and `4,710 → 184.3 µs` (`CandC`, `8.53 GB/s` logical KV throughput) at `ctx = 1024` (`25.6×`).
2. **Up to `12.9×` Faster Complete Incremental Decode (`285–306 tok/s` Short/Chat; `162–163 tok/s` at `ctx = 512`; `100–105 tok/s` at `ctx = 1023`)**:
   - Single incremental decode step (`4T_lmhead`):
     - `ctx = 8`: `4.226 → 3.323 ms` (**`300.9 tok/s`**, `1.27×`)
     - `ctx = 32`: `6.722 → 3.425 ms` (**`292.0 tok/s`**, `1.96×`)
     - `ctx = 128`: `18.907 → 3.923 ms` (**`254.9 tok/s`**, **`4.82×`**)
     - `ctx = 512`: `57.157 → 6.192 ms` (`CandB`) / **`6.129 ms` (`CandC`, `163.2 tok/s`, `9.33×`)**
     - `ctx = 1023`: `123.06 → 10.045 ms` (`CandB`) / **`9.564 ms` (`CandC`, `104.6 tok/s`, `12.87×`)**
   - End-to-end cached generation (`4T_lmhead`):
     - `raw_5p_16g`: **`68.68 ms`** total, **`298.3 tok/s` incremental decode** (within **`1.10×` of `1T` pinned `llama.cpp` `328.8 tok/s`**!).
     - `chat_37p_16g`: **`171.2 ms`** total (`1.82×` over Exp 007C `312.4 ms`; `16.3×` over Exp 007B uncached!), **`285.4 tok/s` incremental decode** (within **`1.15×` of `1T` pinned `llama.cpp` `328.4 tok/s`**!).
     - `chat_37p_64g`: **`355.9 ms`** total (`2.41×` over Exp 007C `857.9 ms`), **`276.3 tok/s` incremental decode** (`179.8 tok/s` e2e).
   - Sequential prompt prefill improves automatically: `prefill_37`: `187.3 → 115.8 ms` (`1.62×`, `319.6 tok/s`), `prefill_128`: `1,351 → 429.6 ms` (`3.14×`), `prefill_256`: `4,545 → 958.5 ms` (**`4.74×`**, `267.1 tok/s`)!
3. **Full Correctness, Monotonic `brain-gen-id` Safety & Interactive Head-0 Ablation**:
   - All 14 synthetic edge cases + unaligned (`+4 B`) real `blk.0`/`blk.15` K/V pass strictly (`max_abs <= 1e-5`); `56/56` exact greedy generation match vs portable cached, uncached FORTHBrain, and pinned `llama.cpp` uncached; preserved full-portable path remains **`0.0` bit-exact** vs Python oracle.
   - Added monotonic `brain-gen-id` counter (`src/brain.fs`) rejecting stale caches across `brain-close` → `brain-open` even if `mmap` reuses the same virtual address.
   - Live single-session REPL demo ([repl-transcript.txt](repl-transcript.txt)) switches portable ↔ `neon-stages` ↔ `neon-gqa3`, ablates query head 0 (`mask-head0-attn`), and restores `16/16` exact baseline output.

---

## 2. Candidate Comparison & Context-Length Scaling

### 2.1 Isolated 1-Layer Cached Attention (`summary-results.csv`, Median Latency & Logical KV Throughput)

| `ctx` | Portable Forth | Cand A (`dotnative`) | Cand B (`neon-stages`) | Cand C (`neon-gqa3`) | Opt C NEON (`full`) | `CandB` / `CandC` Logical KV `GB/s` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `3.8 µs` | `2.8 µs` | `0.4 µs` | **`0.3 µs`** | `3.7 µs` | `3.54` / `4.83` |
| `8` | `34.3 µs` | `21.4 µs` | `1.5 µs` | **`1.4 µs`** | `4.5 µs` | `8.46` / `8.57` |
| `32` | `137.9 µs` | `85.8 µs` | **`5.3 µs`** | `5.6 µs` | `7.0 µs` | **`9.30`** / `8.81` |
| `64` | `275.2 µs` | `171.3 µs` | **`10.2 µs`** | `11.1 µs` | `10.4 µs` | **`9.60`** / `8.83` |
| `128` | `554.8 µs` | `344.0 µs` | `23.6 µs` | **`23.4 µs`** | `18.8 µs` | `8.33` / `8.40` |
| `256` | `1,178 µs` | `690.6 µs` | `49.7 µs` | **`48.1 µs`** | `36.6 µs` | `7.91` / `8.17` |
| `512` | `2,367 µs` | `1,382 µs` | `106.6 µs` | **`94.8 µs`** | `72.6 µs` | `7.38` / `8.30` |
| `1024` | `4,710 µs` | `2,763 µs` | `194.4 µs` | **`184.3 µs`** | `144.5 µs` | `8.09` / **`8.53`** |

### 2.2 Complete Incremental Decode Step Scaling (`context-scaling-results.csv`, `4T_lmhead`)

| `ctx` | Exp 007C Baseline | Cand A (`dotnative`) | Cand B (`neon-stages`, `1T`) | Cand B (`neon-stages`, `4T`) | Cand C (`neon-gqa3`, `4T`) | Best Decode `tok/s` (Speedup) |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `3.465 ms` | `3.372 ms` | `3.486 ms` | **`3.267 ms`** | `3.274 ms` | **`306.1 tok/s`** (`1.06×`) |
| `8` | `4.226 ms` | `3.865 ms` | `3.544 ms` | **`3.323 ms`** | `3.332 ms` | **`300.9 tok/s`** (`1.27×`) |
| `32` | `6.722 ms` | `5.407 ms` | `3.659 ms` | **`3.425 ms`** | `3.440 ms` | **`292.0 tok/s`** (`1.96×`) |
| `64` | `10.082 ms` | `7.511 ms` | `3.807 ms` | **`3.581 ms`** | `3.610 ms` | **`279.3 tok/s`** (`2.82×`) |
| `128` | `18.907 ms` | `11.640 ms` | `4.185 ms` | **`3.923 ms`** | `3.940 ms` | **`254.9 tok/s`** (**`4.82×`**) |
| `256` | `30.344 ms` | `20.102 ms` | `5.023 ms` | `4.675 ms` | **`4.579 ms`** | **`218.4 tok/s`** (**`6.63×`**) |
| `512` | `57.157 ms` | `37.197 ms` | `6.663 ms` | `6.192 ms` | **`6.129 ms`** | **`163.2 tok/s`** (**`9.33×`**) |
| `1023` | `123.057 ms` | `71.354 ms` | `10.341 ms` | `10.045 ms` | **`9.564 ms`** | **`104.6 tok/s`** (**`12.87×`**) |

### 2.3 End-to-End Generation & Post-Optimization Profiling (`summary-results.csv`, `profiling-results.csv`)

| Workload | FORTHBrain 007D (`1T`) | FORTHBrain 007D (`4T_lmhead`) | Exp 007C Baseline (`4T_lmhead`) | Pinned `llama.cpp` Cached (`1T` / `4T`) |
|---|---:|---:|---:|---:|
| `raw_5p_16g` (total / decode `tok/s`) | `72.3 ms` / `280.7` | **`68.7 ms` / `298.3`** | `85.9 ms` / `225.3` | `55.5 ms` (`328.8`) / `28.9 ms` (`598.2`) |
| `raw_5p_64g` (total / decode `tok/s`) | `262.0 ms` / `269.0` | **`245.9 ms` / `288.1`** | `471.7 ms` / `142.0` | `197.3 ms` (`336.3`) / `107.2 ms` (`608.8`) |
| `chat_37p_16g` (total / decode `tok/s`) | `175.1 ms` / `268.0` | **`171.2 ms` / `285.4`** | `312.4 ms` / `128.1` | `102.6 ms` (`328.4`) / `41.3 ms` (`598.3`) |
| `chat_37p_64g` (total / decode `tok/s`) | `372.3 ms` / `258.5` | **`355.9 ms` / `276.3`** | `857.9 ms` / `96.4` | `244.3 ms` (`336.2`) / `119.7 ms` (`609.3`) |

*Post-optimization decode profile (`CandB_4T_lmhead`, `profiling-results.csv`):*
- At `ctx = 37` (`3.29 ms`): `ffn` `57.9%` (`1.91 ms`), `qkv+o` `15.9%` (`0.52 ms`), `other (rn/res)` `9.3%` (`0.31 ms`), `lm_head` `7.6%` (`0.25 ms`), **`attn` `6.1%` (`0.20 ms`: `43 µs` dot + `119 µs` sm + `40 µs` vsum)**, `rope` `3.0%` (`98 µs`).
- At `ctx = 512` (`6.25 ms`): `ffn` `31.4%` (`1.96 ms`), `attn` `48.8%` (`3.05 ms`: `802 µs` dot + **`1,462 µs` (`23.4%`) scalar softmax** + `787 µs` vsum), `qkv+o` `8.8%` (`0.55 ms`), `other` `4.9%`, `lm_head` `4.4%`.
- At `ctx = 1023` (`9.85 ms`): `attn` `67.7%` (`6.66 ms`: `1.84 ms` dot + **`2.98 ms` (`30.3%`) scalar softmax** + `1.84 ms` vsum), `ffn` `19.8%` (`1.95 ms`).

---

## 3. Explicit Answers to All 15 Final Report Questions

1. **Which parts of portable attention were responsible for its high execution cost?**
   At `ctx = 512`, `97%` of portable attention's `52.9 ms` was split between scalar Forth `V`-accumulation (`29.9 ms`, `57%`) and scalar Forth `dot-f32` (`21.4 ms`, `40%`), with scalar `softmax-f32` at `1.58 ms` (`3%`).
2. **Could existing native FP32 kernels be reused effectively?**
   Partially: Candidate A reused Experiment 001's `dot-forth-native` cleanly to cut `dot` `10×–12×` (`21.4 → 2.10 ms` at `ctx=512`), but per-position libcc dispatch (`270 * ctx` calls) left `dot` `2×` slower than Candidate B, and `V`-accumulation remained scalar.
3. **Which native attention implementation performs best?**
   **Candidate B (`neon-stages`)** wins for `ctx <= 128` (`3.27–3.92 ms`, `255–306 tok/s`, beating C NEON at `ctx <= 64`) and supports general `nh/nkv/hd`, while **Candidate C (`neon-gqa3`)** overtakes Candidate B at `ctx >= 256` (`4.58` vs `4.68 ms` at `256`, `9.56` vs `10.05 ms` at `1023`). Candidate B is the clean default with Candidate C selectable via `attn-use-neon-gqa3`.
4. **Does processing shared GQA heads improve performance?**
   Yes, specifically once the 30-layer KV cache outgrows L2 (`ctx >= 256`): sharing K/V loads cuts `ctx = 1023` decode latency by `5.0%` (`10.05 → 9.56 ms`) and isolated 1-layer attention by `11%` at `ctx = 512` (`106.6 → 94.8 µs`), whereas at `ctx <= 128` Candidate B's register-resident `out[0..63]` wins by `~0.5%`.
5. **Was softmax optimization necessary?**
   Not for short/medium contexts (`ctx <= 128`), where exact binary64 Forth `softmax-f32` is only `0.9%–10.1%` (`32–381 µs`). At `ctx = 512..1023`, scalar softmax rises to `23.4%–30.3%` (`1.46–2.98 ms`) — now the single largest attention sub-stage — and is cleanly documented for optional exact future acceleration rather than risking approximate `exp` error here.
6. **Do independent attention correctness tests pass?**
   Yes — all 14 synthetic edge cases (`ctx = 1..512`, `hd = 64/48/37`, identical keys, zeros, cancellation, `±500`), `+4` byte unaligned real `blk.0`/`blk.15` K/V, 64-byte sentinels, and input immutability pass strictly (`max_abs <= 1e-5`).
7. **Does complete-model numerical behavior remain correct?**
   Yes — `seq1..seq3` match portable cached `0.0` bit-for-bit; `seq8..seq128` match portable cached with `cos = 0.99974–0.99999` and pinned `llama.cpp` with `cos = 0.99815–0.99998` (`7/8` Top-1, with the single `seq16` swap on a `0.01`-logit tie retaining `5/5` Top-5); full-portable path remains **`0.0` bit-exact** vs Python.
8. **Does cached generation remain correct?**
   Yes — **`56/56` exact greedy token match** across all 3 prompts against portable cached, uncached FORTHBrain, and pinned `llama.cpp` uncached; `8 + N` continuation, fixed-seed reproducibility, EOG, and head-0 ablation + restoration all pass.
9. **Are portable and native implementations interactively replaceable?**
   Yes — live switching via `attn-use-portable`, `attn-use-dotnative`, `attn-use-neon-stages`, `attn-use-neon-gqa3`, and custom user words (`mask-head0-attn`) works in one Gforth session with zero restarts ([repl-transcript.txt](repl-transcript.txt)).
10. **Does the cache validity policy remain correct?**
    Yes — switching `op-attn-cached` immediately clears `kv-valid?` and rejects stale steps until `kv-reset`/`kv-rebuild`, and the new monotonic `brain-gen-id` rejects stale caches across `brain-close` → `brain-open` even on reused `mmap` virtual addresses.
11. **What is incremental generation performance at each context length?**
    `306.1 tok/s` (`ctx=1`), `300.9` (`ctx=8`), `292.0` (`ctx=32`), `279.3` (`ctx=64`), `254.9` (`ctx=128`), `218.4` (`ctx=256`), `163.2` (`ctx=512`), `104.6` (`ctx=1023`). End-to-end `chat_37p_64g`: `179.8 tok/s` (`276.3 tok/s` decode).
12. **What is the remaining gap relative to pinned `llama.cpp`?**
    Incremental decode (`285–298 tok/s`, `4T_lmhead`) is now within **`1.10×–1.15×`** of `1T` pinned `llama.cpp` (`328 tok/s`) and **`2.01×–2.10×`** of `4T` pinned `llama.cpp` (`598 tok/s`), while sequential prefill (`116 ms` at `37` tok) trails `4T` batched `llama.cpp` (`16.2 ms`) by `7.1×`.
13. **What are the principal remaining bottlenecks?**
    At `ctx <= 64`: fixed per-token native FFN (`58%`) and QKV/O (`16%`) GEMVs plus portable scalar `RMSNorm`/`SwiGLU`/`RoPE` (`~0.6 ms`). At `ctx >= 512`: exact scalar Forth `softmax-f32` (`23%–30%`), plus sequential single-token prefill vs batched GEMM.
14. **Is additional inference optimization necessary before a research preview release?**
    **No.** `~160–300 tok/s` interactive decode up to `512` tokens (`~105 tok/s` at `1023`) is already fast and fluid for REPL research.
15. **Are we ready for Experiment 008: practical neural activation research?**
    **Yes!** See [next-experiment.md](next-experiment.md).
