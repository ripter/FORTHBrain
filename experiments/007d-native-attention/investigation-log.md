# Experiment 007D — Investigation Log

## 1. Decomposing Portable Cached Attention Costs
- Fresh baseline profiling (`ctx = 512`, `4T_lmhead`): `52.9 ms` of attention split into `21.4 ms` (`40%`) scalar `dot-f32`, `29.9 ms` (`57%`) scalar `V`-accumulation, and `1.58 ms` (`3%`) `softmax-f32`.
- **Candidate A (`dot-forth-native`)** cut `dot` `10×–12×` (`21.4 → 2.10 ms` at `ctx = 512`; `52.6 → 4.35 ms` at `ctx = 1023`), confirming Experiment 001's kernel works cleanly, but still paid `270 * ctx` Forth→C libcc calls (`2×` slower than Candidate B's `dot`) and left `V`-accumulation (`30–65 ms`) untouched.

## 2. Candidate B (`neon-stages`) vs. Candidate C (`neon-gqa3`) Crossover
- **Candidate B** keeps all 64 floats of `Q[h]` (scoring) or `out[h]` (V-sum) resident in `v16..v31` across all `n_valid` positions with zero intermediate L1 output traffic:
  - Cuts `dot` `24×–30×` (`1,518 → 43 µs` at `ctx=37`; `52,616 → 1,841 µs` at `ctx=1023`) and `vsum` `30×–53×` (`2,138 → 40 µs` at `ctx=37`; `66,469 → 1,838 µs` at `ctx=1023`).
  - Beats independent C NEON `attn_cached_full_c_neon` at `ctx = 1..64` (`5.3` vs `7.0 µs` at `ctx=32`; `10.2` vs `10.4 µs` at `ctx=64`)!
- **Candidate C** loads each `K[s]` and `V[s]` once per 3 query heads (`3×` less KV bandwidth) at the cost of L1 read-modify-write on `o0..o2` (`768` B):
  - At `ctx <= 128` (KV fits in L2), `CandB` edges `CandC` (`3.581` vs `3.610 ms` at `ctx=64`; `3.923` vs `3.940 ms` at `ctx=128`).
  - At `ctx >= 256` (30-layer KV exceeds L2), **`CandC` overtakes `CandB`** (`4.579` vs `4.675 ms` at `ctx=256`; `6.129` vs `6.192 ms` at `ctx=512`; **`9.564` vs `10.045 ms` at `ctx=1023`** — `5.0%` faster!).
- Kept `CandB` as default (fastest at `ctx <= 128`, general `nh/nkv/hd` support) while keeping `CandC` (`attn-use-neon-gqa3`) interactively selectable for long contexts!

## 3. Issues Caught & Fixed During Development
- **NULL-pointer prewarm safety** in `generate-attn-cached.fs`: added `cbz x2, Lv1_done` / `cbz x4, Lv3_done` before zeroing/storing so `0 0 ...` libcc main-thread prewarm is crash-proof.
- **Monotonic `brain-gen-id` guard** (`src/brain.fs`, `model-forward.fs`, `tokenizer.fs`, `kv-cache.fs`): verified in `test_02` that closing and reopening the exact same GGUF file invalidates old model/KV bindings even if `mmap` reuses the exact same virtual address.
- **FP32 FMA reduction nuance on `seq16`**: `CandB` vs portable cached is `0.0` bit-identical on `seq1..seq3`, `cos = 0.99974–0.99999` on `seq8..seq128`, and `56/56` exact on all 3 greedy generation prompts; on `seq16` (`0.01`-logit tie margin from Exp 007), a `~1e-7` FP32 FMA difference flipped Top-1 while keeping `cos = 0.99993` and `5/5` Top-5 overlap.
- **Unexpectedly neat REPL demo observation**: masking query head 0 (`mask-head0-attn`) on `"What is the capital of France?"` produced `"The capital of France is Paris."` followed immediately by `<|im_end|>` (`id=2`), cleanly stopping the model's verbose elaboration right after the factual answer!
