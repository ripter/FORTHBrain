# R003.F.1 — Q8_0 Metal Kernel Design

Source: [`metal/kernels.metal`](metal/kernels.metal).  
Dispatch policy: [`forth/metal-backend.fs`](forth/metal-backend.fs) (`mt-select-dispatch`).

## 1. Why Incumbent `b1` Underutilized Apple M3 Max

The incumbent kernel `q8_0_projection_fused2` (`b1`) mapped **1 thread per output row**, reading 34-byte Q8_0 blocks via scalar `uchar` byte loads with no SIMD-group cooperation:
- Within each 32-thread SIMD group, adjacent threads read weight rows separated by `row_bytes = (K / 32) * 34` (e.g., `5,440 B` for `K = 5120`, `18,496 B` for `K = 17408`). Every single load transaction was uncoalesced.
- On `Qwen3.8-27B` `B = 1` real-tensor microbenchmarks, `b1` achieved only **`124.3 GB/s`** weighted across the 448 trunk projections (`68.4 GB/s` on `attn_qkv` `10240×5120`!) and **`176.03 GB/s`** inside the full 16-step decode profile.

## 2. Mandatory Hardware & MSL Correctness Invariants

1. **2-byte alignment only:** `sizeof(block_q8_0) == 34` (`34 mod 4 == 2`), so every odd block begins at an odd multiple of 2 bytes. No `short2*`, `int*`, or `uint*` casts are ever used. All vectorized loads use strictly 2-byte aligned `half` (scale) and `short` (pair of signed `int8` unpacked via `as_type<char2>`).
   - Verified across all 448 Q8_0 tensors in 27B and all 93 in 0.8B (`file_off % 64 == 0`, `row_bytes % 2 == 0`).
2. **Overflow-free `int32` dot accumulation:** `(-128) * (-128) = 16,384` fits in signed `int16`, whereas the sum of two such products (`32,768`) overflows `int16`. `q8_0_dot2_short` computes each product as `short(a) * short(b)` and widens to 32-bit `int` **before** adding.
3. **Uniform SIMD shuffles:** Every `simd_shuffle_down`, `simd_shuffle_xor`, and `simd_sum` executes unconditionally across all 32 lanes. Forth always dispatches `grid_x` and `threads_x` as exact multiples of 32 for every SIMD kernel (`exec_w = 32` verified on Apple M3 Max).
4. **Fast math OFF:** MSL compiles with `compile_flags = 0` (`fastMathEnabled = NO`).

## 3. Exact `fused2` Preservation Proof

Incumbent `b1` defines the exact numerical order per `(row, batch)`:
- Four integer SDOT lanes `sub in {0, 1, 2, 3}`, where lane `sub` sums exact products of bytes `[2 + sub*4 .. 5 + sub*4]` and `[18 + sub*4 .. 21 + sub*4]`.
- Independent `float4` accumulators `even` (blocks `0, 2, 4, ...`) and `odd` (blocks `1, 3, 5, ...`), each updated via IEEE-754 binary32 `fma(float(dot_sub), w_scale * x_scale, acc)`.
- Final combine: `acc = even + odd`, optional odd tail block (`blocks & 1`) accumulated via `fma`, then pairwise reduction `(acc.x + acc.y) + (acc.z + acc.w)`.

### Decode Winner (`B = 1`): `q8_0_projection_fused2_s32_r1` (`tg_x = 128`)

- **Mapping:** 32 threads (1 full SIMD group) per output row. `blk_idx = lane >> 2` (`0..7`), `sub = lane & 3` (`0..3`).
- **Coalesced 272-byte reads:** Each main-loop iteration reads **8 consecutive Q8_0 blocks** (`8 × 34 = 272` contiguous bytes) across all 32 lanes in parallel, computing `s = q8_0_scale_h(w) * q8_0_scale_h(x)` and exact `d = q8_0_sub_dot(w, x, sub)`.
- **Exact even/odd reduction:** Three uniform `simd_shuffle_down` pairs (`delta = 8, 16, 24`) gather block offsets into lanes `0..3` (`even`: `b+0, b+2, b+4, b+6`) and lanes `4..7` (`odd`: `b+1, b+3, b+5, b+7`), executing the **exact same 4 sequential `fma`s** per accumulator.
- **Tail & epilogue:** Remainder pairs (`block + 1 < blocks; block += 2`) run on lanes `0..7`; uniform `simd_shuffle_xor(acc, 4)` adds `even + odd`; odd final block (`block < blocks`) executes on lanes `0..3`; uniform `simd_shuffle_xor(acc, 1)` and `simd_shuffle_xor(acc, 2)` compute `(acc.x + acc.y) + (acc.z + acc.w)`.
- **Dispatch geometry:** `grid_x = M * 32`, `grid_y = B`, `threads_x = 128` (4 SIMD groups/threadgroup).

### Prefill Winner (`B >= 2`): `q8_0_projection_fused2_t8_r4` (`tg_x = 64`)

- **Mapping:** 8 threads per 4 consecutive output rows (16 rows per 32-thread SIMD group). `sub8 = lane & 7`, `parity = sub8 >> 2` (`0` = even, `1` = odd), `sub = sub8 & 3` (`0..3`).
- **Zero inner-loop shuffles + 4× activation reuse:** `sub8 0..3` accumulate `even` blocks and `sub8 4..7` accumulate `odd` blocks independently, loading each activation block (`half` scale + 4 `short`s) once into registers and reusing it across 4 rows (`row0..row0+3`, guarded for `M % 4 != 0`).
- **Epilogue:** Identical unconditional `simd_shuffle_xor(a, 4 / 1 / 2)` sequence for each valid row.
- **Dispatch geometry:** `grid_x = ((M + 15) / 16) * 32`, `grid_y = B`, `threads_x = 64`.

## 4. Why `opt` Switches on `B = 1` vs `B >= 2`

At `B = 1`, memory coalescing dominates — `f2_s32_r1` reaches **`287.7 GB/s`** weighted across 27B real tensors (**`2.31×`** faster than `b1`) and wins 6/7 0.8B tensors (**`2.3×–5.9×`** faster than `b1`).  
At `B = 16`, weight rows are already L2-resident across tokens, so register-to-register shuffles inside `f2_s32_r1`'s inner loop make it ~5% slower than `b1` on 27B. Switching to `f2_t8_r4` eliminates all inner-loop shuffles and reuses activations across 4 rows, beating **both** `b1` (~`1.10×` faster on 27B, `1.11×–1.81×` on 0.8B) and `f2_s32_r1` (~`1.15×` faster on 27B).

## 5. Forth Ownership & Runtime Switching

`mt-select-dispatch ( B M -- pipeline gx gy tx )` lives strictly in Forth (`forth/metal-backend.fs`); `metal/bridge.m` contains zero numerical kernels or scheduling policy. `mt-exec-id` hashes `mt-kernel-id` and all 5 pipeline handles so switching `opt ↔ b1 ↔ b4 ↔ simd_exp` always invalidates cached neural state (`state-invalidated`). Both `opt` and `b1` are qualified for incremental state reuse; `b4` and `simd_exp` are rejected with `backend-unqualified`.
