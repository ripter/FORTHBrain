# R003.G.2C — Strict BF16 Decode (GEMV) Candidates

Target: Q/K/V decode (B=1) with the incumbent contract
(`BF16-NUMERICAL-CONTRACT.md`). Raw data: `evidence/isolated/*.json` (final
kernel), `evidence/isolated-b*.json` (development), `evidence/kernel-qualification.json`.

## 1. Root cause established first

The incumbent decode cost is dominated by **per-row exact-integer fallback
stragglers**, not by the certified arithmetic itself
(`BASELINE-KERNEL-PROFILE.md` §3): 0.59–0.80 % of real rows fail the a6
certificate, and a single fallback row costs ~0.4–0.7 ms of latency-bound,
single-SIMD-group serial work. A faster certified path alone therefore cannot
move Q/K/V decode much; the certificate margin has to become tight enough that
fallbacks almost never happen.

## 2. Candidates

### A7 — three-level cascade, float4 over k (`bf16_a7_strict_dd_cert_s8_v4`) — **SELECTED**

8 lanes per row (incumbent geometry), each thread handling 4 contiguous `k`
per iteration; every vector component is exactly one incumbent lane, so
`sum_abs` is the incumbent-ordered magnitude sum. L1 double-single with the
incumbents' `2^-45·sum_abs` margin; L2 triple-single with exact low-part
handling and the tight `2^-53·(1+2^-20)·sum_abs` margin (tree-error bound);
L3 the unchanged exact integer path. Single guard test per component replaces
the incumbent's per-element branches. Production signature carries a 2-word
device counter buffer.

| B=1 shape | incumbent a6 µs | a7 µs | speedup | a7 GB/s (logical) | L2 rows / L3 rows |
|---|---:|---:|---:|---:|---:|
| Q 12288×5120 | 836.6 | **778.8** | 1.07× | 161.6 | 25 / 1 |
| K 1024×5120 | 532.7 | **95.7** | 5.57× | 109.5 | 1 / 0 |
| V 1024×5120 | 535.4 | **98.2** | 5.45× | 106.8 | 3 / 0 |

All shapes 0 bit differences vs CPU, Metal incumbent and Python reference.
With real 27B activations: 0.6–2.4 % of rows enter L2, 0.006–0.015 % reach L3
(device counters, whole-model drivers).

Why it is faster: the L1 pass costs about the same lane-operations per MAC as
a6 (float4 per thread does not reduce instruction count on a 32-lane GPU), but
it has no per-element branch, a single guard, 8-byte weight loads, and — most
importantly — ~99 % of the incumbent fallback rows are resolved by L2 at ≈ 45
lane-ops per MAC instead of ~10^3 integer operations per FMA.

**Q B=1 policy.** The isolated Q decode comparison is level (0.97–1.07× across
sessions) and depends on how many L3 rows a call contains (≈1.8 per real Q
decode call at the measured 0.015 % L3 rate, each a ≈0.4–0.7 ms straggler). The
first production policy therefore kept the incumbent for `B=1 ∧ M>2048`. The
paired same-process whole-engine comparison on real activations then showed a7
on Q decode faster in 5/5 repetitions at both 55 and 166 prompt tokens (decode
time ratio 0.905–0.915 against the incumbent, versus 0.934–0.940 with the
carve-out), so the carve-out was removed; `a7all` remains as an alias.

### A9 — L2-only entry (`bf16_a9_strict_tsq_cert_s8_v4`) — rejected

No L1 pass; every row runs the triple-single level. The idea was to remove
the L2 straggler for small M. Measured (development fixtures, same session):
K B=1 117 µs vs a7 93–210 µs; Q B=1 988 µs vs a7 1062 µs (within variance);
B=8 4.37–4.44 ms vs a7 2.12–2.27 ms; B=32 16.3–17.0 ms vs a7 8.3–9.2 ms.
The L2-only path costs ≈ 2× L1 per MAC, which is only affordable when *every*
call has an L2 straggler; a7's L2 straggler is at most ~0.2 ms. Kept in the
kernel file and in the qualification suite (0 differences vs a7).

### A8b2 — 2 tokens per weight load (`bf16_a8_strict_dd_cert_s8_v4_b2`) — decoded separately, see GEMM doc

### S16 — 16 lanes per row — exploratory, not retained

An early 16-lane-per-row variant (`a7s16`) gave 38 µs on a 10.5 MB K window
where the 8-lane variant measured 43–470 µs depending on fallback content, and
743 µs vs 772 µs on Q B=1 (early kernel revision, before the tail fix). Its
source was removed when the kernel was restructured around the single `r2c_row`
cascade and is **not archived**, so it has no reproducible evidence and no
claim is attached to it. The final a7 shows that the K/V B=1 window is already
latency-cheap (96 µs) once the L3 straggler is gone.

## 3. Candidates considered and not pursued

* **Uncertified double-single (`b1_dd_tree`) / FP32 / `simdgroup_matrix`
  kernels** from R003.F.3B: not strict (archived failures on cancellation and
  NaN fixtures); not revisited — a numeric contract change is outside this
  assignment. Hardware matrix instructions cannot express the binary64
  tree with a certifiable margin, so no new variant was attempted.
* **Float4 over tokens with a transposed activation layout**: would need a
  per-projection transpose pass in the engine; no measured basis, not built.
* **Splitting the exact fallback across threads**: the eight incumbent lanes
  are sequential binary64 chains, so they cannot be split without changing the
  reference; speculative splitting cannot be certified.
* **Making the exact level branch-free selectable integer code**: plausible
  (×2–4 on straggler cost) but requires a new exact-integer kernel and its own
  qualification; left as the next BF16 item in `R003G2D-HANDOFF.md`.
* **Output projection (`output.weight`)**: same kernel applies, but isolated
  gain is within noise (`M = 248,320` hides all stragglers and L1 ≈ a6), so the
  incumbent stays in production for `M ≥ 65536`.

## 4. What was *not* degraded

Certification strings, exponents and guards are the same as the incumbent or
tighter; the fast path is never used without the margin test; the exact level
is the unchanged production integer path; all 2,719,253 qualified outputs are
bit-identical to the CPU reference.
