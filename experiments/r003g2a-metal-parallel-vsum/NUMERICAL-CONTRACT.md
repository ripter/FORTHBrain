# R003.G.2A — Strict Numerical Contract and Qualification

## 1. Declared incumbent contract

The optimized production candidate `r4d_attn_vsum_f32_exact_perdim` preserves
the existing strict V-accumulation contract from
`experiments/r003f4d-metal-full-attention/ATTENTION-NUMERICAL-CONTRACT.md`
verbatim. For each output element `(b, h, d)`:

```
nvalid = slot0 + b + 1
hkv    = h / (nh / nkv)          (floor; nh % nkv == 0)
acc    = +0.0f                   (uint 0x00000000)
for i = 0 .. nvalid-1:
    acc = fma_f32_strict(prob[b*nh+h][i], V[i][hkv*hd+d], acc)
out[b*hd*nh + h*hd + d] = acc bits
```

- `fma_f32_strict` is the incumbent `r4d_f32_fma_bits` exact IEEE binary32
  fused multiply-add, RNE, subnormals preserved, no FTZ/DAZ, ARM NaN
  propagation (signaling before quiet; FMA priority `c`, `a`, `b`; payload
  quieted/preserved; canonical quiet NaN for invalid operations).
- No cross-thread reduction; no reassociation; no tree sum; no reduced
  precision; no approximate tier.
- The optimized kernel changes only the parallel decomposition: one thread per
  output element `(b,h,d)` (grid `(hd, B*nh, 1)`, 32×1×1 threads) instead of
  one thread per `(b,h,64-dim group)` (grid `(ceil(hd/64), B*nh, 1)`).

Reference operations:
- strict Metal incumbent: `build`/archived shader symbol
  `r4d_attn_vsum_f32_exact` in
  `experiments/r003f4d-metal-full-attention/metal/kernels.metal`;
- actual native CPU operation: `attn_vsum_1h_forth_neon` in
  `build/libforth_attn_cached.dylib` (Forth-authored ARM64 NEON assembly);
- independent host C reference: `tools/vsum_cpu_ref.c` compiled with
  `-O1 -ffp-contract=off -fno-fast-math`.

Candidate production source: `metal/r003g2a-vsum-kernels.metal`; assembled
production shader: `metal/kernels.metal` (sha256
`72c372f3d5f22d71bc66882c938abf3efa54d5c27ec24a0d16fee9cc2612b54d`; archived
R003.F.4D shader unchanged, verified by assembly `--check`).

## 2. Qualification harness and acceptance gates

`tools/run_vsum_qualification.py` (structured output
`evidence/vsum-qualification.json`, raw run log
`evidence/vsum-qualification.log`) runs the production shader plus the
non-production negative-control shader appended only in the harness. Each
case dispatches incumbent and optimized GPUs, native CPU reference, and
independent C reference over identical input buffers/parameters, with:

- Non-overlapping output buffers for incumbent, optimized, and independent
  references; output binding at a nonzero 256-byte buffer offset with 256-byte
  prefix/suffix canary guards filled `0x5A`; output data region pre-poisoned
  `0xA5` so skipped writes are detected.
- Input buffers with 256-byte prefix/suffix guards (+ a 64 KiB prefix for the
  V layer-offset case); full input byte snapshots compared before/after every
  case (must be unchanged).
- Poisson quiet-NaN words `0x7FC0BEEF` in every unpopulated KV position and
  every probability tail beyond `nvalid`; any overread alters output bits.
- Repeatability: optimized and incumbent rerun into re-poisoned output buffers
  and compared bitwise.
- Forth-level stack/resource driver
  `forth/qualify-vsum-kernel.fs` checks `depth`/`fdepth` balance and live
  buffer/group counts across tail/partial-workgroup dispatch and repeats.

Acceptance gates (all mandatory):
1. **0 differing output bits** for optimized vs strict Metal incumbent, vs
   native CPU `attn_vsum_1h_forth_neon`, and vs independent C reference across
   every case (including exceptional-value fixtures).
2. **0 guard violations** (output guards, input canaries/immutability, poisoned
   unread slots/padding).
3. **Exact repeatability** for all repeated cases.
4. **Balanced data and floating-point stacks** and **0 leaked owned GPU
   buffers/groups** in the Forth driver (`depth_delta=0 fdepth_delta=0
   live_bufs=0 live_grps=0`).
5. **Deliberate negative controls all detected**: wrong output indexing,
   changed accumulation order (numerically observable), wrong query-to-KV head
   mapping, incorrect causal length, output corruption, and guard write.

## 3. Covered domain

### Models and context lengths (production capacity stride 4096)

Both real model shapes: 27B `nh=24,nkv=4,hd=256` (GQA group 6) and 0.8B
`nh=8,nkv=2,hd=256` (GQA group 4). B=1 `slot0=L-1` for `L ∈ {1, 2, 31, 32,
33, 55, 166, 547, 1352, 2048, 3071}` (22 cases) with production
`prob_stride=4096` and poisoned tail. 27B and 0.8B exceptional-value fixtures
`B=2, L_max=55` (2 cases).

### Batched causal prefill, partial batches, boundaries

12 batched cases: `B=32` at `slot0=0,30,31,32` (nvalid ranges 1..32, 31..62,
32..63, 33..64), partial final batches `B=9 slot0=47`, `B=7 slot0=55`,
`B=17 slot0=166`, `B=31 slot0=132`, and both 27B/0.8B shapes (`56 B=32`,
`B=7` etc.). Each row uses its own causal `nvalid=slot0+b+1`; probability
tails and KV slots beyond each row's causal length are poisoned.

### Sequential decode

46 sequential `B=1` steps at lengths 1..40 plus boundary positions 54/55/56 and
165/166/167, with growing populated KV prefix; all three references compared
at every step.

### Head dimensions, partial workgroups, tails

21 head dimensions `hd ∈ {1,2,3,7,15,31,32,33,47,63,64,65,95,127,128,129,255,
256,257,384,511}` at `B=2, nh=4, nkv=2, slot0=30`. Covers head dims below,
equal to, and not divisible by 32/64, real 256, and partial final
threadgroups/workgroups. `hd=64` also exercises the native CPU `hd==64` fast
path.

### GQA mappings, strides, offsets, isolation

10 GQA mappings `(nh,nkv) ∈ {(1,1),(3,1),(4,2),(6,2),(8,2),(12,4),(16,4),
(24,4),(24,8),(5,1)}` at `hd=256/65`, `B=3`, `slot0=32`. Nontrivial
probability stride (`stride=173` with `kv_cap=128`), 64 KiB prefix + 256-byte
guard V layer offset slice, and two independent context fixtures run
interleaved (context A/B outputs match their own references; buffers unchanged).

### Numerical distributions and exceptional values

Mixed fixtures cover dense normalized probabilities, all-zero rows, signed
`±0.0` probabilities, one-hot/concentrated (first/middle/last/two-hot),
subnormal/tiny probabilities, alternating large/small weights, all-ones,
outlier V values, finite extremes (`±max normal`, min normals, signed zeros,
subnormals, `±1e30`, `±1e-30`). Exceptional fixtures inject `+Inf`, `-Inf`,
canonical quiet NaNs, quiet NaN payloads (`0x7FC00001`, `0xFFC12345`), and
signaling NaNs (`0x7FA00001`, `0xFFA00002`, `0x7F800001`) into both
probabilities and V across causal-boundary positions/dims.

## 4. Qualification results

Structured evidence: `evidence/vsum-qualification.json`. Raw log:
`evidence/vsum-qualification.log`.

- Detailed structured cases: **71**, plus **46 sequential decode steps** =
  **117 GPU fixture evaluations** with three independent reference comparisons
  each.
- **0 differing bits** optimized vs strict Metal incumbent, vs native CPU
  `attn_vsum_1h_forth_neon`, and vs independent C reference on every case
  (total reported bit differences `0`).
- **0 guard violations** (output prefix/suffix guards, input buffers
  unchanged, poisoned unread tails/slots not read).
- Repeatability: **44/44 repeated cases identical** for both incumbent and
  optimized; all repeated optimized outputs bit-equal to first dispatch.
- By category: real shapes/contexts 22 cases, 0 diffs; exceptional values 2,
  0; batched causal 12, 0; sequential decode 46 steps, 0; head-dim tails 21,
  0; GQA 10, 0; strides/offsets 2, 0; context isolation 2, 0. Guard
  violations 0 everywhere.
- Forth stack/resource driver (`forth/qualify-vsum-kernel.fs`, fixture
  `B=2, nh=4, nkv=2, hd=80, slot0=5, stride=16, cap=16`):
  `VQ_FORTH_PASS diffs=0 repeat_opt_diffs=0 repeat_inc_diffs=0 depth_delta=0
  fdepth_delta=0 live_bufs=0 live_grps=0`
  (`evidence/vsum-qualification-forth.log`).

### Negative controls (harness sensitivity)

Non-production `metal/r003g2a-negative-controls.metal` is appended only in
the qualification harness (never assembled into `metal/kernels.metal`):

| Negative control | Detected by | Measured |
|---|---|---:|
| `neg_vsum_wrong_index` (shift output d by +1) | output bit diffs | 6,144 diffs |
| `neg_vsum_changed_order` (reverse position accumulation) | output bit diffs | 858 diffs |
| `neg_vsum_wrong_gqa` (`h % nkv` mapping) | output bit diffs | 128 diffs |
| `neg_vsum_wrong_causal` (all rows use `slot0+B`) | output bit diffs | 768 diffs |
| `neg_vsum_corrupt_output` (flip output LSB) | output bit diffs | 256 diffs |
| `neg_vsum_guard_write` (write one word before output) | prefix guard canary | 4 bytes changed |

All six negative controls were detected (`all_detected=true`), confirming the
harness would fail on the corresponding defects; the production candidate
passes with all zero.

## 5. Supported and fallback dimensions

- Kernel contract supports arbitrary positive `hd` (the grid.x is `hd` and
  bounds check `d >= p.hd` returns); tail dims are qualified above.
- GQA requires `nh % nkv == 0` and `nkv > 0` (incumbent and candidate share
  this requirement). Production graph=4 eligibility still requires `hd=256`,
  supported Q8/BF16 projections, default operation bindings, and the M3
  arithmetic-probe/eligibility gates.
- Production integration must retain the incumbent for selector=incumbent,
  unsupported configurations, and recovery; the optimized path is only
  selected when the explicit selector resolves to optimized and its
  preconditions (positive `hd`, valid dimensions, pipeline available) hold.
- Domain limits: this qualification is certified on the Apple M3 Max host /
  Metal 4 device; untested Apple GPU generations require re-qualification.

## 6. Reproduction

```sh
export TMPDIR="$PWD/build/tmp/r003g2a"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_LIBDIR="$PWD/build"
python3 experiments/r003g2a-metal-parallel-vsum/tools/assemble_kernels.py --check
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_vsum_qualification.py
~/local/gforth-1.0.2/bin/gforth-fast \
  experiments/r003g2a-metal-parallel-vsum/forth/qualify-vsum-kernel.fs
python3 -m unittest -v tests.test_metal_parallel_vsum_r003g2a
```
