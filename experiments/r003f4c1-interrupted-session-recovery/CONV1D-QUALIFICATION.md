# R003.F.4C.1 — Conv1D / Gate / Sigmoid / L2 Qualification

Status: **COMPLETE — 46/46 checks PASS** (MTL_DEBUG_LAYER=1, repeat, and
non-debug-layer runs). All raw logs under `evidence/`; structured summary in
`evidence/conv1d-qualification.json`.

---

## 1. What is qualified

GPU kernels (strict, bit-exact against the incumbent CPU arithmetic):

| Kernel | Contract | Checks |
|---|---|---|
| `ssm_sigmoid_f32_exact` | `(float)(1.0 / (1.0 + exp(-(double)raw)))`, safe in-place | edges incl. ±0, ±subnormal, ±36/±88, ±FLT_MAX, ±Inf, qNaN, ±1e-6/1e-12, B=64 | 
| `ssm_gate_decay_f32_exact` | `sp = (x>20)?x:ln(exp(x)+1)` binary64; `g=(float)(sp*a)`; `decay=exp((double)g)` as exact f64 | B=4×n_v=48 with boundary x=20±2ulp, ±Inf, NaN, subnormal dt |
| `ssm_decay_from_g_exact` | `decay = exp((double)g)` recompute after tap intervention | full B×n_v array |
| `ssm_conv1d_silu_f32_exact` | binary64 L→R tap sum `hist[0..nh-1],x` then SiLU from f64, single RNE f32 | 12 cases |
| `ssm_conv1d_commit_hist` | staged newhist → persistent one-shot copy | 8 cases via history compare |
| `ssm_l2_norm_f32_exact` | per-head `x·(1/sqrt(Σx²+eps))` binary64, no /n, no weight | 5 cases |

Conv1D case matrix (all bit-identical to `ssm-conv-f32-forth-neon` and
`ssm-conv-f32` semantics):

- k=1..5, nh=0..4; B=1,2,4,7,17,32; cd=32 (synthetic) and real widths
  cd=6144 (0.8B) / cd=10240 (27B).
- Zero-initial and non-zero-initial history; window wraparound across
  history+qkv boundary; adversarial injections on channel 5: ±0, min
  subnormal, +40/−40, a ±1e4 cancellation pair with 1.0/0.0 weights.
- Canaries (64 B before/after every GPU-written host buffer) in every case.

Sequential/persistent-state section (`test-conv1d-seq`, 4 shapes × 6 checks):
five tokens via three consecutive GPU sub-batches (B=1, 2, 2) with initially
non-zero history held **only** in per-context persistent state (never
re-uploaded between sub-batches); whole sequence executed twice after
re-uploading the initial history; compared against the CPU sequential
reference. Checks: outputs, final persistent history, repeat outputs, repeat
history, canaries, stack balance — all bit-exact.

Resource/lifecycle results: `live_bufs=0 live_grps=0 depth=0 fdepth=0` at end
of every run; Metal validation layer enabled in primary runs, silent.

## 2. Established cause of the interrupted run's failure

The interrupted session's last log (`evidence/qualify-conv1d.log`, 14 bytes)
was **not** a numerical discrepancy, Metal fault, or kernel defect. It was a
SIGSEGV in harness fixture-construction code, before any GPU dispatch:

1. `u32-arr!` was defined as `swap 4 * + l!` with `( arr idx val -- )`. This
   computes `addr = val + idx*4` and stores the **array pointer** to that
   address. The first call `raw 0 $00000000 u32-arr!` therefore stores to
   address 0 → SIGSEGV.
2. Death-signature verification (probes in `evidence/probes/`):
   - deterministic reproduction with the unmodified recovery checkpoint:
     stdout is byte-identical to the interrupted 14-byte log; rc=139 (SIGSEGV);
     Gforth reports `error: Invalid memory address` at `>>>main<<<`.
   - normal exit of a one-line script: 13 bytes (`PIPELINES_OK\n`);
     SIGTERM: 13 bytes; SIGKILL: 0 bytes; SIGSEGV: 14 bytes (`\n\n` extra
     line from Gforth's fault path). The 14-byte interrupted log matches the
     SIGSEGV/64-bit-fault signature exactly.
3. The committed `d6a0f8b` exec graph cannot load (undefined `gxq-params`);
   the interrupted run used the working-tree fix (file mtime 11:05:55, log
   11:06:36). `PIPELINES_OK` proves library compile + 6 pipeline creations +
   context creation succeeded; the segfault followed immediately in
   `test-sigmoid` before any print.

Timeline: 11:04:45–51 kernels/tables/libraries prepared → 11:05:55 exec-graph
fix → 11:06:36 failed run log → 11:06:41 script edited again → session died
(quota) before any re-run. The 11:06:41 edit is preserved but not reconstructable.

## 3. Defects repaired during recovery (all committed)

1. **Exec graph — `gx-rec-download-to-cpu`** (`eca5592`,
   `forth/metal-exec-graph.fs`): the recovered word checked its arguments with
   `dup 0= … 2drop drop exit` **after** `{ … }` locals had consumed them.
   Every call therefore read an empty data stack; when the garbage value was
   zero it popped three phantom cells (owner trace showed `depth` stepping
   −3 per call) and exited **without copying** — persistent history downloads
   silently returned canary values — and repeated calls eventually
   dereferenced out-of-bounds stack memory (SIGSEGV in the third conv case).
   Repaired to check the bound locals; also hardened null-pointer guards.
   Evidence: `diag-pre-fix-owner-trace.log` (owner=2 but depth −3 after the
   download, canaries intact).
2. **Harness — `u32-arr!`** (`eca5592`, `forth/qualify-conv1d.fs`):
   `-rot 4 * + l!` (correct `( arr idx val )` order). This was the crash cause.
3. **Harness — sigmoid NaN comparison** (`eca5592`): the single remaining diff
   was NaN **sign**: CPU `fnegate` path produces `$FFC00000`, the kernel's
   canonical quiet NaN is `$7FC00000` (evidence:
   `diag-pre-fix-mismatch-report.log` idx=14). Comparison now uses
   `diff-u32-nan` — NaN equals any NaN, everything else bit-identical — the
   same convention the gate/decay checks and prior R003.F milestones use.
   Documented as comparison convention, not a numerical relaxation: both
   values are NaN, and the kernels are elsewhere bit-exact.
4. **Harness — L2 epsilon** (`eca5592`): `1e-6 >f32 to eps_d` stored through a
   *data* local, popping a phantom cell and leaving the epsilon on the FP
   stack, so `ssm-l2-f32` received a garbage element count (depth −1/fd +1
   observed). Now an `FVariable` (`l2-eps f@`), matching the project's Forth
   idiom.
5. **Harness — new sequential/persistent section** (`eca5592`): see §1.
6. **Development-only fix** (not in the archive): the recovery driver's first
   draft called `canary-fill` with reversed operands; found and fixed in the
   driver before any archived run.

## 4. Results (raw)

| Run | Layer | Checks | Summary |
|---|---|---|---|
| `qualify-conv1d-debug-r4.log` | MTL_DEBUG_LAYER=1 | 46/46 PASS | live_bufs=0 live_grps=0 depth=0 fdepth=0 |
| `qualify-conv1d-debug-repeat-r5.log` | MTL_DEBUG_LAYER=1 (repeat) | 46/46 PASS | identical modulo benchmark timing |
| `qualify-conv1d-nodebug-r6.log` | no debug layer | 46/46 PASS | check sections byte-identical to r4 |

Microbenchmark (`utime` wall time around one begin→encode→commit→**blocking
wait** cycle per iteration, warm, 100 iters, cd=10240; timing class: client
round-trip including the sync):

| Shape | debug layer | non-debug |
|---|---|---|
| conv1d+commit B=1 | 503.8 / 475.6 µs | 495.3 µs |
| conv1d+commit B=32 | 1745.3 / 1742.8 µs | 1723.5 µs |

These are single-kernel timing probes under a debug layer, not production
throughput claims; no end-to-end inference numbers are made in this archive.

## 5. Reproduction

```sh
cd ~/dev/FORTHBrain-public
# primary: debug layer, pty capture, PID-tracked, bounded
python3 experiments/r003f4c1-interrupted-session-recovery/tools/run_conv1d_qualification.py \
        repro 300 experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-conv1d.fs
# same without the validation layer
python3 experiments/r003f4c1-interrupted-session-recovery/tools/run_conv1d_qualification.py \
        repro-nodebug 300 experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-conv1d.fs --no-debug-layer
# direct (from repo root, reference in script header)
MTL_DEBUG_LAYER=1 FORTHBRAIN_LIBDIR=$PWD/build XDG_CACHE_HOME=$PWD/build/cache \
  ~/local/gforth-1.0.2/bin/gforth-fast \
  experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-conv1d.fs
# structured summary from archived logs
python3 experiments/r003f4c1-interrupted-session-recovery/tools/summarize_qual.py
```
