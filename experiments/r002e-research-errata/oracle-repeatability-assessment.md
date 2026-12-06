# R002.E — Oracle-gate repeatability assessment

Bounded investigation of the discrepancy between the archived `R002.P` oracle
gate result (`18/19` PASS, one `nw=8` case with `bytes_differ=3`,
`maxabs=0.00371295074000955`) and the independently reproduced `19/19` PASS at
the same commit (`R002.B`, `R002.V` §7.2).

**Budget used:** three diagnostic runs of 20 repetitions each, plus one
conversion-concurrency probe — within the ten-minute investigation limit. No
production code was modified and no correctness criterion was relaxed.

## 1. Method

`tools/r002e-oracle-repeatability.fs` repeats **one identical case** — the
archived `real-attn-q` case, `M=4096`, `K=1024`, `nw=8`, with the harness's own
deterministic fill (seed `$12345678`) — and reports, per repetition, FNV-1a
hashes of four buffers and the byte-difference counts between them:

| Buffer | Execution |
|---|---|
| `ref_serial` | `bf16.portable`, direct execution (`nw=1`) |
| `ref_pooled` | `bf16.portable` through `pool-gemv-rowbytes` at `nw=8` |
| `cand_serial` | `bf16.fused2`, direct execution (`nw=1`) |
| `cand_pooled` | `bf16.fused2` through `pool-gemv-rowbytes` at `nw=8` |

The comparison pairs isolate the possible causes:

| Pair | Isolates |
|---|---|
| `d_refserial_refpooled` | variation attributable to pooling the **reference** |
| `d_candserial_candpooled` | variation attributable to pooling the **candidate** |
| `d_refpooled_candpooled` | the archived oracle comparison |
| `d_refserial_candpooled` | comparison against a deterministic serial reference |
| `d_refserial_candserial` | serial reference versus serial candidate |

Inputs are re-seeded and re-filled for every repetition, so input initialization
is held constant by construction; the pool is destroyed and re-created per
repetition, exactly as in the archived harness. Differing element indices are
captured for any repetition with a non-zero difference.

## 2. Results

Three processes × 20 repetitions = 60 repetitions per input regime.

| Input regime | Repetitions | Pooled **portable reference** varies | Pooled **native candidate** varies |
|---|---:|---:|---:|
| Historical (defective) fill | 60 | **6** (10.0%) | **0** |
| Corrected fill | 60 | **1** (1.7%) | **0** |

Per-run detail (corrected fill):

| Run | Repetitions | Pooled portable reference varies | Pooled native candidate varies |
|---|---:|---:|---:|
| 1 | 20 | 0 | 0 |
| 2 | 20 | 0 | 0 |
| 3 | 20 | 1 | 0 |

The single varying repetition with corrected inputs (`run3`, `rep=9`):

```
h_ref_serial=2091084099090356409  h_ref_pooled=6075742251677566411
h_cand_serial=2091084099090356409  h_cand_pooled=2091084099090356409
d_refserial_refpooled=2  d_candserial_candpooled=0  d_refpooled_candpooled=2
[idx=1758 ref=0.0437902882695198 cand=0.043770682066679 ] n_differing_elements=1
```

One element (`idx=1758`, i.e. output row 1758) of the **pooled portable
reference** differed from every other buffer by `1.96e-5` — four orders of
magnitude larger than binary64 rounding at that magnitude, and affecting a
single row in the interior of a worker's chunk (chunks are 512 rows; 1758 is not
a chunk boundary).

## 3. Attribution against the candidate causes

| Candidate cause | Verdict | Evidence |
|---|---|---|
| Input initialization | **Contributing cause, demonstrated** | The historical fill writes only 25.07% of the weight buffer (`evidence/fill-defect-probe.log`), so most rows were computed from uninitialized memory; correcting the fill reduced pooled-reference variation from 6/60 to 1/60. Inputs themselves are deterministic (serial buffers byte-identical in all 120 repetitions). |
| Worker partitioning | **Ruled out** | The partition is static and deterministic (`partition-align4`, a pure function of `nw` and `M`, 4-row-aligned; for `M=4096, nw=8` every worker gets exactly 512 rows). The native candidate's pooled output equals its serial output in **120/120** repetitions. |
| Accumulation order | **Ruled out for identical configurations** | Same `nw`, same `M`, same deterministic partition, same per-row code path; the native candidate shows zero variation. No accumulation-order explanation is consistent with a single-row, mid-chunk, `1.96e-5` deviation. |
| Harness behavior | **Demonstrated contributing cause** | The archived harness computes its reference **through the pool**. `R002.E`'s corrected harness computes the reference serially, which removes this exposure from the verdict. |
| Native execution instability | **Ruled out** | The native candidate (`bf16.fused2`) is byte-identical between serial and pooled execution in all 120 repetitions, and its hash is constant across repetitions. |
| Other | **Unresolved** | The pooled **portable** reference still varies in 1/60 repetitions with fully initialized inputs. |

## 4. The unresolved residual

**Affected case:** `real-attn-q`, `M=4096`, `K=1024`, `nw=8`, reference
`bf16.portable` dispatched through `pool-gemv-rowbytes`, candidate
`bf16.fused2`.

**Exact reproduction conditions:** `tools/r002e-oracle-repeatability.fs`, 20
repetitions per process, deterministic fill (`r002e-fill-w-u16-finite`, seed
`$12345678`), pool destroyed and re-created per repetition. Observed rate with
corrected inputs: 1 in 60 repetitions; with the historical defective fill: 6 in
60.

**Observed variability:** one output element differs, by `~2e-5` at a magnitude
of `~4.4e-2` (relative `~4.5e-4`), in a single row inside a worker's chunk.

**Leading hypothesis, not demonstrated:** `src/bf16.fs` `bf16>f32` converts a
bf16 pattern by storing it into the **shared** cell `bf16-tmp`
(`Create bf16-tmp 4 allot`) and reading it back; the portable dot calls it once
per element, so under pooled execution several threads write and read the same
four bytes. A direct probe of that mechanism
(`tools/r002e-bf16-scratch-race-probe.fs`, a pure-conversion kernel over 4,096
rows, 1 and 8 workers, three 8-worker runs, with the re-entrant
`r002e-bf16>f32` as a control) observed **0 mismatches in every run**, so the
hypothesis is **not established**. The residual variation is therefore recorded
as an unresolved concurrency defect in pooled portable execution.

## 5. Implications for research acceptance

1. **A gate that computes its reference through the worker pool is unsound.**
   The `R002.E` harness computes the reference serially; this removes the
   demonstrated exposure from every verdict.
2. **Pooled portable execution must not be used as an oracle** until the
   residual variation is explained. The portable binary64 kernels are the
   accuracy reference (see `numerical-accuracy-erratum.md`), so this matters for
   any future portable-under-pool experiment.
3. **Byte identity at `nw>1` remains a sound gate for native kernels**, on this
   evidence: 120/120 repetitions showed pooled equals serial for `bf16.fused2`.
4. **The `1e-5` oracle gate cannot detect accumulation-contract violations**
   (see `harness-reproduction-corrections.md` §6); contract-preserving kernels
   must be gated by byte identity at `nw=1`.
5. **No correctness criterion was relaxed.** The residual variation is recorded
   as an open defect, not accepted as tolerance.
6. **Recommended follow-up for R002** (not performed here, production code out of
   scope): make the bf16→binary32 conversion re-entrant (the `R002.E`
   `r002e-bf16>f32` pattern is a ready reference), then re-run this diagnostic to
   determine whether the residual variation disappears.

## 6. Reproduction

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export OPENBLAS_NUM_THREADS=1 TERM=dumb
T=experiments/r002e-research-errata/tools

gforth-fast $T/r002e-oracle-repeatability.fs          # 20 repetitions
gforth-fast $T/r002e-bf16-scratch-race-probe.fs      # conversion-race probe
gforth-fast $T/r002e-fill-defect-probe.fs            # fill coverage measurement
```

Evidence: `evidence/oracle-repeatability*.log`,
`evidence/bf16-scratch-race-probe.log`,
`evidence/fill-defect-probe.log`.
