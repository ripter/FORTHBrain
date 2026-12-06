# Updated Research Assignment Recommendations — R002.P

## 1. Status of the R002.S recommended assignment

The R002.S primary target (BF16/FP16 projection acceleration preserving
binary64 contracts) and fallback target (Q8_0 GEMV with SMMLA evaluation)
remain unchanged and are the recommended research directions.

R002.P adds the missing infrastructure identified by R002.S's
`benchmark-infrastructure-status.md` gap 2.1:

> Kernel-vs-kernel byte-identity harness for NEW BF16/F16 variants — a
> parametric driver comparing an arbitrary new kernel against the incumbent
> fused2 across (B, M, K) with real 27B/0.8B tensors.

This is now delivered (`tools/r002p-harness.fs`), validated (19/19 self-check,
wrong-candidate rejection, oracle gate), and documented (`USAGE.md`,
`neon-quickstart.md`, `benchmark-configurations.md`).

## 2. Updated Neon assignment

The recommended assignment text in
`experiments/r002s-m3-max-optimization-spike/recommended-neon-assignment.md`
is unchanged in substance. The following updates apply:

### 2.1 Milestone 2 (initial competing implementations)

Add before the existing byte-identity gates:

```sh
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs
```

with `FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=<candidate> FB_R002P_GATE=byte`
— replaces the need to hand-write per-kernel comparison drivers.

### 2.2 Acceptance criteria (decode)

Unchanged: ≥ +5% complete-model 27B decode or documented ceiling reason.

### 2.3 Numerical requirements

The harness enforces the two contract modes:
- byte identity (fused2 pool contract) — `GATE=byte`,
- bounded difference vs the portable binary64 oracle — `GATE=oracle`
  (tolerance 1e-5; note the documented nw=8 tree-order observation of
  `maxabs=3.7e-3` for fused2-vs-portable at 4096×1024 — the oracle gate is
  intentionally strict; where the established contract permits bounded
  differences, use the oracle gate and record the observed bound).

### 2.4 Remaining preparation gaps

1. **SMMLA packing microbenchmark** (fallback direction) — not built in
   R002.P; R002.S verified SMMLA throughput; packing cost remains unmeasured.
   Small C or Forth probe; recommended before the fallback research starts.
2. **Q8_0 harness adapter** — registry entries for
   `gemv-q8_0-q8_0-forth-*` (kind 0) and `gemm-q8_0-q8_0-raw` (kind 1) plus a
   Q8_0 activation fill. The harness comparison/timing logic is
   format-agnostic; a small adapter file (like `r002p-wrong-candidates.fs`)
   suffices.
3. **Per-rep median/variability** — current harness reports mean over 3 reps
   (tic/toc accumulation). Median + IQR reporting is a small enhancement if
   the research needs tighter variability bounds (R002.S instruction benches
   already use medians).

## 3. Primary recommendation

Proceed with the **BF16/FP16 primary target** using the R002.P harness for all
kernel-vs-incumbent comparisons. The harness removes the main preparation gap
and makes every milestone's correctness gate reproducible.

## 4. Fallback recommendation

Keep **Q8_0 GEMV with SMMLA evaluation** as fallback. Before it starts,
complete the two small gaps in §2.4 (SMMLA packing probe, Q8_0 adapter).
