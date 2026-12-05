# R002.S — M3 Max Hardware Optimization Research Preparation

**FORTHBrain — the programmable neural computer.**

Research preparation spike for an extended Gemini Neon session targeting
substantially higher complete-model inference throughput on Apple M3 Max.

- **Starting commit (expected and actual):**
  `15fcecefdd0f1ddb15cd75c0ed87f16358ccc71e`
- **Final commit:** see Git report in the completion response.
- **Model used:** DeepSeek V4 Flash (OpenCode harness); no subagents; no Claude
  or Anthropic models (AGENTS.md model authorization respected).
- **Duration:** one bounded spike session (~30–60 min of active investigation).

## 1. Disposition summary

| Deliverable | Result |
|---|---|
| Native worker stability | Characterized. No instability observed in bounded wide-config testing (5× identity probe, 3× 27B bit-identity, 6/6 pool regressions); residual nondeterministic risk documented (see native-stability-assessment.md) |
| Hardware characterization | M3 Max 12P+4E, 128 GB unified; FEAT_DotProd/I8MM/BF16/FP16 verified by execution; no SME/SVE; 127.15 GB/s CPU DRAM ceiling (measured, 10 threads) |
| Bottleneck identification | Decode: Q8_0 GEMV 57.6% + BF16 GEMV 29.0% (bandwidth-bound at ~85% of DRAM ceiling). Prefill: portable elementwise/norm 28% (27B) / >55% (0.8B) |
| Ranked candidates | 5-candidate shortlist (elementwise/norm, Q8_0 GEMV incl. SMMLA, BF16/FP16, fusion, worker/bandwidth tuning) |
| Neon research target | Primary: BF16/FP16 projection acceleration (binary64-contract-preserving). Fallback: Q8_0 GEMV decode optimization with SMMLA evaluation |
| Supporting infrastructure | Identified + small tools prepared (stability probe, instruction probe/bench, kernel bench, decode benches); production engine untouched |
| Archive integrity | 1,155 historical files, 0 missing, 0 changed; both recovery drafts byte-identical and untracked |

## 2. Native stability (mandatory prerequisite)

The 009I.4R.3 report documented a pre-existing nondeterministic SIGILL /
wrong-value risk when the wider native module set (f16/bf16 native modules
around the parallel pool) is loaded — which is exactly the production
configuration. Bounded verification in this spike:

- Minimal-config pool regressions: 6/6 pass.
- Wide-config 27B 10w-vs-1w byte identity: 3/3 pass.
- Wide-config full-stack greedy sequence identity (8/12/16/1 workers, 8-token
  streams): 5/5 pass, byte-identical across all worker counts.
- No SIGILL or numerical inconsistency observed.

**Caveat:** a successful bounded test does not prove the nondeterministic
failure cannot occur; the residual risk is documented and every timed
measurement carries exit-status and identity gates. Trustworthy benchmarking
was established under the production configuration with explicit limitations.

## 3. Hardware (measured; see hardware-capabilities.json)

- Apple M3 Max, 16 cores: 12 P (2×6-core clusters, 16 MiB L2 each, 128 KiB
  L1D) + 4 E (4 MiB L2). 128 B lines, 16 KiB pages.
- 128 GiB unified memory; measured CPU-only DRAM read ceiling **127.15 GB/s
  @ 10 threads** (90.95 single-threaded).
- ISA: FEAT_DotProd, **FEAT_I8MM (SMMLA)**, **FEAT_BF16**, FEAT_FP16/FHM —
  all **verified by user-space execution**, not just assembler acceptance.
  No SME, no SVE, no EBF16/BFMMLA, no FP8.
- Toolchain: macOS 27.2.1, clang 21.0.0, ld-27106.1, Gforth 1.0.2.

## 4. Current bottlenecks (measured; see current-bottlenecks.json)

- **27B decode (3.63–3.70 tok/s, fresh):** Q8_0 GEMV 57.6%, BF16 GEMV 29.0%
  of step time; **bandwidth-bound at ~85% of the DRAM ceiling**
  (29.53 GB weights/token; theoretical 4.31 tok/s at 100%).
- **Prefill (batched B=8):** portable single-threaded elementwise +
  normalization ops = 28% (27B) / >55% (0.8B) of batched prefill time;
  batched GEMM amortizes weight reads so elementwise dominates.
- **BF16/FP16 single-worker deficit:** 21.3–21.6 GB/s vs Q8_0 62.9 GB/s
  (fresh, 0.8B tensors) — binary64 widening/accumulation serializes the path.
- Cached attention is negligible (0.07%) at short context; reserved for a
  dedicated long-context experiment.

## 5. Ranked optimization shortlist (see candidate-optimization-ranking.md)

| # | Candidate | Decode (est.) | Prefill (est.) | Neon needed |
|---|---|---|---|---|
| 1 | Native elementwise/norm (silu-mul, rms-norm, vec-add) | +2–4% | +15–30% | no |
| 2 | Q8_0 GEMV incl. SMMLA evaluation | +5–10% | +2–5% | yes (fallback) |
| 3 | BF16/FP16 projection (binary64-preserving) | +5–10% | +2–5% | **yes (primary)** |
| 4 | Operation fusion | +1–3% | +5–15% | partly |
| 5 | Worker/bandwidth tuning (affinity, prefetch, alignment) | +5–10% | +2–5% | no |

Decode upside is bounded by the DRAM ceiling (~4.0–4.2 tok/s realistic;
estimates in estimated-performance-ceilings.md). Prefill has the larger
relative headroom via elementwise/norm and fusion.

## 6. Neon research assignment (recommended-neon-assignment.md)

- **Primary target:** BF16/FP16 projection acceleration on M3 Max preserving
  the binary64 accumulation contract — register blocking, independent
  accumulator chains, row fusion, load/convert scheduling, batched conversion
  reuse. Decode lever (29% of step).
- **Fallback target:** Q8_0 GEMV decode optimization with SMMLA evaluation
  (decode lever, 57.6% of step).
- Standalone prompt includes: research question, existing evidence, baseline,
  5 hypotheses, methodology, acceptance criteria (≥+5% decode or documented
  ceiling reason), stop conditions, workspace, 6 committed milestones, and
  resumability requirements for Antigravity quota pauses.

## 7. Supporting infrastructure (benchmark-infrastructure-status.md)

Existing infra reused; small new tools archived in `tools/` (stability probe,
instruction capability/throughput probes, small-model kernel bench, 27B/0.8B
decode benches). One recommended small preparation before launching: a
parametric new-vs-incumbent BF16/F16 kernel byte-identity harness. Production
engine untouched.

## 8. Validation performed

- 6/6 pool-safety regressions; 3× 27B bit-identity; 5× full-stack identity
  probe; fresh 27B (3.68–3.70 tok/s) and 0.8B (68.9–69.5 tok/s) decode;
  fresh kernel bandwidths and elementwise ns; instruction capability +
  throughput probes; active-op binding verification; archive integrity
  (1,155 files unchanged); recovery drafts byte-identical.

## 9. Outstanding preparation before launching research

1. (Recommended) parametric kernel-vs-incumbent byte-identity harness for new
   BF16/F16 variants — small; can also be milestone-2 work inside the Neon
   session.
2. (Optional) SMMLA packing microbenchmark for the fallback target.
3. Confirm Antigravity quota plan: the assignment is structured into 6
   independently committable milestones so quota pauses are safe.

## 10. Reproduction

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1

# stability gates
python3 -m unittest -v tests.test_pool_safety_009i4r3
python3 -m unittest -v \
  tests.test_performance_009i4a.TestPerformance009I4A.test_04_target_27b_scratch_and_1w_vs_10w_bit_identity
gforth-fast build/r002s-stability-probe.fs

# hardware + kernels
./build/r002s/insn_probe
./build/r002s/insn_bench
gforth-fast build/r002s/bench-kernels-small.fs

# complete-model
gforth-fast build/r002s/bench-27b-decode.fs
gforth-fast build/r002s/bench-08b-decode.fs
```

All tool sources archived in `tools/`; raw captures in `evidence/`.
