# FORTHBrain — 009I.6.R2: Independent Skeptical Release Claims Audit

**Repository:** `/Users/<user>/dev/FORTHBrain` (`main`)
**Starting HEAD:** `4dc2180b047c4ff56a549663849e4a729974c257` (verified)
**009I.6 implementation completion:** `b986f5661a6c65921f27caec1127ef951031f41b` (verified)
**Previously independently verified GEMM commit:** `ebe086460fedbf6401bc7d0d5b8c637214652c99` (verified ancestor of HEAD)
**R002 research worktree:** `/Users/<user>/dev/.worktrees/FORTHBrain/r002` at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`, clean, untouched (verified)
**Model used:** Qwen4-35B-A3B, locally hosted — see §2. No Claude or Anthropic model and no subagent was used or delegated.
**Duration:** ~40 minutes wall-clock (2026-12-13, ~16:50–17:30 local).

---

## 1. Overall assessment: **B — specific claims require correction or additional qualification.**

The technical core of the project withstands scrutiny: the matched llama.cpp benchmark is
methodologically sound and arithmetically correct, the native kernels are genuinely
Forth-authored ARM64 code with unusually strong within-engine numerical evidence, the
archive discipline (raw logs, host snapshots, negative results, errata, discredited
results preserved and retracted) is better than most open projects, and all five of
MiniMax's release blockers are real but bounded.

What is **not** yet publishable: the README's stale performance figures, the broken
first-run path, the developer-bound test suite, the missing Gforth/model acquisition
instructions, and several claim wordings that need explicit qualifications (thread count,
prompt length, pinned llama.cpp revision, "bit-identical" scope, the SiLU/sigmoid
"vectorized" trap, and the ≈4.7× framing).

**This assessment is not authorization to publish.**

## 2. Model identity (runtime-verified)

This session runs through a local llama-server:

- Process: `/Users/<user>/dev/llama.cpp/build/bin/llama-server -m
  /Users/<user>/dev/localGGUF/Qwen4-35B-A3B-UD-Q8_K_XL.gguf -ngl 999 …` (PID 68188).
- OpenCode provider config: `llama.cpp` provider at `http://127.0.0.1:8080/v1`, model id
  `localLLM`, display name "Qwen4-35B-A3B (local)"; config backups named
  `[redacted unrelated local config]` confirm the owner intentionally switched to Qwen4.
- `GET /v1/models` reports the Qwen4-35B-A3B GGUF path.

I am therefore the locally hosted Qwen4-35B-A3B model the owner assigned, not Claude or
any Anthropic model. Eligibility established from runtime information, as required.

Consequence for scope: because this audit session is itself served by a resident
GPU-offloaded ~49 GB inference instance, and because the assignment forbids loading
another large model or benchmarking alongside active inference work, **no benchmark was
run by this review**. All performance findings are evidence audits: arithmetic
recomputation from archived raw logs, driver-source inspection, host-snapshot review, and
cross-checks against the prior independent reproduction (009I.6.R). This limitation is
stated wherever it matters and does not weaken the within-engine or methodology findings.

## 3. What was independently verified

| Area | Result | Where |
|---|---|---|
| Repository state (HEAD, ancestors, worktree, protected drafts, working tree) | Matches assignment expectations; drafts untracked and byte-identical to recorded SHA-256 | §4, `archive-integrity.json` |
| Headline benchmark arithmetic (8.21/2.49, 7.03/2.51, 18.16–18.85, 4.05–4.10, ratios 2.2–2.3×/1.6×) | Recomputed from raw logs; all correct | `benchmark-claims-audit.md` §1.2 |
| W3 prompt token identity (55 IDs, C driver vs Forth probe) | Programmatically verified identical | `evidence/independent-checks.log` §9 |
| Timing boundaries (prefill/decode, sampling inclusion, warm-up, load exclusion) | Symmetric and conservative for FORTHBrain; source-level confirmation in `src/generate-cached.fs` and `llama-bench-all.c` | `benchmark-claims-audit.md` §1.3 |
| Pinned llama.cpp commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` | Real commit, 2026-11-13, ~3.5 weeks older than host checkout at measurement | `benchmark-claims-audit.md` §1.1 |
| Historical 73 %/46 % claim | Arithmetically correct, medians-only weakness, hardware-line error in source report; superseded | `benchmark-claims-audit.md` §2.1 |
| 009I.5C contamination | Confirmed discredited (1.471× → 1.036× clean); current claims do not rely on it | `benchmark-claims-audit.md` §2.2 |
| ≈4.7× "from sequential" figure | Not found as a stated claim; underlying 3.99→18.85 progression is cross-version, not controlled | `benchmark-claims-audit.md` §2.3 |
| Native kernel provenance (Forth generators → AOT ARM64 asm; all 17 `add-lib` sites load `libforth*`) | Confirmed at source level | `implementation-claims-audit.md` §1–2 |
| SiLU/sigmoid are scalar libm-exp loops, not vectorized | Confirmed in `generate-elementwise.fs:167–244` | `implementation-claims-audit.md` §1 |
| "No llama.cpp runtime dependency" / "CPU-only" | Confirmed at source level | `implementation-claims-audit.md` §2 |
| Numerical evidence counts (52 logit cases, 106-case adversarial at 4 worker counts, 39/39 focused) | Verified in archived logs/JSON | `numerical-evidence-audit.md` |
| Capability inventory (16 implemented/experimental items, 5 not-implemented) | Source + archive cross-check | `implementation-claims-audit.md` §3 |
| Supported models and context distinctions | Digest recomputed (SmolLM2 matches); matrix reviewed | `supported-models-and-contexts.md` |
| Release blockers RB-1…RB-5 | All five confirmed independently | `release-blocker-confirmation.md` |
| Archive integrity since `ebe0864` | Only pure additions in the two 009I.6 archives; 2,355 historical files untouched | `archive-integrity.json` |
| Host-state of the 009I.6.R benchmarks | Snapshots reviewed; "clean" is relative (load averages 3–6 from background/owner services; idle resident GPU server) | `benchmark-claims-audit.md` §1.3 |

## 4. Repository state

Verified at start and end:

- HEAD `4dc2180b047c4ff56a549663849e4a729974c257`; `b986f56` and `ebe0864` are ancestors.
- Working tree clean except the two protected recovery drafts, which are untracked and
  byte-identical to their recorded SHA-256 values (recomputed by this review).
- R002 worktree clean at `0fc0338…`, unmodified.
- No assignment-owned processes were started; none remain.

## 5. Headline claim — verdict

The proposed wording ("approximately 2.2–2.3× prompt-processing throughput and 1.6×
generation throughput of the tested llama.cpp configuration") is **defensible only with
the full qualification set** in `independent-public-claims-matrix.md` B1. Key qualifiers
that must travel with it:

1. 55-token prompt; not generalizable to long context (FORTHBrain re-reads weights per
   B=8 chunk; llama.cpp amortizes over larger ubatches; attention share grows).
2. Fixed 10 threads for both engines; llama.cpp's per-workload optimum was never swept
   for this workload (009I.4A: its decode optimum was 12 threads; W3 prefill was still
   scaling at 10).
3. Pinned llama.cpp `fe14cad5…` (2026-11-13), ~3.5 weeks old at measurement time.
4. One host (M3 Max 128 GB), one model file, one OS build; idle owner GPU service resident.
5. FORTHBrain figures use opt-in `--gemm r002 --elem native` (incumbent-only: 1.7×/1.5×).
6. Conservative host-state range (run B followed a 55.8 GB process; native configs 4–5 % slower).
7. llama.cpp W3 n=2 vs FORTHBrain n=3/5; decode convention differs (conservative for FORTHBrain).
8. No cross-engine logit-level equivalence — bounded greedy token sequences only.

Neither engine was materially disadvantaged by its configuration within the stated
setup; the open fairness question is the untested llama.cpp thread optimum (item 2),
which narrows but does not overturn the result.

## 6. Agreement and disagreement with previous reviewers

**Agree with Gemini 4 Neon (009I.6 implementation):** the kernel design decisions
(scalar pass-1 RMS accumulation for bit-exactness, scalar exp loops for SiLU/sigmoid),
the opt-in selection model, and the honest run-to-run variance reporting.

**Agree with MiniMax M4 (009I.6.R):** the B assessment, all five blockers, the claim
boundary for cross-engine numerics, the stale-README finding, and the run-B contamination
handling.

**Disagreements / additions (documented in the claims matrix §5):**

1. C2 ("2.2–2.3× … VERIFIED") should be **QUALIFIED**, not VERIFIED, until the
   thread-count and prompt-length qualifiers are impossible to miss — the multiplier
   depends on a llama.cpp configuration whose optimum was not established.
2. The ≈4.7× figure (raised by the assignment) is **UNVERIFIED as stated**: it appears in
   no archive as a claim, and the underlying progression is cross-version, not a
   controlled benchmark.
3. Stale README figures are a **publication gate**, not an optional documentation item.
4. Additions: the JSON/Markdown decode-convention inconsistency (X2); developer-path
   count growth (651→726 tracked files, expected but worth tracking); the
   `supported-model-matrix.md` stale "about 1 token/s" line.

## 7. Deliverables

All under `experiments/009i6r2-local-release-claims-audit/`:

`REPORT.md`, `benchmark-claims-audit.md`, `implementation-claims-audit.md`,
`numerical-evidence-audit.md`, `supported-models-and-contexts.md`,
`independent-public-claims-matrix.md`, `release-blocker-confirmation.md`,
`skeptical-external-review.md`, `release-preparation-recommendations.md`,
`archive-integrity.json`, `evidence/independent-checks.log` (raw outputs of this
review's lightweight checks).

## 8. What was not done (scope discipline)

- No production code, README, numerical contract, execution default or historical
  archive was modified. No blocker was fixed. No benchmark was run. No large model was
  loaded. The R002 worktree and protected drafts were not touched. No Git history was
  rewritten; nothing was pushed.

## 9. Completion

- Starting commit: `4dc2180b047c4ff56a549663849e4a729974c257`.
- Final commit: recorded in the assignment commit on `main` (reported in the completion
  message; this file is committed with it).
- Working tree after commit: clean except the two protected untracked drafts.
- No assignment-owned processes running.
- Temporary area `build/tmp/009i6r2/` contains only scratch; no evidence lives solely
  there (the one evidence artifact is archived under `evidence/`).
- Recommended next step (not authorization): proceed per
  `release-preparation-recommendations.md` §2, with owner decisions on the items listed
  there, then an independent release-readiness re-review before any publication.