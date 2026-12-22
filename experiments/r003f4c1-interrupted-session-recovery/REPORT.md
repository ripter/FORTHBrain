# R003.F.4C.1 — Interrupted Session Recovery and Conv1D Foundations: Report

Date: 2026-12-22. Branch: `feature/metal-deltanet-conv1d`
(continues the interrupted session's branch; no new branch or worktree created).

---

## 1. Exactly what the interrupted session completed before interruption

The previous (Antigravity Neon) session ran ~11:00–11:07 on 2026-12-22:

- **M1 (committed, `0608256`)** — complete linear-attention dependency
  inventory: `OPERATION-INVENTORY.md`, machine-readable
  `evidence/operation-inventory.json`, read-only GGUF scanner
  (`tools/build_op_inventory.py`). Established 27B/0.8B linear-layer
  dimensions, exact per-context state sizes, the 10-operation chain, and the
  predicted `65 → 17` waits/token topology for `graph=3`.
- **M2 (committed, `d6a0f8b`)** — per-context persistent Conv1D/DeltaNet state
  ownership in `forth/metal-exec-graph.fs` (+9 slots, ownership state machine,
  hazard bits, ensure/zero/upload/download/invalidate/destroy), the R4C
  recorder set (sigmoid, gate/decay/decay-from-g, conv1d+commit_hist, L2,
  delta, obs/intervention helpers), copies of `bridge.m`/`metal.fs`/
  `Makefile`, and **portable production hooks** in `src/batch-config.fs`,
  `src/qwen35-model.fs`, `src/qwen35-recurrent.fs` (4 new defers, all no-op by
  default; signature record widened 48→52 pairs).
- **Uncommitted WIP (recovered)** — merged strict-kernel shader
  (`ssm_sigmoid/gate_decay/decay_from_g/conv1d_silu/commit_hist/l2_norm`,
  `rmsnorm_head`, draft `ssm_delta_f32_exact`, 2-pass RMSNorm experiment) +
  its deterministic generator/tables, the `gxq-params` load fix, and a
  first-cut Conv1D qualification harness. A Metal validation run failed
  (log: `PIPELINES_OK` only); the session then edited the harness again
  (11:06:41) and was terminated by provider quota before re-running.

No narrative report was produced by the interrupted session; its code,
inventory, and one 14-byte log are the complete surviving state.

## 2. What was recovered, and how (commit IDs)

- `8ddc414` — **recovery checkpoint**: all uncommitted WIP preserved verbatim
  (exec-graph fix, qualification harness as-found, merged kernels, tables,
  generator, raw failure log) with an honest "unverified WIP" label. Staged
  set inspected: exactly those 7 files; nothing else in the tree.
- `eca5592` — **Milestone 3 repair + qualification**: fixed the exec-graph
  `gx-rec-download-to-cpu` defect, repaired the harness (`u32-arr!` stack
  order — the crash cause; NaN comparison; L2 epsilon), added the
  sequential/partial-batch/persistent-state section; 46/46 checks PASS;
  3 archived runs.
- `e6291b6` — **Milestone 4 + archive**: independent DeltaNet
  qualification harness and 24/24 PASS (3 runs); recovery archive with raw
  evidence, tools, structured summaries; R4B regressions re-run redirected.
- Closeout commit (this report and remaining documents): see §8.

No reset/clean/stash/rewrite was used; every interruption-state byte is either
committed as-is or superseded by a committed, labeled fix.

## 3. Cause of the final failed Conv1D qualification attempt

**Established: a SIGSEGV in harness fixture construction — not a numerical
discrepancy, Metal error, or kernel defect.** `u32-arr!` was defined with
reversed operands (`swap 4 * + l!`); the very first edge-fixture store
computed `addr = val + idx·4` and wrote the array pointer to address 0
→ SIGSEGV before any GPU dispatch. The 14-byte log was proven to be the
Gforth SIGSEGV-death signature by bounded probes and a deterministic
byte-identical reproduction (`evidence/recovery-qualify-original-segv-repro.log`,
rc=139, Gforth `error: Invalid memory address`). Full analysis:
CONV1D-QUALIFICATION.md §2. Two further latent defects were found and repaired
during qualification (exec-graph download no-copy/stack corruption; L2 epsilon
through a data local); both are documented with pre-fix raw evidence.

## 4. Conv1D qualification results

**46/46 checks PASS** in each of three runs (debug layer, debug repeat,
non-debug; check sections byte-identical). Coverage: strict sigmoid (NaN/Inf/
subnormal/±0 edges, in + out-of-place), gate + binary64 decay (boundary x=20,
Inf/NaN), decay-from-g, Conv1D+SiLU+commit_hist (12 cases: k=1..5, B=1..32,
cd=32/6144/10240, zero/init/wrap, cancellation + signed-zero + subnormal/Inf/
NaN injections, canaries), L2 norm (5 cases), and a new sequential section
(5 tokens as 1+2+2 GPU sub-batches, state held only in persistent GPU state,
executed twice for repeatability + reset-by-upload, on 0.8B/27B widths).
`live_bufs=0 live_grps=0 depth=0 fdepth=0`. Microbenchmark: conv1d+commit
B=1 ≈ 476–504 µs, B=32 ≈ 1.72–1.75 ms (client round-trip incl. blocking
wait, debug layer, cd=10240; single-kernel probes, not production claims).

## 5. DeltaNet preparation and reference implementation results

- Contract analysis from the NEON generator (`emit-delta`): 4-chain binary64
  L→R FMA reduction, `(a0+a2)+(a1+a3)+tail`; f64 decay multiply → f32;
  `delta=(v−p)β`; fused correction; `o=dot·(1/sqrt(sk))`. The recovered
  kernel reproduces this exactly on its general path; its `s_k=128` fast path
  uses DD arithmetic with conservative guards and exact per-token fallbacks.
- **Independent comparison harness** (`qualify-delta.fs`): GPU vs
  `ssm-delta-f32-native`, five tokens in 1+2+2 sub-batches against persistent
  state, executed twice, on 27B/0.8B shapes and synthetic s_k=6/7 tails, with
  adversarial injections (decay exp(−70)/1.0, beta 0/subnormal/1.0, zero and
  subnormal state rows, cross-chain cancellation pair, large v).
- **24/24 checks PASS × 3 runs** (outputs, persistent state, repeats,
  canaries, stacks all bit-exact; no leaks). Bench ≈ 0.89–1.01 ms (debug) /
  0.59 ms (non-debug) per B=1 27B-shape step — plausibly ≳10× below the
  ~9.6–10 ms/step the R4B handoff measured for the CPU island, pending
  integration.
- Honest caveat: the fast path's guards absorb a summation-order difference
  without formal proof; documented as the top remaining-work item.

## 6. Remaining numerical or architectural blockers

1. Delta fast-path guard proof / wider fuzz (top item; see REMAINING-WORK §1).
2. `rmsnorm_head_f32_exact` (ssm_norm) and the 2-pass RMSNorm experiment are
   unqualified; silu_mul/q8/vec-add/rmsnorm recorders lack 4C-specific
   coverage.
3. Production `op-layer-linear-core` integration (Metal backend registration,
   per-layer offsets, graph=3 fusion, taps, 0.8B F16 policy, whole-model
   equivalence) — substantial, deliberately not forced (see §7).
4. Minor: harness shares helpers per-file; multi-layer offset arithmetic
   untested.

## 7. Focused integration and verification (Milestone 5)

Decision: **retain Conv1D + DeltaNet as qualified reference components; no
production registration.** Rationale: the recovered production hooks are
no-op by default, so nothing in production changed; adopting them requires
the full linear-core chain (ssm_norm head-wise norm, silu_mul, q8 ssm_out
borrow, FFN/residual fusion, taps, graph=3 topology, whole-model gates), which
is not a bounded change. This follows the assignment's explicit fallback rule.

Verification performed instead: the R003.F.4B focused regression suite
re-run **14/14 PASS** on this branch with evidence redirected so the R4B
archive remains byte-for-byte (`evidence/r4b-focused-regressions.json`).
No benchmark campaign, no 27B whole-model runs (out of scope).

## 8. Repository status and continuation point

- Branch `feature/metal-deltanet-conv1d` (not merged to `main`; see below).
- Commits: `8ddc414` (recovery checkpoint) → `eca5592` (M3) → `e6291b6` (M4)
  → `4c417a0` (closeout documents + checksum manifest), followed by
  hash/duration record commits at the branch tip. Starting main was
  `4d9b354`; the interrupted session's own commits are `0608256` and
  `d6a0f8b`. The exact tip hash is whatever `git log --oneline -1` reports
  at continuation time (it can only differ from these records by trivial
  documentation bookkeeping).
- Working tree clean at closeout except intentionally retained ignored
  material (documented below); `git worktree list` single entry.
- Merge decision: **not merged into local `main`.** The work is
  independently useful only as a qualified reference component without
  production registration; per AGENTS "research branches not yet suitable for
  integration may remain unmerged," and the assignment explicitly permits
  retaining qualified components. The branch is committed, clean, and ready
  for continuation (R003F4C-HANDOFF.md).
- Archive integrity: all historical `experiments/` content byte-identical to
  base `4d9b354` except the two in-scope directories
  (`evidence/archive-integrity.json`, `ok=true`).
- Evidence checksums: `evidence/sha256sums.txt` (regenerated without
  self-reference at closeout).
- No assignment-owned processes remain (PID records verified empty).
- Retained ignored material: `build/tmp/r003f4c/` (the interrupted session's
  own scratch: one per-experiment dylib — left as found, not this
  assignment's); `build/tmp/r003f4c1/` disposable driver/logs removed at
  closeout after evidence promotion. No external directories were created.

## 9. Closeout summary items

1. **What Neon completed:** M1 inventory + M2 state ownership/hooks
   (committed) + uncommitted kernels, generator, exec-graph fix, harness WIP,
   one failed validation run (§1).
2. **Recovered changes and commit IDs:** `8ddc414` (verbatim WIP
   checkpoint), then repaired/qualified in `eca5592`, `e6291b6`
   (see RECOVERY-INVENTORY.md).
3. **Failed-qualification cause:** SIGSEGV from reversed `u32-arr!` operands
   in fixture code, proven by deterministic reproduction and signal probes;
   two further latent defects documented (§3).
4. **Conv1D results:** 46/46 PASS × 3 runs; full coverage table
   (CONV1D-QUALIFICATION.md).
5. **DeltaNet results:** 24/24 PASS × 3 runs; reference kernel retained;
   guard-soundness caveat (DELTANET-FEASIBILITY.md).
6. **Blockers:** guard proof, unqualified head-norm/2-pass pieces, production
   integration scope (REMAINING-WORK.md).
7. **Recommended next tasks:** DeltaNet guard work → head-norm qualification →
   `op-layer-linear-core` integration design/implementation (REMAINING-WORK.md
   ordering).
8. **Repository status / continuation commit:** branch
   `feature/metal-deltanet-conv1d`, clean, unmerged; continuation at the
   current branch tip (recovery content commits: `8ddc414` → `eca5592` →
   `e6291b6` → `4c417a0`, followed only by documentation hash/duration
   records at the tip).
9. **Agent identity/duration/expenditure:** agent model DeepSeek V4.1 Flash
   (provider `openrouter`, model `deepseek/deepseek-v4-flash`); no Claude/
   Anthropic models, subagents, or local advisors were used (repository
   policy). Wall-clock duration of this recovery session ≈ 30 min (first
   repository inspection ≈ 11:09 to the hash-record commit ≈ 11:39 EST
   2026-12-22; exact per-commit timestamps in git). Expenditure: no reliable
   token/cost accounting is available in this environment — not reported
   rather than estimated.
