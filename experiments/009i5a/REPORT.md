# FORTHBrain 009I.5A — R002.C Step 1 Production Integration

**Status: complete.** Verifies the R002.C architecture Step 1 (behaviour-preserving
kernel-contract record redesign) is bit-identical for the incumbent and adds the
fail-closed/precondition machinery. No candidate kernel is shipped (Steps 2–5 are
future assignments). Scope confirmed with the user on 2026-12-06: **Step 1 only**.

## 1. Assignment

Implement Step 1 of `experiments/r002c-hardware-research-corrections/
production-integration-architecture.md` §4 (the "trusted" behaviour-preserving
milestone) and the acceptance tests in `production-integration-acceptance-tests.md`
that are in scope for Step 1 (Groups A–F; E-group candidate tests are explicitly
out of scope because no candidate ships).

## 2. Starting state

| Item | Value |
|---|---|
| Canonical repository | `/Users/<user>/dev/FORTHBrain` |
| Main starting commit (expected/actual) | `b7306a1ed8b55ca5b3c46dd99f9ad08db29a638d` |
| Research worktree (read-only) | `~/dev/.worktrees/FORTHBrain/r002/` |
| Research HEAD | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` |
| Model used | DeepSeek V4 Flash via OpenCode (no Claude/Anthropic model or subagent) |
| Hardware | Apple M3 Max, 12P+4E, 128 GiB, Gforth 1.0.2 arm64 |
| Pre-change broad regression | **273 tests, 0 failures, 0 errors, 0 skips** (1729.5 s) |

## 3. Changes (production source)

- **`src/kernel-contract.fs` (new, portable)** — paired kernel-contract records
  (16 cells per the architecture), tier constants, part-based publication API
  (≤8 locals per word; see design note), gate eligibility core
  (`contract-pair-eligible?`), dispatch precondition enforcement
  (`contract-check-dispatch`, C1–C4), explicit numerical-profile machinery (B5),
  diagnostics.
- **`src/batch-ops.fs`** — publishes `TIER-SCALAR` records for the portable
  defaults.
- **`src/qwen35-model.fs`**
  - `q35m-{q8,f16,bf16}-paired?` rewritten as property checks against the records
    (no hardcoded kernel names).
  - `q35m-sig` extended 37→44 cells: contract-record address + tier for every
    family (q8/f16/bf16) and the active numerical profile (D2).
  - `q35m-use-portable` / `q35m-use-q8/f16-portable` publish `TIER-SCALAR`;
    `q35m-use-q8/f16-ggml` publish `TIER-GGML`.
- **`src/gemm-native.fs`** — `pool-gemm-{q8_0,f16,bf16}` now source the raw and
  single-call GEMM tokens from the family record (A3/A4) and enforce dynamic
  dispatch preconditions; the concrete GEMM tokens are published at load.
- **`backends/apple-arm64/backend.fs`** — publishes `TIER-FUSED2` records for the
  native single-worker set (`(forthbrain-bind-native-single)`) and the pooled set
  (`forthbrain-parallel-on`), with a fail-fast consistency assertion on the pooled
  GEMM kernel slots.

**All changes are declarations and gate plumbing only; no kernel or accumulation
tree changed.** The incumbent behaviour is asserted bit-identical (A2).

## 4. Verification summary

| Check | Result |
|---|---|
| A1 incumbent batch eligibility (4 configs: 08b/27b × w2/long32, nw 8/10, B=8) | **PASS** — eff_batch=8, fb=none, batch-compatible=true |
| A2 pre/post byte identity (prefill + decode logits, all 4 combos) | **PASS** — bytes_differ=0 across 8 files |
| A3/A4 raw-xt coupling (sentinel kernels, pool dispatch) | **PASS** |
| B1 custom-op fallback (real 0.8B, production path) | **PASS** — eff=1, fb=custom-op |
| B2–B5, C1–C4, C5, D3, D4 synthetic record tests | **PASS** |
| Full broad regression (`TERM=xterm-256color python3 -m unittest discover -s tests`) | **PASS** — **276 tests, 0 failures, 0 errors, 0 skips** (1683.8 s; 273 pre-change + 3 new). One prior post-change run recorded a single failure in `test_pool_safety_009i4r3.check-dispatch-kernel-throw`, the **pre-existing intermittent flake** documented by R002.R (regression-assessment.md root cause #3); the suite passes 3/3 rerun directly and the full run is clean. |
| Archive integrity (verify_archives_009i5a.py) | **PASS** — 1341 archives preserved; recovery drafts intact |

## 5. Key design decisions

1. **Publication split.** `gemm-native.fs` publishes the concrete GEMM dispatch
   tokens at load (so `pool-gemm-*` dispatch the published pair even before the
   backend binds), while the op-level tokens (gemv-xt / op-mm-xt) are completed by
   the binding words. A partial record (zero op tokens) is not batch-eligible.
2. **Op-level matmul token (record cell 15).** The 16-cell record's reserved slot
   15 carries the op-level matmul token (`pool-gemm-F` for pooled sets), so the
   gate can verify the *actual* `op-matmul-*` binding against the same record
   without any name matching.
3. **Gforth locals constraint.** Native gforth-fast miscompiles/behaves
   unreliably with definitions using many locals as store targets and reverses the
   mapping of multiple independent `{ }` groups. All publication words use ≤8
   locals in a single group; the drivers use variables.
4. **`getenv` shape.** This Gforth's `getenv ( c-addr u -- c-addr2 u2 )` returns
   `(0 0)` on miss (no flag); helpers were written for that shape.
5. **Profile machinery** is minimal: `kernel-contract-profile` holds an explicit
   tier; `TIER-ALT-ROWLOOP` records are eligible only under that profile (B5);
   `TIER-EXPERIMENTAL` is never selectable (B3).

## 6. Remaining limitations / notes

- The pool-gemv wrappers do not carry a dispatch precondition check (only the
  pool-gemm batch path does); Step-1 records are permissive so no incumbent
  change. A future candidate with restrictive per-shape preconditions must also
  gate the GEMV path.
- The R002.E `1/60` pooled-portable-reference variation (`bf16-tmp` shared
  scratch) was not modified (R002.C §5.10).
- Candidate integration (Steps 2–5) not performed; no candidate shipped.

## 7. Scope compliance

- No numerical contract or neural computation code modified.
- No historical archive modified; recovery drafts byte-identical.
- Research worktree treated read-only.
- Nothing pushed or published.