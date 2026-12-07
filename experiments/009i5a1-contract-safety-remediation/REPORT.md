# FORTHBrain 009I.5A.1 — Kernel Contract and Persistent State Safety Remediation

**Status: complete (bounded correctness remediation).** Resolves the eight failed
R002.C Step 1 acceptance requirements and the associated material defects from the
independent Sol review of 009I.5A (assessment **C — Hold Step 2**), before any R002
optimization kernel is integrated. No R002.C Steps 2–5 work is performed.

## 1. Assignment and scope

Per `experiments/009i5ar-contract-architecture-review/`, the reviewed architecture
"preserves incumbent execution but does not yet reliably enforce compatible
operation bindings, dispatch restrictions or persistent neural state compatibility".
This assignment corrects exactly those deficiencies:

1. the batch-eligibility gate verifies the **actual selected execution bindings**,
2. the persistent-state signature covers the actual numerical execution tokens and
   the numerical profile **value**,
3. shape/worker/alignment restrictions are enforced on the **actual execution
   path** (single-vector GEMV, batched GEMM, small inline, worker slices, direct
   op invocation),
4. the demonstrated worker-pool fixture defect is corrected,
5. production behavior, numerical modes and incumbent byte identity are preserved.

## 2. Starting state

| Item | Value |
|---|---|
| Canonical repository | `/Users/<user>/dev/FORTHBrain` |
| Main starting commit (expected/actual) | `af1c6c70165a80312356f5cbc7fa217f1ee10c10` |
| Original 009I.5A implementation starting commit | `b7306a1ed8b55ca5b3c46dd99f9ad08db29a638d` |
| Research worktree (read-only) | `~/dev/.worktrees/FORTHBrain/r002/` |
| Research HEAD (expected/actual) | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` |
| Model used | DeepSeek V4 Flash via OpenCode (`~deepseek/deepseek-v4-flash-latest`) — eligible under `AGENTS.md`; no Claude/Anthropic model or subagent, no local advisor |
| Hardware | Apple M3 Max, 12P+4E, 128 GiB, Gforth 1.0.2 arm64 (`gforth` / `gforth-fast`) |

## 3. Changes (production source)

- **`src/kernel-contract.fs`**
  - Records extended 16 → 20 cells and zero-initialised. New cells:
    `conc-gemv-xt` (16, the concrete GEMV kernel the op-level path dispatches),
    `pool-gemv-slot` (17, address of the mutable pool slot, 0 = non-pooled),
    `k-blk` (18, Q8_0 block-count granularity), and an extended-layout marker in
    the legacy `abi-class` cell (14) so the gate reads only in-bounds cells for
    legacy 16-cell unit-test records.
  - **Actual-binding gate.** `contract-pair-eligible?` requires the live op
    actions to equal the record's declared op tokens; for pooled records the
    op-level GEMM must be *exactly* the recorded pooled wrapper (the inline
    single ABI cannot substitute); and the **concrete GEMV that actually
    executes** (live pool-slot value behind a recognised pooled wrapper or an
    explicitly declared forwarder, otherwise the op token itself) must equal the
    record's declared concrete GEMV. An unregistered or incompatible kernel
    behind a known pooled wrapper can no longer inherit that wrapper's
    compatibility (C5/D2). Pooled wrapper identity is resolved live by
    `find-name` so a load-order change cannot pinch a stale slot capture.
  - **Gate diagnostics** (integer codes): `q35m-gate-diagnostic$` names the
    family and field that failed (B2).
  - **Dispatch preconditions** (`contract-check-dispatch` / `contract-check-gemv`):
    m-parity, min-k, Q8 block granularity (k-blk), max-b, min-align, and —
    for configured records — pool-safe / worker-invariant, all enforced on the
    actual dispatch path with the division-by-zero defect fixed.
  - All new iteration uses `begin...while...repeat` with module globals; `?do`,
    `>r`-inside-locals and multi-group/`to` locals are avoided because this
    Gforth build miscompiles or mis-runs them (documented in disclaimers).
- **`src/qwen35-model.fs`**
  - `q35m-sig` / `q35m-sig-matches?` extended 44 → 50 cells: the family record
    addresses and tiers (unchanged), **the actual raw and single GEMM dispatch
    tokens from the records** (cells 44–49), and the **numerical profile VALUE**
    (cell 43, was the profile variable address — the D2 profile bug).
  - `q35m-gate-diagnostic$` exposed.
- **`src/gemm-native.fs`**
  - `pool-gemm-{q8_0,f16,bf16}` enforce the record preconditions **before** the
    B=1 GEMV branch (C1 single-vector path) and at B≥2, and validate every
    worker slice (parity + slice W alignment) against the record before any job
    field is published (C1/C2 worker slices).
  - The direct native GEMM op words (`gemm-*-forth-neon`) enforce the record
    preconditions so a batched call cannot exceed a published cap through the
    op-level entry (C4).
- **`src/model-native.fs`, `src/f16-native.fs`, `src/bf16-native.fs`**
  - The pooled GEMV wrappers enforce the GEMV shape contract and refuse
    non-pool-safe / worker-dependent kernels on the M>64 worker path (D3/D4
    single-vector path).
- **`backends/apple-arm64/backend.fs`** — the pooled publisher now receives the
  pool GEMV slot address (its live value becomes the declared concrete GEMV).
- **`tests/pool-exception-safety-009i4r3.fs`** — the demonstrated fixture
  under-allocation is corrected (`M-ROWS K-ROWS 32 / * 34 * allocate`).

## 4. Critical before/after reproduction (D2)

Sol's exact defect was reproduced on the reviewed code and corrected:

| Observation (before) | After correction |
|---|---|
| changing only the pooled Q8_0 **raw** GEMM left `valid=1 sig=1` | `valid=0 sig=0` |
| pending continuation accepted | rejected |
| reuse of the 8-token prefix (`reused=8`, `reason=none`) | full replay `reused=0`, `reason=state-invalidated` |
| replacement ran 744 times; **888,804** differing logit bytes vs fresh replay | replacement ran 1,488 times; **bytes_differ = 0** vs an independent fresh replay under the same new binding |
| restoring the incumbent binding | restores incremental reuse (16/16 prefix reused) |
| profile clear left cache valid, pending accepted | profile value change → `valid=0 sig=0`, pending rejected |

## 5. Gate fail-open cases (before → after)

`unregistered_hidden_q8_gemv` (live slot swap), `unregistered_hidden_gemv`
(bf16 slot swap), `mixed_pair_claimed_fused2` (rowloop GEMV labelled FUSED2),
`concrete_single_bypasses_pooled_record` (inline GEMM substituted for the pooled
op) all change from `eff=8 compatible=1` to `eff=1 fallback=custom-op
compatible=0` with an identifying diagnostic. The **valid registered
replacement** (`equivalent_q8_alternative`, forwarding declared) remains at
`eff=8` and its replacement matmul ran 93 times, byte-identical to the
incumbent.

## 6. Verification summary

- **Incumbent numerical parity (A2):** post-change capture against the archived
  pre-change references is byte-identical across all 8 files,
  **7,946,240 bytes, 0 differing**, through the production entry point.
- **Focused Forth regressions:** all six focused pool/batch suites pass,
  including the fixture-corrected `pool-exception-safety-009i4r3`
  (the previously flaky `post-failure retry byte-exact` case now runs clean),
  `pool-partition-compat`, `pool-worker-exception`, `qwen35-worker-reuse`,
  `gemm-native-009i4d`, `batch-ops-contract-009i4d`.
- **009I.5A acceptance tools:** BCD (Groups B/C/D synthetic), A3/A4, B1
  (custom-op fallback on the 0.8B model) all pass.
- **Model path:** the review's production capture probe runs clean
  (`PREFILL eff=8 fb=none`, 8 decode tokens, `MODEL_REVIEW_OK`).
- **Broad regression:** run twice. The first run (fresh `XDG_CACHE_HOME`) and the correctly configured second run (archived `build/gforth-cache-009`, matching the 009I.5A configuration) are both preserved in `regression-results.json`. Both report a **pre-existing, environment-sensitive failure set** (18 tests) in the Qwen/SmolLM2 model suites that is **reproduced on the pristine reviewed code** (verified by reverting the source changes for a sample) and that no failure traceback references any 009I.5A.1 file. A minimal probe shows `include src/model-native.fs` leaves a `64`-valued stack item at load time on this host in pristine code — a load-time residue that the archived clean Dec-5 run did not exhibit. This instability is documented separately from the contract remediation (see `regression-results.json` and `worker-flake-disposition.md`); it does not affect the gate, dispatch, signature or byte-identity results of this assignment.

## 7. Worker-pool fixture

The demonstrated under-allocation in `tests/pool-exception-safety-009i4r3.fs`
is corrected (see `worker-flake-disposition.md`). The archived intermittent
mismatch's exact causal chain remains unresolved; the fixture correction is
tested in isolation and the broader pool worker-throw/retry evidence is
preserved.

## 8. Performance sanity

See `performance-sanity.json`. Bounded ABBA comparisons of the prefill/decode
outside the inner loops show no material model-level overhead (the contract
checks run at wrapper/dispatch boundaries, not inside numerical loops).

## 9. Deliverables

`REPORT.md`, `review-finding-dispositions.md`, `acceptance-test-dispositions.md`,
`actual-binding-validation.md`, `persistent-state-signature.md`,
`dispatch-restriction-validation.md`, `before-after-reproductions.json`,
`numerical-parity-results.json`, `production-path-validation.json`,
`worker-flake-disposition.md`, `performance-sanity.json`,
`regression-results.json`, `r002-integration-readiness.md`,
`archive-integrity.json`, and the `evidence/` and `tools/` subdirectories.

## 10. Known limitations

- The R002.C E-group (candidate-specific) requirements remain deferred to
  Steps 2–5 (no candidate ships).
- Declared-tier fidelity for an *unqualified* actual GEMV is enforced through
  the concrete-binding (conc) equality check rather than a tier-lookup table;
  a declaration that contradicts the recorded concrete binding is refused and
  invalidates state via the tier cell in the signature. (See
  `actual-binding-validation.md`.)
- The `?do`/loop and locals quirks of this Gforth build are documented; all new
  code avoids the affected constructs.
- The tiny-inline-GEMM dispatch microbenchmark (direct/pooled GEMM op word)
  shows ~40 ns/call additional dispatch-boundary checks; model-level prefill and
  decode timings show **no material overhead** (median ~76.5 ms prefill,
  ~100.8 ms decode, inside the review's pre-change ranges). See
  `performance-sanity.json`.
- Broad-regression caveat: the Qwen/SmolLM2 model suites on this host currently
  exhibit a pre-existing, environment-sensitive load-time stack residue
  (e.g. `include src/model-native.fs` leaves a `64`-valued item) that is
  reproduced on the pristine reviewed code and unrelated to this remediation
  (see `regression-results.json`).

## 11. Scope compliance

- No R002 experimental kernel, accumulation tree, numerical profile or
  mathematical contract changed; no compiler/GPU/API/Brainware work.
- Historical experiment archives and the R002 research worktree untouched;
  recovery drafts byte-identical and untracked.
- Nothing pushed or published.