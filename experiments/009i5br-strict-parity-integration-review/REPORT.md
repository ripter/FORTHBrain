# 009I.5B.R — Targeted strict-parity kernel integration verification

Independent verification of the completed **R002.C Step 2** production
integration of the strict-parity BF16 and FP16 fused2 pre-widened LDNP kernels
(`r002-bf16-f2-pw-ldnp`, `r002-f16-f2-pw-ldnp`).

This is a targeted integration verification, not a new hardware research
assignment and not a general architecture audit.

## Overall assessment

**B — Specific correction or validation required.**

No numerical defect and no production integration defect was found. The
integrated implementations are the qualified research candidates; the numerical
contract holds; production selection, batching, invocation and fallback behave
as documented; and the archived regression evidence is sound.

The **B** rating is driven by one **material evidence defect (N-1)** in the
archived numerical record: the archived 27B **long32** "decode" captures do not
exercise the decode path at all. Three non-blocking documentation findings
(**D-1**, **D-2**, **D-3**) and one non-blocking methodological finding
(**P-1**) are also recorded. None requires a code change, a re-measurement
campaign, or reopening any previously closed item.

## Repository state

| Item | Expected | Actual |
|---|---|---|
| Canonical HEAD at start | `aedcb65a1c5d04a4d8d44ab649b9078ab12357fe` | `aedcb65a1c5d04a4d8d44ab649b9078ab12357fe` |
| Integration starting commit | `a3a8820fad8ce7040a4cf3f3efc64515b399b4d7` | present in history; `262c278` is the integration commit |
| R002 research worktree | `0fc033800f7dcf74cbbf6a8e943dd3211779e384`, read-only | `0fc033800f7dcf74cbbf6a8e943dd3211779e384`, clean, untouched |
| Working tree | only the two untracked recovery drafts | only the two untracked recovery drafts (byte-identical) |

## What was independently verified

### 1. Numerical and implementation verification — **verified**

- **Generator provenance:** `src/arm64/generate-r002-strict.fs` is byte-identical
  to the R002 research generator
  (`99ccb42b0c6a2e0f60c9f0d66c70820bb16bbde03b8ee3dd051c027512789409`,
  27,063 bytes both sides).
- **Only the qualified kernel is emitted:** `nm -gU` shows each production dylib
  exports exactly one symbol — `_r002_bf16_f2_pw_ldnp` and
  `_r002_f16_f2_pw_ldnp`. The other four research suite members are not built
  into production.
- **Instruction identity with the archived research build:** 253 (BF16) and 250
  (FP16) instructions; **all encodings identical**; mnemonics identical. Only
  the printed absolute branch targets differ, by the function base offset
  (research `0x850`, production `0x2a0`).
- **Binary64 accumulation:** 37/37 `fmla` instructions are `fmla.2d`; **zero**
  binary32 accumulate instructions are present in either kernel.
- **Single rounding per output row:** exactly two narrowing sites —
  `fcvtn v0.2s, v0.2d` (2 rows) and `fcvt s0, d0` (1-row tail and K>8192
  fallback).
- **ABI and register preservation:** `x19..x22` and `d8..d15` saved/restored;
  libcc ABI `(W x y M K)` identical to fused2.
- **Canary (independent re-run):** 198 cases, 0 fails,
  `canary_bytes_bad_total=0`, `bytes_differ_total=0`, `status=PASS` — byte-for-byte
  identical to the archived `canary.out`. Covers accumulation-tree compatibility
  against the **production fused2 incumbents**, guard integrity, every tail and
  the K>8192 fallback, odd M=1025, and worker invariance at nw=8 and nw=10.
- **Adversarial fixture (independent re-run):** 7 cases, 0 fails, `status=PASS`.
  The deliberately incorrect `wrong.bf16.f32acc` control **remains detectable on
  all 8 rows**, while both candidates, both incumbents and both portable
  references produce exactly `0x40780000` (3.875) at K=264, M=8.
- **Fail-closed exit discipline:** both self-test injection modes exit 1
  (`canary` → `canary_bytes_bad_total=1`; `numeric` → `bytes_differ_total=1`).
- **No greedy-token substitution** was used anywhere in this review; every
  comparison is a complete byte-for-byte logit-vector comparison.

### 2. Production selection and batching — **verified**

`probes/009i5br-binding-report.fs` prints the resolved execution-token names in
every state (visible evidence, not only pass/fail assertions):

| State | GEMV binding | GEMM tokens | Records |
|---|---|---|---|
| pooled strict (nw=8) | slots = `r002-{bf16,f16}-f2-pw-ldnp` | `gemm-*-f32-raw` / `gemm-*-forth-neon` (incumbent) | tier 3 `TIER-FUSED2`, concrete GEMV = candidate |
| single strict | `op-matvec-*` = candidates | incumbent | tier 3, concrete GEMV = candidate |
| incumbent (single) | `gemv-*-f32-forth-fused2` | incumbent | concrete GEMV = fused2 |
| incumbent (nw=8) | slots = fused2 | incumbent | concrete GEMV = fused2 |

- Production defaults unchanged; selection fully reversible.
- GEMM implementations remain correctly paired in every state.
- All three family pairs (`bf16`, `f16`, `q8`) are gate-eligible in every state.
- Contract fields: `max-b=0`, `m-parity=0`, `min-k=0`, `k-blk=0`, `min-align=0`,
  `pool-safe=1`, `worker-invariant=1`, `batch-capable=1`.

**`max-b=1` interpretation — confirmed correct.** `src/kernel-contract.fs:446`
reads `mx 0<> B mx > and if throw`, so `max-b=0` means *no B restriction* while
`max-b=1` would refuse every batched GEMM and break effective batching. The
candidates are GEMVs that only execute at B=1; `max-b` governs the unchanged
batched GEMM path. The published `max-b=0` is correct and the final records
accurately describe the supported operation domain.

**Bounded Qwen3.5-0.8B production-path reproduction** (production entry points
only; batch gate **not** bypassed):

| cfg | req batch | eff batch | fallback | sig |
|---|---:|---:|---|---|
| incumbent | 8 | 8 | none | match |
| incumbent | 1 | 1 | batch-size-1 | match |
| candidate | 8 | 8 | none | match |
| candidate | 1 | 1 | batch-size-1 | match |

**Complete logit parity:** 8 independent 993,280-byte captures collapse to 2
distinct SHA-256 values (prefill `ffd13842…`, decode `34c7fec5…`); every
pairwise comparison is 0 differing bytes — incumbent vs candidate, batched vs
sequential, and independent vs archived.

**Actual candidate invocation** (`probes/009i5br-model-invocation.fs`, a new
model-level probe): with `forthbrain-parallel-r002-strict 8` selected, the pool
slots were asserted to hold the candidates, a counting/delegating proxy was
installed and the records republished, then a clean production prefill was run
(`eff_batch=8, fb=none, sig=match`). The FP16 candidate slot was dispatched
(`f16_seen=1`, `f16_calls>=8`) and the resulting logit vector is **byte-identical**
to the plain candidate run. The same probe also showed that an **unqualified**
token in the slot is refused by the gate (`pair_eligible=0`, `fb=custom-op`,
`eff_batch=1`), confirming that the candidates' `TIER-FUSED2` qualification is
load-bearing for batch eligibility.

The BF16 GEMV path is not exercised by Qwen3.5-0.8B-UD-Q8_K_XL (no BF16 tensors in
this quantization), so BF16 candidate invocation is not observable on this
model; it is covered by the model-free canary/adversarial/A-B evidence and by
the archived 27B evidence.

**Custom-operation fallback:** `009I5B_CUSTOM_FALLBACK_OK calls=1209` under the
candidate configuration — identical to the archived result. The candidates do
not widen batch eligibility.

### 3. Numerical consistency and persistent state — **verified, with N-1**

Six independent state captures (requested batch 8, nw=8) are **all pairwise
byte-identical** (`f219bfb4…`) and byte-identical to all six corresponding
archived captures:

| case | order | signature | cache | pending | reused / new | replay | reason | eff batch |
|---|---|---|---|---|---:|---|---|---:|
| unchanged | incremental | match | valid | 0 | 9 / 7 | no | none | **7** (partial final batch) |
| unchanged | fresh | — | — | — | 0 / 16 | yes | forced | 8 |
| cand | incremental | **mismatch** | **invalid** | **−2081** | 0 / 16 | yes | **state-invalidated** | 8 |
| cand | fresh | — | — | — | 0 / 16 | yes | forced | 8 |
| cand-fresh | incremental | match | valid | 0 | 9 / 7 | no | none | **7** |
| cand-fresh | fresh | — | — | — | 0 / 16 | yes | forced | 8 |

Both required representative reproductions were performed:

- **Selection-change replay** (`cand/incremental`): signature mismatch → cache
  invalidated → pending continuation refused (`-2081`) → full replay with
  `state-invalidated` → byte-identical to a fresh candidate run.
- **Unchanged-policy incremental reuse** (`unchanged/incremental`): signature
  match → cache valid → 9 tokens reused / 7 new → no replay → `eff_batch=7`
  (partial final batch) → byte-identical to the fresh incumbent run.

The requested prefill chunk size remains outside the cached-state compatibility
signature, so strict numerical equivalence across supported batch configurations
is an integration requirement — confirmed both in the archived 22-capture matrix
(b1 == b2 == b4 == b8 == b16) and independently here (b1 == b8).

**F-1 closure preserved**; no signature, gate, hook or interface change was made
by the integration.

### 4. Performance evidence — **verified, with P-1**

All **11** archived comparisons were cross-validated field by field against
their indexed raw logs (`A_min/med/max`, `B_min/med/max`,
`paired_speedup_min/med/max`, `wbytes`, `M`, `K`, `workers`, `rounds`,
`ranges_overlap`): **all 11 MATCH**. Correct production fused2 incumbents (not
`fused4`), matched worker configurations, `bytes_differ = 0` throughout.

Speed-ratio arithmetic verified at the source: the tool stores the **per-round**
paired ratio `A_us*1000/B_us` and reports the min/median/max of those per-round
ratios — not a ratio of medians.

The unfavourable raw measurement is preserved: `ab-1.out` (11 rounds) shows
`paired_speedup_min = 0.986` with `ranges_overlap = -1`, and is explicitly
explained in `kernel-performance-results.json`; the reported c01 figure comes
from the 19-round `ab-1-r19.out` (min 1.224).

**Independent alternating A/B** (4 representative comparisons, 7 rounds, host not
quiet): see `performance-evidence-review.md`. Complete parity
(`bytes_differ = 0`) in all four. The large shape reproduces the archived result
closely (BF16 min 1.203 vs 1.224; FP16 min 1.222 / med 1.240 vs 1.214 / 1.241).
The small `08b_attn_q` shape reproduces the median (1.191 vs 1.212) but its
paired minimum is noise-dominated — **0.992 for FP16 c10**, below the archive's
own `min > 1.0` rule (Finding P-1).

**FP16 outstanding qualification — closure confirmed.** All five required
configurations pass with minima above 1.0 against the correct incumbent.

**Complete-model timing** correctly distinguishes modest model-level gains from
isolated kernel improvements, with the GEMV-share reconciliation (BF16 GEMV ≈15%
of the 27B nw=10 decode step bounds the achievable model-level gain near +1–2%;
measured ≈+0.6–1%) and no bandwidth-ceiling claim.

### 5. Regression and known limitations — **verified**

- Broad regression: **286 discovered, 286 ran, 286 passed, 0 failures, 0 errors,
  0 skips, exit 0** (`Ran 286 tests in 1739.232s`, `OK`, `BROAD_RC=0`). Not
  re-run, per the assignment.
- All 48 archived captures decompress to the size and SHA-256 recorded in
  `manifest.json` — no manifest mismatches.
- The intermittent invocation-probe failure is preserved and classified as the
  **historical worker-slice mismatch** (`bf16_calls_after_gemv=7`,
  `f16_calls_after_gemv=4` against 8 workers), not a newly introduced
  integration defect.
- The wider-module SIGILL limitation remains unresolved and was not reopened.
- The `009I5B_BINDING` cosmetic locals artifact in the A/B tool was
  independently reproduced (`A_xt=<unnamed-libcc-word>`, corrupted label
  strings), confirming the archive's note. Authoritative binding identity is
  asserted by `probes/smoke.fs` and, independently, by this review's
  `probes/009i5br-binding-report.fs`.

### 6. Process and workspace observations

No stray `gforth` processes were present at the start or end of this review. The
009I.5B report records three abandoned `gforth-fast` processes found during the
final broad regression (two leftover A/B benchmark processes and one
`probe-c-persistent-state.fs` runaway that had accumulated 233 CPU-minutes),
killed by PID.

**Recommended small durable improvement (not implemented, per scope):** have the
benchmark/capture drivers record their own PID to a file under
`build/tmp/<assignment-id>/pids/` at start and remove it on normal exit, so a
timed-out or interrupted session leaves a machine-readable list of its own
inference processes. This is a few lines in the existing runner scripts, requires
no new subsystem, turns manual `ps | grep gforth` discovery into a deterministic
cleanup step, must not kill anything it did not start, and must not touch
unrelated user processes.

## Findings

| ID | Severity | Summary |
|---|---|---|
| **N-1** | **material — evidence defect** | The archived 27B **long32** "decode" captures are byte-identical duplicates of the prefill captures; **zero decode forward steps ran**. |
| **P-1** | non-blocking — methodological | The `min > 1.0` support rule is noise-dominated for the ~50 µs `08b_attn_q` shape at low round counts (independent c10 min = 0.992). |
| **D-1** | non-blocking — verification coverage | The archived `archive-integrity.json` documents 3 modified production files but omits the **7 newly added** production/test files. |
| **D-2** | non-blocking — documentation | The whole-file SHA-256 of the two new strict dylibs is not a stable reproducibility handle (fresh linker `LC_UUID` per link); the emitted `.s`, the `__TEXT,__text` section and the instruction encodings are byte-identical. |
| **D-3** | non-blocking — reproduction | `probes/README.md` does not state the required working directory. Its explicit commands are repository-root-relative and correct, but the model-free probes are listed by filename only, and the tool sources use relative `require` paths that invite a from-`tools/` invocation — which fails. |

### N-1 in detail

All six archived `27b-long32-*` captures share one SHA-256
(`b7611136…`). Independently confirmed by `probes/009i5br-27b-decode-audit.fs`
on Qwen3.8-27B-UD-Q8_K_XL (nw=10, candidate selected):

```
long32: generated_tokens=1  stop_reason=EOG  generated_ids=248046
         prefill_vs_post_decode_bytes_differ=0
         decode_forward_steps=0  (first sampled token was EOG; arch-step never ran)
w2:     generated_tokens=8  stop_reason=MAX  generated_ids=9419 0 2500 628 353 1438 488 3242
         prefill_vs_post_decode_bytes_differ=918256
         decode_forward_steps>=1
```

The review's own 27B dumps are byte-identical to the archived captures
(`w2-prefill` = `863a1a72…`, `w2-postdecode` = `696f00b7…`, both long32 vectors =
`b7611136…`), so the audit reproduces the archive exactly.

**Mechanism:** `src/generate-cached.fs` `(cgen-decode-loop)` is entered with
`have-logits? = true`, so iteration 0 samples from the prefill logits without
running `arch-step`. For the 27B long32 fixture the first greedy token (248046)
satisfies `tok-eog?`, so the loop `leave`s before any decode forward pass and
`cgen-logits-buf` still holds the prefill logits.

**Statements requiring correction (documentation only):**

1. `complete-model-numerical-parity.json` — `"decode_long32_8_committed_tokens"`
   and the note "production prefill plus eight actual committed decode steps per
   capture (the decode path is exercised on real layers)".
2. `REPORT.md` — "prefill and decode (8 committed decode tokens on 27B)".
3. `tools/run_27b_bounded.py` docstring — "at least one actual committed decode
   step (8 generated tokens)".

**The 27B decode-path parity conclusion survives**, evidenced by the 27B w2
fixture (918,256 differing logit bytes, 8 committed tokens, ≥7 decode forward
steps) and by the 0.8B w2 and long32 fixtures (both decode captures differ from
their prefill captures). The 27B complete-model timing used w2 and is unaffected.
No re-measurement is required.

## Workspace, model and duration

- Canonical checkout `main`, start `aedcb65a1c5d04a4d8d44ab649b9078ab12357fe`.
- R002 worktree read-only at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`, clean.
- Model: **MiniMax-M4** (`openrouter/minimax/minimax-m4`). Not a Claude or
  Anthropic model; eligible under AGENTS.md. No Claude or Anthropic model, no
  delegated subagent and no local model advisor was used.
- Duration: active investigation from approximately 14:22 to 14:41 EST on
  2026-12-07 (≈20 minutes), plus one bounded 27B audit run justified by the
  concrete N-1 discrepancy.
- Temporary artifacts under `build/tmp/009i5br/` (logs, independent captures,
  rebuild scratch, libcc caches). Reproducibility-critical evidence has been
  promoted into this archive; the remainder is disposable. The raw A/B logs are
  ~7 MB each (dominated by NUL padding from the cosmetic `009I5B_BINDING` echo
  artifact) and were promoted gzip-compressed with their raw SHA-256 recorded in
  `evidence/logs/indep-ab-raw-sha256.txt`.
- Host was not quiet during the A/B reproduction (`[redacted desktop monitor]` ≈19.6% CPU,
  `[redacted unrelated desktop app]` ≈8.3% CPU — unrelated user processes, preserved untouched).

## Files

- `REPORT.md` · `numerical-contract-verification.md` ·
  `production-path-verification.json` · `performance-evidence-review.md` ·
  `integration-readiness.md` · `archive-integrity.json`
- `probes/` — four independent probes: `009i5br-binding-report.fs`,
  `009i5br-model-invocation.fs`, `009i5br-27b-decode-audit.fs`,
  `009i5br-verify-integrity.py`
- `evidence/logs/` — all independent raw tool outputs (canary, adversarial,
  canary self-tests, smoke, custom-fallback, binding report, model invocation,
  27B decode audit, 4 captures, 6 state cases, 4 A/B comparisons, dylib hashes,
  instruction-identity artifacts, integrity run)

## Archive integrity

See `archive-integrity.json`: 1,861/1,861 historical tracked experiment files
byte-identical; full non-experiment surface 3 modified + 7 added, 0 removed;
R002 worktree unchanged at `0fc0338` and clean; both recovery drafts
byte-identical and still untracked; all 48 archived captures match
`manifest.json`.
