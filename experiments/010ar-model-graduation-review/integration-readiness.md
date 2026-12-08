# 010A.R — Integration readiness

Scope: overall readiness of the 010A unified loading and supported-model
graduation for the next assignments (a standalone OpenAI-compatible chat
server, and R002.C Step 3). **No server, no endpoint, no kernel, no Brainware
and no new architecture was implemented.** The one-architecture-package-per-process
restriction was not removed.

## 1. Readiness summary

| Area | Readiness | Notes |
|---|---|---|
| Ordinary public `/load` for all three supported models | **Ready** | Independently verified end to end (load, generate, info, unload, failure recovery, same-package replacement). |
| Metadata-driven architecture selection | **Ready** | Verified with a deliberately misnamed file and with `general.parameter_count` absent from all models. |
| Supported-configuration classification | **Ready** | Three supported configurations; everything else refused with a category-naming diagnostic. |
| Pre-flight preservation of a loaded model | **Ready** | Verified with bit-identical live GGUF state and byte-identical logits after 140 inspection cycles. |
| Resource release / zero-tensor double-free fix | **Ready** | 60 cycles of the exact reported class plus 80 further cycles; no heap corruption; post-stress logits byte-identical. |
| Replacement state invalidation | **Ready** | Context cleared, cache valid, post-replacement logits byte-identical to a fresh baseline; 27B → 0.8B in-process. |
| Deprecated command delegation | **Ready** | `/load-experimental-27b` prints a deprecation notice and delegates. |
| Execution configuration (`/strict`) | **Ready with a documentation gap** | Selection, parity, batch eligibility, reversibility and portable isolation verified. `/ops` cannot verify the pooled form (F4). |
| Process lifecycle | **Ready** | 5 durable tests + 12 independent checks pass; unrelated processes preserved; stale records handled conservatively. |
| Step-2 documentation closure | **Ready** | All five findings closed additively; historical archives byte-for-byte unchanged. |
| Repository integrity | **Ready** | All seven incident points verified; residuals documented; nothing rewritten or deleted by this review. |
| **Engine information surface after a failed replacement** | **Not ready** | Stale identity strings and an aborting `fb-support-class$` (F1). CLI unaffected; a server would be affected. |
| **Pre-flight as a complete admission gate** | **Not ready** | Tensor requirements are not validated for SmolLM2-135M or Qwen3.5-0.8B (F2). |
| **Stable load-failure classification** | **Missing** | Only diagnostic strings are stable; numeric `throw` codes are not (and are partially corrupted by `brain-close nip throw`). |

## 2. What must be corrected before a standalone server is built

Ordered by priority.

1. **Fix the engine information surface after a failed replacement (F1).**
   - `fb-close` should clear the whole `ml-*` information state, not only
     `ml-class-v` and `ml-bytes-v`.
   - `(fb-open)`'s two failure paths should use `brain-close throw`, not
     `brain-close nip throw`: `brain-close` has stack effect `( -- )`, so `nip`
     underflows the data stack and `throw` re-throws a garbage code. Verified:
     the same failure yields `-2081` through `fb-load` and `-2082` through
     `fb-open`. Pre-existing (`b50f1b1`, 009I.3), but 010A added the words that
     are affected.
   - Add a durable test for the failed-*replacement* window. The current
     `run-recovery` only exercises a failed load with nothing loaded, which does
     not enter the `fb-loaded? if fb-close then` branch.
2. **Decide and document the `fb-load-check` contract (F2).** Either extend the
   SmolLM2 and Qwen3.5-0.8B configuration probes with tensor requirements (as
   the 27B profile already has), or state explicitly that `fb-load-check` is a
   metadata-level pre-flight for those two configurations and is not a complete
   admission gate.
3. **Add a stable load-failure classification word.** A small enumerated class
   (path / gguf-structure / architecture / tokenizer / configuration /
   package-conflict / initialization / resource) alongside the human
   diagnostic. This is the single most valuable missing engine interface for a
   server, and it removes the need to rely on unstable numeric codes.

## 3. Documentation corrections required

| Finding | Correction |
|---|---|
| F3 | `supported-model-matrix.md` reports the 27B working set as `165,324,032 B (cap 2048)`. Measured: 165,324,032 B at capacity 64, **425,410,560 B at capacity 2048**. Correct the value or the stated capacity. The SmolLM2 and 0.8B figures are correct at capacity 2048. |
| F4 | `execution-configuration.md` says `/strict` verification is by `/ops`. True for the single-worker form only; for `/strict N` (N>1) both the strict and incumbent pools publish `f16=pool-gemv-f16 bf16=pool-gemv-bf16`, and only the live pool kernel xts differ. |
| F5 | The CLI still prints `experimental: Qwen3.8-27B active; use /thinking off and small /max-tokens for faster turns.` for the graduated, supported 27B. Reword or remove. |
| F6 | `tests/qwen27b-load-010a.fs` prints its batch evidence after `fb-continue`, so the transcript shows `eff=0 fb=zero-new-tokens`. The in-script assertion holds; move the print before the continuation so the archived evidence shows the prefill's effective batch. |
| F7 | `evidence-manifest.txt` lists its own SHA-256, so `shasum -c` can never verify clean (22 of 23 entries verify). Remove the self-entry or exclude it. |
| F8 | `tools/bench-pids.py::record_child` contains a duplicated, unreachable signal-installation block. |
| F9 | The documented 27B decode rate ("about 1 token/s") is conservative; measured 2.60 tok/s decode and 0.87 tok/s prefill at 10 workers / batch 8. Not wrong, but worth updating. |
| F10 | `cli-load-with` runs the pre-flight twice per `/load` (explicit `fb-load-check` plus the one inside `fb-load`). |

None of these affect correctness of loading, resource management or numerics.

## 4. Regression evidence assessment

The archived broad regression result — 310 discovered, 310 executed, 310
passed, 0 failures, 0 errors, 0 skips — was reviewed rather than rerun, per
scope. The three updated graduation-related expectations were inspected in
source and all three reflect **intentional supported-model graduation**, not
weakened acceptance criteria:

- `tests/test_009hr1_remediation.py` — the pre-graduation 27B guard assertion
  was replaced by `test_04_27b_selection_metadata_only_after_graduation`. The
  engine change (ordinary validation now accepts the 27B) is the intended
  graduation.
- `tests/test_interactive_ux_009i3a.py` — the `/load` menu description became
  "load a supported Brain". Accurate.
- `tests/test_terminal_rendering_009i3a1.py` — the "... 16 more" count became
  "... 17 more" because `/strict` adds one command row. Accurate.

The baseline was 286 passing; 010A adds 24 durable tests.

Focused independent tests run by this review all passed except the deliberate
F1 reproduction: `test_bench_pids_010a` 5/5, `test_model_load_010a` 2/2,
`test_cli_loading_010a` 7/7, `test_qwen_loading_010a` 0.8B 5/5 and 27B 5/5,
12/12 independent lifecycle checks, the independent `/strict` suite, and 3/3
CLI sessions.

**One coverage gap:** no durable test exercises a failed *replacement* (a load
that fails during initialization while a model is already loaded). Adding that
test would have caught F1.

## 5. Scope compliance

Not done, per the assignment's explicit prohibitions:

- R002.C Step 3 was not begun.
- No numerical kernel was integrated.
- No automatic tuning was implemented.
- No HTTP or OpenAI-compatible endpoint was implemented.
- No Brainware was implemented.
- No new model architecture was implemented.
- The one-architecture-package-per-process restriction was **not** removed
  (verified still enforced, 40/40 refusals).
- No unrelated hardware research was conducted; the hardware benchmark campaign
  was not repeated.
- Git history was not rewritten; no reference, reflog or object was removed.
- No production fix was made. The only repository change outside this archive
  is the authorized narrow `AGENTS.md` policy addition.
- No Claude or Anthropic model or subagent was used. The reviewer model was
  MiniMax-M4 (`minimax/minimax-m4`), eligible under `AGENTS.md`.

## 6. Overall assessment

**B — Specific correction or additional validation required.**

The 010A unified loading and supported-model graduation are functionally sound
and independently reproducible: metadata-driven selection, accurate supported-
configuration classification, useful diagnostics, strong pre-flight preservation
of a loaded model, verified resource release including the zero-tensor
double-free fix, correct replacement state invalidation, deprecated-command
delegation, and byte-exact reproduction of the archived 27B evidence. Numerical
parity of the `/strict` selection was independently confirmed on complete logit
vectors. No material model-loading, resource-management or numerical-correctness
defect was found, so the assessment is not C.

It is not A because two engine-interface contract gaps (F1, F2) must be closed
before the engine words are used as an admission gate and error-reporting
surface by a standalone server, and because four documentation /
evidence-precision defects (F3–F6) require correction. All are specific,
bounded and none affect the ordinary public `/load` path that users exercise
today.

## 7. Recommended next steps

1. Fix F1 (`fb-close` state clearing + `brain-close throw`) and add a durable
   failed-replacement test. Smallest change, largest risk reduction.
2. Resolve the F2 contract (extend the two probes, or document the pre-flight
   as metadata-level).
3. Add the stable load-failure classification word.
4. Apply the F3–F10 documentation and hygiene corrections.
5. Then proceed to the standalone server assignment, which can be built on
   `fb-load` + the information words + one engine process per Brain, without
   touching the numerical kernels.
