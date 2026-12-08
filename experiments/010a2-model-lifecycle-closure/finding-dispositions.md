# 010A.2 — Disposition of the 010A.R findings F1–F10

Each finding is taken verbatim from the independent 010A.R review
(`experiments/010ar-model-graduation-review/REPORT.md` §3). The disposition
column states **this assignment's independent verdict** on the 010A.1
correction, not 010A.1's own claim.

Legend: **closed** = independently reproduced as corrected;
**closed (reviewed)** = correction confirmed by implementation review plus
archived evidence and focused tests, without a new reproduction run;
**open** = not closed.

| # | Finding (abridged) | 010A.1 disposition | 010A.2 verdict | Independent basis |
|---|---|---|---|---|
| F1 | Engine information surface inconsistent and partly unsafe after a failed in-process replacement: stale identity strings while unloaded, `fb-support-class$` aborts ("Invalid memory address"), `brain-close nip throw` corrupts the reported error code | fixed | **closed** | The previous review's own probe (`tools/indep-a-010a2.fs`, byte-identical to `build/tmp/010ar/scripts/indep-a-010ar.fs`, SHA-256 `a7ec5d30…`) now runs to `INDEP_A_010AR_OK`; its T7 reports `class=none bytes=0 config=[] arch=[] name=[] quant=[] params=0 limlen=0` and the recovery load succeeds, where the 010A.R run aborted. A new independent probe (`tools/f1-closure-010a2.fs`) asserts all seven required properties: loaded indicators accurate (V1); unloaded surface consistent and safe including the previously aborting word (V0/V2/V3/V5); no previous model identity after unloading (V2/V3/V5); original diagnostic preserved and byte-identical through `fb-load` and `fb-open` (V2/V3); documented recoverable state (V2); subsequent valid load and generation with byte-identical logits (V4, SHA-256 `02dcfb90…`); normal unload surface byte-identical to the failed-replacement surface (V5). The corrected cleanup contract (`>r brain-close r> throw`, `>r cgen-free brain-close r> throw`) is reviewed and confirmed empirically. The reported Gforth compiled-string defect was independently reproduced (SIGSEGV, rc=139) and its mechanism established (`endcase` drops exactly one item; a compiled-string default branch leaves two). |
| F2 | `fb-load-check` does not validate tensor requirements for SmolLM2-135M and Qwen3.5-0.8B; a valid-metadata zero-tensor file passes pre-flight and fails mid-swap with a low-level engine message | fixed | **closed** | Independently generated fixtures (own GGUF writer, no import of `tests/gguf_synth.py`) and independent probes for both architectures. Rejected with symptom-naming detail lines: metadata-only, missing required tensor, incorrect tensor dimension, unsupported required format (plus incorrect tensor rank for SmolLM2). Positive controls pass: the synthetic complete layout and the real model, for both architectures. Every rejected replacement pre-flight preserves the loaded model — live GGUF state bit-identical, and post-rejection logits byte-identical to the baseline (`02dcfb90…`); a rejected replacement through `fb-load` (not only `fb-load-check`) also preserves it. The recovered 010A.R probe's T3/T4 now report `accepted=0 rejected=60` and `preflight=REJECTED` / `load=FAILED` with the admission diagnostic, against `accepted=60 rejected=0` and `ACCEPTED_ZERO_TENSOR_FILE` in the 010A.R run. |
| F3 | Archived 27B working-set figure mislabeled: 165,324,032 B is the capacity-64 value, not capacity 2048 (425,410,560 B) | documented | **closed (reviewed)** | Corrected in `README.md`, in the engine's user-visible 27B limitation string and in `experiments/010a1-model-lifecycle-completion/execution-diagnostics.md` §2, with both capacities and the separate 31,457,991,680-byte mmap'd weight file distinguished. The historical 010a archive is untouched. Not re-measured here (no new 27B load was required by scope). The new limitation string is 423 bytes against the 512-byte `ml-lim-buf`, so it is not truncated. |
| F4 | `/ops` cannot verify the pooled `/strict N` selection (contract token names identical for strict and incumbent pools) | fixed | **closed** | `q35m-ops-info` (`src/qwen35-model.fs`) now also reports `pool-q8-kernel`, `pool-f16-kernel` and `pool-bf16-kernel`. The durable test `tests/test_cli_010a1.py::test_pooled_strict_selection_reported_by_ops` passes in this assignment's focused run (asserts `pool-f16-kernel`, `pool-bf16-kernel`, `r002-f16-f2-pw-ldnp`, `r002-bf16-f2-pw-ldnp`). |
| F5 | Stale "experimental:" CLI notice on the graduated 27B | fixed | **closed** | `cli-perf-warning` (`tools/cli/cli.fs`) now prints `note: Qwen3.8-27B active; large model — …`. The durable test `tests/test_cli_010a1.py::test_27b_cli_notice_graduated` passes in this assignment's focused run (bounded 27B load at `/context 128`, asserts the absence of `experimental: Qwen3.8-27B`). |
| F6 | The durable 27B suite prints its batch evidence after the decode continuation (`eff=0 fb=zero-new-tokens`) | fixed | **closed (reviewed)** | `tests/qwen27b-load-010a.fs` now prints `eff=` / `fb=` immediately after the prefill and before `7 fb-continue`; the in-script assertions (`fb-last-effective-batch 1 >`, `ARCH-BATCH-FB-NONE`) remain at the prefill boundary. Archived transcript `experiments/010a1-model-lifecycle-completion/evidence/qwen27b-f6.out` shows `unified-load:  Hello eff=8  fb=none` and verifies against the archive manifest. The 27B suite was not rerun here (scope). |
| F7 | `evidence-manifest.txt` includes itself, so `shasum -c` can never verify clean | documented | **closed** | Historical manifests untouched. The 010A.1 archive's own manifest is non-self-referencing: `shasum -a 256 -c sha256.sum` in its `evidence/` directory verifies **9/9 OK** in this assignment. The documented command for the historical 010a manifest (self-entry excluded) verifies **22/22 OK, 0 non-OK** in this assignment. |
| F8 | Duplicated dead block in `tools/bench-pids.py::record_child` | fixed | **closed** | `record_child` now contains a single signal-installation block guarded by `self._installed`. `tests/test_bench_pids_010a.py` passes 5/5 in this assignment's focused run. |
| F9 | Documented 27B decode rate ("about 1 token/s") is conservative; measured 2.60 tok/s decode, 0.87 tok/s prefill | documented | **closed (reviewed)** | `README.md`, the engine limitation string and `execution-diagnostics.md` §3 now state the verified range (~2.6–3.6 tok/s decode at 10 workers / batch 8 / short prompts on the tested M3 Max) with prefill reported separately and the configuration identified, and explicitly disclaim a universal throughput claim. No new timing campaign was run here, per scope. |
| F10 | `/load` runs the pre-flight twice per request | fixed | **closed** | `(cli-load-with)` calls `fb-load-check` once and `cli-load` passes `['] fb-load-swap` as the opener, so the swap half does not re-run the pre-flight. `fb-load` keeps its full validation for direct (server) callers. The instrumentation `fb-load-check-count` proves one inspection per unified load: the independent F1 probe asserts `fb-load-check-count 1 =` after a `fb-load` (V1), and the durable suite asserts the explicit-check / swap counts (U5). |

## Residual observations (not defects)

- **Gforth numeric throw codes are unstable** across repeated caught failures in
  one process. Observed here: `-2081` via `fb-load` and `-2082` via `fb-open`
  for the identical failure, and `-2081 … -2086` across the F2 rejection
  classes. The diagnostics are accurate and byte-identical, and the process
  never aborts. `error$` is the contract.
- **Two latent instances of the `case`-default hazard shape remain**
  (`qchat-reasoning-instructions$` in `src/qwen-chat.fs`, `cli-help-group-name`
  in `tools/cli/cli.fs`). Both are unreachable by construction: every selector
  value the callers can produce has a matching `of` branch. Every other engine
  `case` word is safe by shape (see `lifecycle-verification.json`
  `residual_case_words_audit`).
- **`fb-model-quant$` and `fb-model-limitations$` are bounded buffers** (192 and
  512 bytes) that silently truncate. The recorded models fit; the lengthened
  27B limitation string is 423 bytes, leaving 89 bytes of headroom. A server
  must not assume these strings are complete for arbitrary models.
- **`fb-model-params` is 0 for all three recorded models** because
  `general.parameter_count` is absent; a server must treat 0 as "unknown".
- **`fb-model-context` (GGUF `context_length`) and `fb-context-capacity` (the
  engine's allocated capacity) differ**: the SmolLM2 surface shows 8192 vs 2048.
  A server must not conflate them.
- **No machine-readable load-failure class exists.** The stable contract is the
  diagnostic string. See `api-server-readiness.md` §3.
- The one-architecture-package-per-process restriction, the kv-cache include
  ordering constraint, the historical intermittent worker-slice mismatch and the
  wider-module native SIGILL limitation remain untouched, documented and
  unresolved.

## Not verified in this assignment (scope)

- The complete broad regression suite (318 discovered / executed / passed) was
  reviewed in `experiments/010a1-model-lifecycle-completion/regression-results.json`,
  not rerun.
- The 27B numerical reproduction suite (`tests/qwen27b-load-010a.fs`) was not
  rerun; the archived captures were verified unchanged instead
  (`archive-integrity.json`).
- No new performance benchmark campaign was run.
