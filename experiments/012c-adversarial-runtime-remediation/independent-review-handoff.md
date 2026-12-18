# Independent verification handoff

Use the public development branch. Historical `main`, the release branch, annotated alpha.1 tag and colon directory are controls. Model authorization: OpenAI `gpt-6.2-astra` performed 012C. No local advisor or subagent.

## Where to inspect

| Boundary | Production changes | Test / independent attention |
|---|---|---|
| Handled exceptions | `tools/server/api.fs`: `api-chat-guarded`, `api-chat-json`, `api-serve`; `tools/cli/cli.fs`: `cli-load-with` | `tests/stack-012c.fs`, `tests/cli-prompt-012c.fs`; confirm each drop is exclusively on the throw branch. The outer HTTP guards were source-confirmed; the +2 measurement is specifically the handled chat rejection. |
| Model open and publication | `forthbrain.fs`: `(fb-open)`, `fb-init-mapped`, `fb-init-generation`, open/swap wrappers; `src/model-load.fs`: `ml-strip-ws`, `ml-expand-path`, `ml-path-stat`; `src/architectures.fs`: `arch-source-abs` | `tests/callback-012c.fs`, `tests/model-lifecycle-010a1.fs` and admission fixtures. Distinguish scratch inspection (preserve incumbent) from failed swap (unload). Progress throws are tested at 0…4, metadata and both tensor loops. Cleanup-error suppression prioritizes original diagnostics; an OS-level failure to free/unmap was not injected. |
| Allocation | `src/sampler.fs`: `sampler-allocate`, `sampler-ensure-cap`; `tools/server/api.fs`: request ownership in `api-chat-impl` / `api-chat-guarded`; `tools/cli/cli.fs`: `cli-copy-tokenized`, `cli-tokenize-message`, `(cli-generate-turn)` | `tests/allocation-012c.fs` and `tests/cli-prompt-012c.fs`. Exact pointers and capacities, not process RSS, are the evidence. The HTTP ownership slots assume the existing single controller. No global memory exhaustion. |
| Seed | `tools/server/json.fs`: `decimal-cell?`, `jp-parse-number`, `jn-int64`; `tools/server/api.fs`: snapshot/restore, sampling application, configuration and request parsing | `tests/seed-012c.fs`; `sampling-seed-contract.md`. Check wide decimal literals before narrowing, exact XT restoration, and that unseeded calls retain draws. Real-model transport equivalence/cancellation coverage is in `tests/test_server_streaming_010b2.py`. |
| Stop and IDs | `tools/server/api.fs`: `valid-stop-length?`, `cfg-set-stop`, `api-stop-parse`, `gq-scan-stops`, per-request cursor reset | `tests/stops-012c.fs`, `tests/test_server_streaming_fixtures_010b2.py`, `tests/test_server_reuse_010b3.py`. Compare both transport classes. Sampled IDs can include stop-producing tokens that are invisible to the client; a sampled final token need not have been committed by another forward. `/v1/models` advertises the exact request ID. |
| Historical metric | `bench/run-activation-research.py`: held-out report key and summary reader | `python3 experiments/012c-adversarial-runtime-remediation/probes/held_out_direction.py` rechecks the primary, opposite and identity arms from archived rows. |

Active documentation: `docs/sillytavern.md`, `docs/research-index.md`, `site/faq.html`. Test and capture helpers: `tests/load-catch.fs` and the `model-load-*`, `model-admission-*`, `model-lifecycle-*` Forth fixtures listed in the milestone diff.

## Reproduction

Run from the public repository root on the documented ARM64 Gforth 1.0.2 environment, with `FORTHBRAIN_GFORTH`, `FORTHBRAIN_SMOLLM2`, and `FORTHBRAIN_QWEN35_08B` set to the appropriate absolute local files. `TERM=xterm-256color`, `OPENBLAS_NUM_THREADS=1`; use a checkout-local libcc cache and `FORTHBRAIN_LIBDIR="$PWD/build"`. Build native with `sh bench/build-engine.sh`; the broad suite also needs pinned CPU capture tools, GGML libraries/headers and the C competitors (`docs/installation.md`, `sh bench/build-all.sh`). Several older tests additionally expect the SmolLM2 file under `build/models/` and choose their own build-local libcc caches.

```sh
A=experiments/012c-adversarial-runtime-remediation
sh "$A/probes/reproduce.sh" prepare
sh "$A/probes/reproduce.sh" before stack       # expected depth assertion
sh "$A/probes/reproduce.sh" after stack
sh "$A/probes/reproduce.sh" before stranded    # prints ready/mapped and retry diagnostic
sh "$A/probes/reproduce.sh" after stranded
# Repeat before/after for callback, seed and stops.
FB_SCRATCH_ONLY=1 sh "$A/probes/reproduce.sh" before allocation
# Isolate the prompt defect after RH-1/RH-2; an earlier stack assertion
# otherwise fires before both failure boundaries have been exercised.
FB_REPRO_REV=91669c4 sh "$A/probes/reproduce.sh" prepare
FB_REPRO_REV=91669c4 sh "$A/probes/reproduce.sh" before allocation
FB_REPRO_REV=c0e27c3 sh "$A/probes/reproduce.sh" prepare
FB_REPRO_REV=c0e27c3 sh "$A/probes/reproduce.sh" before cli-prompt
sh "$A/probes/reproduce.sh" after allocation
sh "$A/probes/reproduce.sh" after cli-prompt
python3 -m unittest -v tests.test_runtime_012c
python3 "$A/probes/compare.py"
python3 "$A/probes/integrity.py"
python3 "$A/probes/audit_closeout.py" > "$A/raw/follow-up-audit.json"
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

For a separate bounded 27B follow-up, verify host resources and configure `FORTHBRAIN_QWEN38_27B` before `python3 -m unittest discover -s tests -p 'test_batched_prefill_009i4d.py' -k qwen27b -v`. A skipped result is not validation. Do not infer large-model coverage from 0.8B or short-position coverage from allocation capacity. See `REPORT.md` for the assignment's broad-suite limitations and release blockers.

`raw/public-test-pins.json` lists every old/new history pin changed in the active regression drivers. Verify each against 011C's `history-equivalence-validation.json`. The archived 009I.5A custom-op fixture contains a machine-local path; its driver substitutes only the model pathname in a temporary copy at the same directory depth. The original kernel checks still execute. The 010A class-level guard applies the existing 27B prerequisite before its setup load. Review `raw/broad-first.log` alongside the final run to see why each change was necessary.

To reconcile method counts (including methods held out by class setup), run `python3 "$A/probes/test_results.py" "$A"/raw/broad-*.log`. `raw/parity.json` gives both SHA-256 hashes and the measured byte differences per phase. `raw/api-fresh-logits.json` uses an independent fresh-state comparison on the candidate rather than comparing the candidate with the starting commit.
