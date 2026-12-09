# 010C.2.R — Regression Evidence Review

Review of the archived regression evidence for 010C.1 and 010C.2 at commit
`9034adb6d423b924353e60c30b7811d1bd31f496`, plus the targeted independent tests
run during this assignment.

## 1. Archived results reviewed

| run | source | discovered | executed | passed | failed | errored | skipped |
|---|---|---|---|---|---|---|---|
| 010C.1 focused | `experiments/010c1-conversation-compatibility/focused-regression-results.json` | 73 | 73 | **73** | 0 | 0 | 0 |
| 010C.2 focused | `experiments/010c2-dynamic-context-capacity/focused-regression-results.json` | 39 | 39 | **39** | 0 | 0 | 0 |
| 010C.2 broad (final) | `experiments/010c2-dynamic-context-capacity/broad-regression-results.json` | 354 | 354 | **354** | 0 | 0 | 0 |
| 010C.2 broad (initial, preserved) | same file, `preserved_initial_failed_run` | 354 | 354 | 338 | **16** | 0 | 0 |

* 010C.1 focused: 73/73 across 15 modules — 27/27 pre-existing 010B server
  tests, 4/4 new `test_server_compat_010c1`, and 42/42 engine
  serialization / usability / pool / incremental / batched / lifecycle tests.
* 010C.2 focused: 39/39 — 5/5 in `test_dynamic_context_010c2` plus 34/34 across
  7 focused modules (`test_text_generation`, `test_model_lifecycle_010a1`,
  `test_model_load_010a`, `test_kv_cache`, `test_qwen_full_attention_009e`,
  `test_server_compat_010c1`, `test_cli_010a1`).
* Broad final: `354/354`, `0` failed, `0` errored, `0` skipped,
  `2481.606 s`, summary `OK`. The archived accounting is internally
  consistent: `baseline_before_010c = 345`, `baseline_after_010c1 = 349`,
  `new_tests_010c2 = 5`, `expected_total = 354`, and
  `parsed_single_line_total = 303` (the difference being multi-line
  subTest-style output).

## 2. The initial failed broad run and its documented corrections

The preserved initial run (`TERM=dumb`, `2872.358 s`) failed 16 of 354. The
archived attribution is:

* **15 failures** — interactive PTY/VT100 tests, caused by the *outer*
  `TERM=dumb` overriding the harness's `setdefault('TERM', 'xterm-256color')`.
  This is a terminal-environment artifact of how the run was invoked, not a
  product regression.
* **1 genuine regression** — `test_conversation_usability_009i4d1.test_04`,
  which parses the `cli-context` field order. 010C.2 inserted
  `max_supported=` / `model_metadata=` **before** `turns=`, breaking the
  expected field order.

The field-order correction is confirmed in the actual diff
(`0c790c0 → 9034adb`, `tools/cli/cli.fs`):

```diff
     ." context_used=" fb-context-used . ."  capacity=" fb-context-capacity .
-    ."  max_supported=" fb-max-context . ."  model_metadata=" fb-model-context .
     ."  turns=" chat-turns . ."  max_tokens=" cli-max-tokens @ .
     ."  cache_valid=" fb-cache-valid? if 1 else 0 then .
     ."  state_reuse=" fb-state-reuse? if 1 else 0 then .
-    ."  batch_size=" fb-batch-size . cr
+    ."  batch_size=" fb-batch-size .
+    ."  max_supported=" fb-max-context . ."  model_metadata=" fb-model-context . cr
```

Both corrections are documented, the initial failed run is preserved rather
than discarded, and the final clean run used `TERM=xterm-256color`. This
review found no discrepancy between the archived account and the code.

## 3. Targeted independent tests run during this assignment

The full broad regression was **not** repeated (no material discrepancy
required it). Instead the following targeted checks were run independently.

### 3.1 New independent probes (all PASS)

| probe | scope | result |
|---|---|---|
| `evidence/dirty-slot-probe.fs` | 7 groups, KV lifecycle / dirty-slot / reset / recovery / capacity / replacement / shorter-after-longer | **PASS** (all groups) |
| `evidence/dynamic-buffer-probe.fs` | 7 groups, >16 KiB buffers, growth/reuse, rejection, unload/replacement, chat, engine text paths | **PASS** (all groups) |
| `evidence/context-contract-smol.fs` + `context-contract-qwen.fs` | 5 groups, ceilings, rejection accuracy, cgen/q35m preservation, allocation arithmetic | **PASS** (all groups) |
| `evidence/serialization-probe.fs` | baseline-vs-HEAD byte-identity + interspersed ordering | **PASS** |
| `evidence/server-compat-repro.py` | live server editing/Continue/Author's Note/overflow/recovery/shutdown/privacy | **PASS** |
| `evidence/long-position-27b.fs` | bounded real Qwen3.8-27B long-position validation | see `long-position-validation.json` |

### 3.2 Existing repository tests re-run at HEAD

Run with `TERM=xterm-256color`, `FORTHBRAIN_LIBDIR=build`,
`XDG_CACHE_HOME=build/gforth-cache-010b`, `OPENBLAS_NUM_THREADS=1`.

| test | result | duration |
|---|---|---|
| `tests/chat-compat-010c1.fs` | **PASS** (`COMPAT_010C1_DONE`) | 0.02 s |
| `tests/dynamic-context-010c2.fs` | **PASS** (`DYN_CONTEXT_010C2_DONE`) | 0.93 s |
| `tests.test_server_compat_010c1` | **4/4 OK** | 67.30 s |
| `tests.test_dynamic_context_010c2` | **5/5 OK** | 996.05 s |

Notable outputs:

* `tests/chat-compat-010c1.fs` emits its six expected serializer cases
  (`q27-interspersed`, `q27-continue`, `q27-greeting-continue`,
  `q27-dev-interspersed`, `q08-continue`) and still asserts the two
  model-specific rejections `Q08_NO_USER_CONTINUE_REJECT=1` and
  `Q08_MULTI_SYS_REJECT=1`.
* `tests/dynamic-context-010c2.fs` reports
  `Q35_RESET_BYTES_12=295008 Q35_KV_MEM_4096=100712448` — the 12-slot dirty
  reset clears 0.29 % of the 4096-capacity KV allocation, matching the
  dirty-slot design.
* `tests.test_server_compat_010c1` includes
  `test_04_complete_logit_equivalence_08b`, confirming complete-logit
  equivalence through the server path.

The full broad regression was **not** repeated; no material discrepancy
required it.

## 4. Observations

1. The 010C.2 focused module list does not include
   `test_conversation_usability_009i4d1`, which is the module that actually
   caught the CLI field-order regression. That module was only exercised by the
   broad run. This is a coverage gap in the *focused* selection, not a defect:
   the broad run did catch it and it was fixed before the final clean run.
2. `experiments/010c2-dynamic-context-capacity/context-restriction-inventory.md`
   item 3 describes a `cgen-max-allowed = min(CGEN-MAX-CONTEXT, arch-max-context)`
   word. The implemented `cgen-check-max-seq` consults `arch-max-context`
   directly (which already embeds the 32768 architecture ceiling for Qwen and
   4096 for SmolLM2), so the effective behavior matches the description even
   though the named word does not exist. Documentation-only divergence.
3. The engine enforces **one architecture per process**
   (`src/model-load.fs`: `"arch: one architecture per process; restart to load a
   different Brain"`). Any test or tool that needs to compare two architectures
   must use two processes. This is pre-existing and was confirmed while
   splitting the context-contract probe.

## 5. Conclusion

The archived regression evidence is internally consistent, matches the code,
and the two documented corrections (terminal environment, CLI field order) are
both verified in the diff. The final broad result of 354/354 with zero
failures, errors or skips is credible. Targeted independent probes covering the
same subsystems all pass.
