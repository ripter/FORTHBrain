# R003.D.3 — Incremental Metal State Reuse

Assignment: R003.D.3  
Branch: `feature/metal-incremental-state`  
Starting commit (`main`): `eb108f4ac023bea351b5b380c59c8902124ecde9`  
Model: `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (24 layers, 320 tensors, 93 Q8_0 projections/token, vocab 248,320)  
Status: COMPLETE — VALIDATED

## Summary

R003.D.3 enables safe **incremental conversation-state reuse** in FORTHBrain's
experimental hybrid Metal backend (`TIER-METAL-FUSED2-EXP`, qualified `B = 1..16`,
default kernel `b1`) directly through the established CPU persistent-state
architecture (`src/generate-cached.fs`, `src/qwen35-model.fs`, `src/qwen35-block.fs`,
`src/qwen35-recurrent.fs`). No parallel Metal conversation-state subsystem was added.

On a representative five-turn fictional character-card conversation (2,475 logical
prompt tokens, 1,939 reused = **78.34%**, 536 newly evaluated; 3 rotated sequential
repetitions, `qwen38-27b --thinking off --preserve on`), enabling incremental reuse
on `metal-b16` yields:

- **Cumulative 5-turn prefill:** `29,088.4 ms` → **`6,312.2 ms`** (**4.61× faster**)
- **Turn-5 TTFT (engine / client TTFC):** `7,108.9 / 7,110.4 ms` → **`455.9 / 457.3 ms`** (**15.59× / 15.55× faster**)
- **Total 5-turn wall time (engine / client):** `31,983.4 / 31,990.2 ms` → **`9,103.8 / 9,110.5 ms`** (**3.51× faster**)
- **GPU projections & command buffers (5 turns):** `21,576 → 10,230` projections and
  `15,776 → 7,480` command buffers / sync waits (**-52.59%**)
- **Committed decode throughput (unchanged by reuse):** ~`25.0–27.4 tok/s` both off and on
- **Numerical acceptance:** **byte-identical complete logits (`max_abs_diff = 0.0`,
  0/248,320 mismatches)** across every tested incremental, partial/exact-batch,
  pending-token, edit, recovery, and transition case.

## State Compatibility Contract

Full contract: [`STATE-CONTRACT.md`](STATE-CONTRACT.md).
Numerical contract: [`NUMERICAL-CONTRACT.md`](NUMERICAL-CONTRACT.md).

Reuse was previously disabled unconditionally in `forthbrain.fs` (`fb-apply-backend`,
`fb-set-state-reuse`) and `tools/server/api.fs` (`api-apply-exec-config`). R003.D.3
adds five hardware-agnostic `Defer` hooks in `src/batch-config.fs`
(`op-backend-state-ok?`, `op-backend-exec-id`, `op-backend-reuse-ok?`,
`op-backend-req-begin`, `op-backend-req-end`) and `op-backend-hooks-reset`:

- `q35-sig` (+1 cell), `q35r-sig` (+1 cell), and `q35m-sig` (+1 scalar, +6 token/target
  pairs) capture `op-backend-exec-id` (hashing readiness, active flag, `grouped`/`sync`,
  `b1`/`b4`, device, and pipeline handles) plus all grouping and backend-compatibility
  hooks while keeping all F-1 protections intact.
- `q35-kv-valid?`, `q35r-valid?`, and `q35m-valid?` require `op-backend-state-ok?`
  (`mt-state-quiescent?`: zero open/committed/live command groups, matching `brain-gen-id`).
- `cgen-check-reuse` checks `op-backend-reuse-ok?` (`mt-reuse-qualified?`: quiescent,
  `qwen35-0.8b`, `b1`, `TIER-METAL-FUSED2-EXP`, `q35m-ops-batch-compatible?`), returning
  `CGEN-REPLAY-BACKEND-UNQUALIFIED` (`"backend-unqualified"`) when unqualified.
  `q35m-ops-batch-compatible?` is never called inside `q35m-sig-matches?`, preserving
  F-1's gate-diagnostic invariance.
- `q35m-reset` and `q35m-invalidate` invoke `op-proj-group-abort`, ensuring no incomplete
  GPU command group survives invalidation, rollback, cancellation, or reset.
- Mutable conversation/KV/recurrent/conv state remains on CPU and strictly separate
  from immutable model weights and persistent GPU weight buffers.

### Serialization Policy

Default model serialization is unchanged. The native `qwen35-0.8b` GGUF template
strips `<think>\n\n</think>\n\n` from historical assistant turns on Turn 2+, so
FORTHBrain correctly reports `prefix-mismatch` and replays (while identical
`max_tokens=1` repeats reuse 100%). Prefix-preserving multi-turn reuse is available
via `--chat-serializer qwen38-27b --thinking off --preserve on` (server) or
`METAL_CHAT_SERIALIZER=qwen38-27b FORTHBRAIN_THINKING=off FORTHBRAIN_PRESERVE=on` (CLI).

## Numerical Equivalence & State Transition Matrix

Evidence: [`evidence/numerical-validation.json`](evidence/numerical-validation.json),
[`evidence/transition-matrix.json`](evidence/transition-matrix.json),
`evidence/numerical-*.log` (`forth/reuse-probe.fs`, `tools/verify_numerical.py`).

- **29/29 incremental-vs-fresh cases PASS (`max_abs_diff = 0.0`, 0 mismatches,
  0 nonfinite, `993,280` bytes/case)** against both independently launched fresh Metal
  and fresh native R002 CPU:
  - Identical repeats: `repeat_same_m1` (`reused=17/17, new=0, req_proj=0, req_cmds=0`),
    `repeat_same_m4` (`reused=17/17, new=0`), `repeat_after_m4` (`prefix-mismatch`).
  - Batch sizes & partial/exact tails: `exact16_plus17_b16` (`eff_b=16`), `partial19_b1`
    (`eff_b=1`), `partial6_b2` (`eff_b=2`), `partial11_b4` (`eff_b=4`), `exact16_b8`
    (`eff_b=8`), `fallback_b32` (`eff_b=1, batch-over-max`), `exact_b16_t2`
    (`reused=16, new=16, req_proj=93, req_cmds=68`).
  - Growing 5-turn chat (`conv_t1..t5`), sampling-change reuse (`samp_change_reuse`:
    `reused=157/157, req_proj=0, req_cmds=0`), seeded generation (`seeded_t2`),
    committed decode boundary (`decode_boundary_t1`), pending-token continuation
    (`pending_continue`), `edit_user`, `edit_asst_continue`, `shortened_hist`,
    `mid_system_splice`, alternating conversations (`alt_conv_b`, `alt_conv_a2`),
    `overflow_recovery` (`reused=20/28, new=8`), `len_bound_t2`, and `stop_hook_t2`.
- **17/17 state-transition & invalidation cases PASS (`exact=True` vs fresh refs):**
  - `grouped ↔ sync` → `state-invalidated`.
  - `b1 → b4` → `state-invalidated`; `b4 → b4` → `backend-unqualified`; `b4 → b1` → `state-invalidated`.
  - `metal ↔ native` and `metal ↔ portable` → `state-invalidated`
    (`portable_to_metal_vs_metal_seed`: `max_abs_diff = 0.0`, byte-identical;
    `portable` binary64 vs `metal` binary32 diff `max_abs=0.126393, max_rel=0.124109`,
    confirming cross-tier reuse must invalidate).
  - Cleared profile, custom `op-matvec-q8_0`, `batch-capable=0`, and `TIER-EXPERIMENTAL`
    → `state-invalidated` on transition, `backend-unqualified` on repeat (never silently reused).

## Failure & Cancellation Safety

Evidence: [`evidence/failure-cancel-validation.json`](evidence/failure-cancel-validation.json),
`evidence/test-failure-*.log` (`forth/failure-cancel-test.fs`, `tools/run_failure_tests.py`).

- **15/15 PASS** with zero leaked groups (`live_groups == 0`), zero leaked buffers
  (`live_buffers == 0` after close), balanced `depth`/`fdepth`, and byte-identical recovery:
  - Mid-batch CPU exceptions after async GPU commit in **both** `q35r-block-batch` and
    `q35-block-batch` at pos=17.
  - Batch failure #1 and mid-prefill chunk-2 interruption (`new=20, B=8`).
  - `fb-close` with a live pending committed GPU group (drained before freeing buffers).
  - Backend switches (`metal → native → portable → metal`), model reload (new `brain-gen-id`),
    and clean cross-architecture load refusal.
  - All 7 GPU fault phases (`dispatch`, `group_command`, `group_encoder`, `group_encode`,
    `group_commit`, `group_wait`, `group_gpu_error`) injected strictly during incremental Turn 2.
  - Group bridge normal + all 6 group fault phases.
- **Server cancellation:** both pre-generation disconnect and mid-stream decode disconnect
  validated (`state-invalidated` full replay matching pre-cancel greedy output).

## Server & CLI Multi-Turn Validation

Evidence: [`evidence/server-validation.json`](evidence/server-validation.json),
`evidence/server-*.log`, `evidence/test-cli-*.log` (`tools/run_server_test.py`).

- **Native `qwen35-0.8b` server:** `/health` reports `state_reuse: true`; repeat
  `max_tokens=1` reuses `17/17` (`gpu_projections=0, gpu_cmd_buffers=0`); Turn 2 reports
  `prefix-mismatch`.
- **Prefix-preserving server (`--chat-serializer qwen38-27b --thinking off --preserve on`):**
  batched prefill (`batch_effective=16`), multi-turn SSE reuse (`reused=39/60`),
  sampling-only change reuse (`new=0, gpu_projections=0`), stop strings, SillyTavern
  Continue after edited assistant (`prefix-mismatch`), unrelated conversation isolation,
  pre-gen and mid-stream cancel recovery, and per-request `[stats]` / `x_fb` fields
  (prompt, reused, new, effective batch, replay reason, per-request GPU projections,
  command buffers, prefill, TTFT, committed decode throughput, total time).
- **CLI (`make metal-chat`):** verified native default and prefix-preserving configs
  with `/reuse on` and `/reuse off`.

## Five-Turn Conversation Performance Comparison

Raw logs & JSON: `evidence/bench-*.{log,json}`, `evidence/bench-manifest.json`.  
Independent recalculation: [`tools/recalc_summary.py`](tools/recalc_summary.py) →
[`evidence/performance-summary.json`](evidence/performance-summary.json).  
Host snapshots: `evidence/host-resources-{before,after}-bench.txt` (owner-operated
processes untouched; 0 owned PIDs remaining).

Workload: ~396-token fictional character card (`tools/card_prompt.json`), 5 growing
turns + Turn 6 edited-history Continue + Turn 7 unrelated chat; `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`,
`--context 2048`, `--chat-serializer qwen38-27b --thinking off --preserve on`, greedy,
`max_tokens=16`, warm-up request excluded, 3 rotated sequential repetitions.
Peak RSS is macOS `/usr/bin/time -l` **whole-process maximum resident set size**
(captured cleanly by sending `SIGTERM` to the child `gforth-fast` server).
**All 9/9 runs produced identical output text on every turn (`all_outputs_identical = true`).**

| Metric (3-rep median, Turns 1–5) | `native-r002-reuse-on` (CPU B=8) | `metal-b16-reuse-off` | `metal-b16-reuse-on` | Metal on vs off |
|---|---:|---:|---:|---:|
| Logical prompt tokens | 2,475 | 2,475 | 2,475 | — |
| Reused tokens | 1,939 (78.34%) | 0 (0.00%) | 1,939 (78.34%) | — |
| Newly evaluated tokens | 536 | 2,475 | 536 | **-78.34%** |
| Cumulative prefill ms | 4,571.2 | 29,088.4 | **6,312.2** | **4.61× faster** |
| Engine total ms (5 turns) | 6,505.5 | 31,983.4 | **9,103.8** | **3.51× faster** |
| Client wall ms (5 turns) | 6,512.6 | 31,990.2 | **9,110.5** | **3.51× faster** |
| Turn-5 engine TTFT / client TTFC ms | 298.1 / 299.5 | 7,108.9 / 7,110.4 | **455.9 / 457.3** | **15.59× / 15.55×** |
| Committed decode tok/s (Turns 1–5 range) | 37.7–39.5 | 25.6–27.4 | 25.0–26.8 | unchanged (expected) |
| GPU projections (5 turns) | 0 | 21,576 | **10,230** | **-52.59%** |
| GPU cmd buffers / sync waits (5 turns) | 0 | 15,776 | **7,480** | **-52.59%** |
| Whole-process peak RSS (MiB) | 1,204.7 | 1,575.6 | 1,576.0 | +0.4 MiB |

Per-turn median breakdown (`metal-b16-reuse-on` vs `metal-b16-reuse-off`):

| Turn | Prompt | Reused (on) | New (on) | Off TTFT ms | On TTFT ms | Speedup | On GPU proj | On cmds | On replay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 396 | 0 | 396 | 4,203.4 | 4,633.9 | 0.91× | 3,720 | 2,720 | `prefix-mismatch` |
| 2 | 440 | 411 | 29 | 5,249.9 | **368.5** | **14.25×** | 1,581 | 1,156 | `none` |
| 3 | 494 | 455 | 39 | 5,756.7 | **507.0** | **11.35×** | 1,674 | 1,224 | `none` |
| 4 | 549 | 509 | 40 | 6,508.2 | **551.1** | **11.81×** | 1,674 | 1,224 | `none` |
| 5 | 596 | 564 | 32 | 7,108.9 | **455.9** | **15.59×** | 1,581 | 1,156 | `none` |
| 6 (edit+Continue) | 467 | 0 | 467 | 4,966.1 | 5,268.3 | 0.94× | 4,185 | 3,060 | `prefix-mismatch` |
| 7 (unrelated) | 47 | 0 | 47 | 542.7 | 553.0 | 0.98× | 558 | 408 | `prefix-mismatch` |

*Note:* Host swap was heavily occupied prior to benchmarking (`33.8 / 34.8 GiB` used,
with ~40 GiB free physical pages); relative timings across the rotated sequential runs
reflect those conditions. Prefix reuse eliminates repeated prefill work and does **not**
accelerate individual decode steps (~25–27 tok/s vs CPU ~38–39 tok/s under this load).

## Focused Regressions & Archive Integrity

- **Focused suite (`tools/run_focused_tests.py`):** **11/11 suites PASS**
  ([`evidence/focused-tests.json`](evidence/focused-tests.json)):
  - Forth: `tests/contract-signature-009i5a5.fs`, `tests/kernel-contract-009i5a3.fs`,
    `forth/batch-contract-test.fs`, CPU-only `native` and `portable` startup without
    `libforthbrain_metal.dylib`.
  - Python `unittest` (**38/38 tests PASS**): `test_009i5a_acceptance` (9),
    `test_incremental_conversation_009i4c` (5), `test_server_reuse_010b3` (7),
    `test_server_compat_010c1` (4), `test_qwen_generation_009g3` (10), `test_cli_010a1` (3).
- **Archive integrity ([`evidence/archive-integrity.json`](evidence/archive-integrity.json)):**
  **3,206/3,206 historical archive files unchanged** vs `eb108f4ac023bea351b5b380c59c8902124ecde9`.

## Reproduce

```bash
cd ~/dev/FORTHBrain-public
make metal-build
make metal-chat                                          # native serializer, reuse on
make metal-chat METAL_REUSE=off                          # reuse off comparison
make metal-chat METAL_CHAT_SERIALIZER=qwen38-27b FORTHBRAIN_THINKING=off FORTHBRAIN_PRESERVE=on
make -C experiments/r003d3-metal-incremental-state batch-contract-test
make -C experiments/r003d3-metal-incremental-state group-bridge-test
python3 experiments/r003d3-metal-incremental-state/tools/verify_numerical.py
python3 experiments/r003d3-metal-incremental-state/tools/run_failure_tests.py
python3 experiments/r003d3-metal-incremental-state/tools/run_server_test.py
python3 experiments/r003d3-metal-incremental-state/tools/run_conv_benchmark.py
python3 experiments/r003d3-metal-incremental-state/tools/recalc_summary.py
python3 experiments/r003d3-metal-incremental-state/tools/run_focused_tests.py
python3 experiments/r003d3-metal-incremental-state/tools/check_archive_integrity.py
```

## Remaining Limitations

- Qwen3.5-0.8B only; Q8_0 projections only (`b1` default kernel; `b4` diagnostic-only,
  not qualified for incremental reuse).
- Single-token decode remains ~25–27 tok/s (68 blocking waits/token under load) vs
  native CPU ~38–39 tok/s; moving RMSNorm/residual/SwiGLU or F16 projections onto GPU
  is the next lever.
- Native `qwen35-0.8b` serializer strips `<think>` blocks from historical assistant
  turns, so multi-turn reuse requires the explicit prefix-preserving serializer config.
- Persistent GPU weight buffers add ~371 MiB whole-process peak RSS vs native CPU.
- Qualified prefill batch ceiling remains `B = 16`.
