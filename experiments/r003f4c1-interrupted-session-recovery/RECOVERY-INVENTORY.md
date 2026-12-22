# R003.F.4C.1 — Recovery Inventory

Assignment: recover and continue the interrupted R003.F.4C session
(GPU-resident Gated DeltaNet & Conv1D) on branch `feature/metal-deltanet-conv1d`.

Base (last confirmed completed main): `4d9b35414f345756af0f7fcc6c3ecc94815bf81b`

All recovery work happened inside `~/dev/FORTHBrain-public/`; no worktrees,
clones, or external directories were created. Temporary artifacts live under
`build/tmp/r003f4c1/` (gitignored).

---

## 1. What the interrupted session completed (committed)

| Commit | Time (2026-12-22) | Content | Provenance |
|---|---|---|---|
| `0608256` | 11:01:18 | `r003f4c(m1)`: linear-attention dependency inventory — `OPERATION-INVENTORY.md`, `evidence/operation-inventory.json`, `tools/build_op_inventory.py` | Interrupted session |
| `d6a0f8b` | 11:03:15 | `r003f4c(m2)`: per-context recurrent-state ownership + portable hooks — `forth/metal-exec-graph.fs` (1194 lines), `forth/metal.fs`, `metal/bridge.m`, `Makefile`, plus production hook plumbing in `src/batch-config.fs`, `src/qwen35-model.fs`, `src/qwen35-recurrent.fs` | Interrupted session |

`d6a0f8b`'s `metal-exec-graph.fs` does **not load** (undefined word
`gxq-params` in two recorders); the session had a fix for this in the working
tree that was never committed. All of this is preserved.

## 2. Uncommitted work recovered (checkpoint `8ddc414`)

Files present in the working tree at interruption (~11:06), all preserved
verbatim in the recovery checkpoint commit:

| File | Nature | State at recovery |
|---|---|---|
| `forth/metal-exec-graph.fs` (modified) | Fix `gxq-params` → `gx-params` (two recorders) | Correct fix; now committed |
| `forth/qualify-conv1d.fs` (new, 404 lines) | Milestone-3 unit qualification harness (sigmoid/gate/conv1d/commit_hist/L2) | WIP: never executed successfully; contained 3 harness defects (below) |
| `metal/r003f4c-kernels.metal` (new, 1414 lines) | Strict reference kernels: `ssm_sigmoid_f32_exact`, `ssm_gate_decay_f32_exact`, `ssm_decay_from_g_exact`, `ssm_conv1d_silu_f32_exact`, `ssm_conv1d_commit_hist`, `ssm_l2_norm_f32_exact`, `rmsnorm_head_f32_exact`, draft `ssm_delta_f32_exact`, plus 2-pass RMSNorm experiment (`rmsnorm_f32_2pass_fast/s3`, "Section 13") | Compiled (PIPELINES_OK); no numerical execution had occurred |
| `metal/r003f4c-tables.metal` (new) | Generated exact 80-digit Decimal hi+lo exp/ln tables | Reproducible |
| `metal/kernels.metal` (new, generated) | Merged shader = R4B kernels + tables + R4C kernels | Byte-identical on regeneration |
| `tools/gen_r003f4c_kernels.py` (new) | Deterministic shader generator | Reproduces the merged file byte-for-byte |
| `evidence/qualify-conv1d.log` (new, 14 bytes) | Raw stdout of the failed Metal validation run: `PIPELINES_OK\n\n` | Provenance-critical; see CONV1D-QUALIFICATION.md §2 |

Two files are **identical copies of R4B files** (verified with `cmp`):
`metal/bridge.m` (no C-side changes in 4C) and `forth/metal.fs` (header/
c-library-name only).

The R4C `forth/metal-exec-graph.fs` extends the R4B gx-ctx module (675 lines)
to the recovered 1194 lines: +9 arena slots, persistent Conv1D/DeltaNet state
fields and lifecycle words, linear-attention recorders, and the delta recorder.

**Unknown:** the precise content of the last edit to `qualify-conv1d.fs`
(mtime 11:06:41, six seconds after the failed log). No earlier revision of the
file survives; the preserved revision is whatever the session intended to run
next. This is documented rather than guessed at.

## 3. New implementation files (created by this recovery assignment)

| File | Purpose |
|---|---|
| `experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-delta.fs` | Milestone-4 independent DeltaNet recurrent-state qualification harness |
| `experiments/r003f4c1-interrupted-session-recovery/tools/run_conv1d_qualification.py` | Bounded, PID-tracked reproduction driver (pty capture, SIGTERM/SIGKILL backstop) |
| `experiments/r003f4c1-interrupted-session-recovery/tools/summarize_qual.py` | Raw log → structured JSON reconciliation |
| `experiments/r003f4c1-interrupted-session-recovery/tools/verify_archive_integrity.py` | Historical archive byte-for-byte verifier |
| `experiments/r003f4c1-interrupted-session-recovery/tools/run_r4b_focused_regressions_redirected.py` | R4B focused regression suite re-run with evidence redirected away from the R4B archive |

## 4. Modified existing source (by whom)

| File | Change | Author |
|---|---|---|
| `src/batch-config.fs` | +4 defers (`op-layer-linear-core`, `op-rec-state-reset/sync/invalidate`) with no-op defaults; reset list extended | Interrupted session (`d6a0f8b`) |
| `src/qwen35-model.fs` | Signature record widened 48→52 token/target pairs; 4 new `action-of` records; `op-rec-state-invalidate` on reset | Interrupted session (`d6a0f8b`) |
| `src/qwen35-recurrent.fs` | Hook call sites in single-token and batch paths; `op-rec-state-sync` before incumbent conv/delta; `op-rec-state-invalidate` on error paths; `op-rec-state-reset` in reset | Interrupted session (`d6a0f8b`) |
| `experiments/.../forth/metal-exec-graph.fs` | `gx-rec-download-to-cpu` argument-check repair (empty-stack `dup`) | This assignment (`eca5592`) |
| `experiments/.../forth/qualify-conv1d.fs` | Harness repairs (`u32-arr!`, NaN comparison, L2 epsilon, new sequential test) | This assignment (`eca5592`) |

All production hooks default to no-ops; no Metal backend registration was added,
so production numerics are unchanged (verified: R4B focused regressions 14/14).

## 5. Test and qualification code

- Recovered: `forth/qualify-conv1d.fs` (repaired and completed in `eca5592`).
- New: `forth/qualify-delta.fs` (Milestone 4).
- Re-run, unchanged: `tests/*` R4B suites via the redirected runner.

## 6. Generated build artifacts (gitignored, `build/`)

- `build/libforthbrain_metal.dylib` — rebuilt 11:04:51 from the 4C `bridge.m`
  (identical to 4B source); required by all qualification runs.
- `build/tmp/r003f4c/lib/libforthbrain_metal_r003f4c.dylib` — per-experiment copy.
- `build/tmp/r003f4c1/` — reproduction driver, logs, probes, incremental
  diagnostics (disposable; will be cleaned at closeout).

## 7. Raw evidence (promoted into archives)

- `experiments/r003f4c-metal-deltanet-conv1d/evidence/`:
  `qualify-conv1d.log` (recovered, 14 B), `qualify-conv1d-debug-r4.log`,
  `qualify-conv1d-debug-repeat-r5.log`, `qualify-conv1d-nodebug-r6.log`,
  `qualify-delta-debug-d2.log`, `qualify-delta-debug-repeat-d3.log`,
  `qualify-delta-nodebug-d4.log`.
- `experiments/r003f4c1-interrupted-session-recovery/evidence/`:
  `recovery-qualify-original-segv-repro.log` (byte-identical to the interrupted
  log; reproduced deterministically), `diag-pre-fix-mismatch-report.log`,
  `diag-pre-fix-owner-trace.log`, `probes/*.fs`, `conv1d-qualification.json`,
  `delta-qualification.json`, `r4b-focused-regressions.{json,log}`,
  `archive-integrity.json`, `sha256sums.txt`.

## 8. Incomplete documentation recovered or superseded

- The interrupted session produced no narrative report; only the M1 inventory
  and code. Its unfinished intents are inferred from the handoff document and
  code comments (e.g. the "Section 13" 2-pass RMSNorm investigation).
- This recovery archive supplies the missing documentation
  (REPORT.md, CONV1D-QUALIFICATION.md, DELTANET-FEASIBILITY.md,
  RECURRENT-STATE-DESIGN.md, REMAINING-WORK.md, R003F4C-HANDOFF.md).

## 9. Potentially unrelated owner files

None found. `git status` at recovery time showed only R003.F.4C experiment
files; no credentials, private configuration, model weights, or unrelated user
work was present or touched. The owner's GGUF library was only read (symlinked)
by build tooling; it was not moved or duplicated.
