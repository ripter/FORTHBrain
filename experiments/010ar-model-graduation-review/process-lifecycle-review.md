# 010A.R — Benchmark process lifecycle review

Scope: review `tools/bench-pids.py` and its five durable regression tests
(`tests/test_bench_pids_010a.py`); verify that benchmark process cleanup is
limited to assignment-owned processes and that stale ownership records are
handled appropriately; confirm that unrelated processes are preserved. **No
broader process management subsystem was implemented or required.**

## 1. Design review of `tools/bench-pids.py`

| Property | Assessment |
|---|---|
| Ownership record location | `build/tmp/<assignment-id>/pids/<pid>.json` (gitignored), one record per pid. Correct per `AGENTS.md`. |
| Own-pid record | `record_own()` writes `<own-pid>.json` with `kind: "own"` and registers an `atexit` `remove_own`. |
| Child records | `record_child(pid, task)` captures an identity fingerprint, retrying until two consecutive identical reads (`_fingerprint_live`) so a freshly spawned process is not recorded with a transient `sh -c`/`(bash)` command line. |
| Identity facts | `ps -o start=,command=` — start time plus command line, which disambiguates PID reuse on macOS. |
| Termination authorization | `verify_identity` requires **both** the command line **and** the start time to match the record before anything is signalled. A live pid whose identity does not match is reported as `skipped_unrelated` and never touched. |
| Completed records | Removed. A pid that no longer exists, or that `ps` reports as `<defunct>`, counts as completed so records do not get stuck. |
| Unreadable records | Counted as `stale` and removed. |
| Kill escalation | `SIGTERM`, wait up to 5 s polling `ps`, then `SIGKILL`. `ProcessLookupError` / `PermissionError` are swallowed. |
| Signal handling | `SIGINT`/`SIGTERM`/`SIGHUP` handlers run `cleanup_owned()` then exit `128+sig`. |
| Driver wrapper | `run_recorded(...)` records the driver and the child, cleans up on normal completion, timeout and interruption, and removes the driver's own record in a `finally`. |
| Completion check | `verify_no_owned(pid_dir)` — a standalone check that no recorded process is alive under a matching identity. |

### Findings

- **F8 (minor, hygiene):** `record_child` installs its signal handlers twice.
  The second `if not self._installed:` block is unreachable because
  `_installed` is already `True`. Harmless but should be removed.
- **Deliberate conservative behavior (not a defect):** a record whose pid is
  live but whose identity does not match is **retained on disk** and
  `verify_no_owned` returns `True` for it. This is defensible — the record is
  evidence, and the occupant may be an unrelated user process — but it means a
  pid directory can be non-empty at completion while the completion check still
  passes. `AGENTS.md` requires "no live ownership records"; a reviewer should
  therefore also inspect the directory listing, which this review did (both
  `build/tmp/010ar/pids/` and `build/tmp/010a/pids/` are empty).

### Scope check

The helper is a small set of functions for existing runner scripts: no daemon,
no orchestration framework, no supervisor, no process-group management. It does
not scan for `gforth` processes, does not kill by name and does not touch
processes it did not record. This matches the assignment boundary.

## 2. Durable regression tests

`tests/test_bench_pids_010a.py` — five tests, all passing in this review:

| Test | Property | Result |
|---|---|---|
| `test_driver_records_and_removes_own_pid` | driver record written and removed; `verify_no_owned` passes | pass |
| `test_child_recorded_and_cleaned_after_exit` | a living child's record is retained; a completed child's record is removed | pass |
| `test_timeout_kill_with_identity_verification` | a runaway child is terminated (`killed=1`) and its record removed | pass |
| `test_pid_reuse_never_kills_unrelated_process` | a record whose pid is now an unrelated live process is never killed (`killed=0`, `skipped_unrelated=1`), the victim survives, the record is retained | pass |
| `test_assignment_completion_check` | `verify_no_owned` passes after cleanup and fails while a recorded process is live | pass |

The tests simulate benchmark subprocesses with `sleep`/`sh` so the broad
regression stays fast and needs no model. `reap()` waits on the `Popen` so
children cannot linger as zombies, which is what makes the `<defunct>`
handling in `verify_identity` deterministic.

## 3. Independent checks added by this review

`build/tmp/010ar/scripts/run_lifecycle_010ar.py` — 12 checks against
`build/tmp/010ar/pids/`, independent of the repository's own suite:

| Check | Result |
|---|---|
| record written for a non-existent pid | pass |
| completed/dead record removed | pass (`removed=1`) |
| no kill attempted for a dead pid | pass (`killed=0`) |
| unrelated live process survived cleanup | pass |
| cleanup reported it as unrelated and killed nothing | pass (`killed=0`, `skipped_unrelated=1`) |
| unverified record preserved (not deleted) | pass |
| `verify_no_owned` passes for an unverified stale record | pass |
| `verify_no_owned` fails while an owned process is live | pass |
| owned process terminated after cleanup | pass |
| exactly one identity-verified kill | pass (`killed=1`) |
| `verify_no_owned` passes after cleanup | pass |
| pid directory empty at end | pass |

**12/12 passed.** The two properties the assignment calls out — cleanup limited
to assignment-owned processes, and appropriate handling of stale ownership
records — are both confirmed: a stale record for a dead pid is removed without
any kill attempt, and a stale record whose pid is now occupied by an unrelated
process is retained and its occupant is never signalled.

## 4. Integration and completion state

- The 010A capture/test drivers run their gforth subprocesses through
  `run_recorded` (`tests/test_model_load_010a.py`,
  `tests/test_qwen_loading_010a.py`, `tests/test_cli_loading_010a.py`), and
  this review's own drivers do the same (`run_indep_a.py`,
  `run_cli_010ar.py`).
- `AGENTS.md` documents the assignment-completion policy added by 010A
  (verify no assignment-owned processes remain; identity verified before
  termination; never touch unrelated user processes).
- Historical benchmark scripts are not rewritten; the helper is the shared
  integration point for new drivers. This review did not rewrite any.
- At completion of this review: `build/tmp/010ar/pids/` is empty,
  `build/tmp/010a/pids/` is empty, and `ps` shows zero stray `gforth`
  processes.

## 5. Relationship to the historical 233 CPU-minute finding

The helper converts manual `ps | grep gforth` discovery into a deterministic,
machine-readable ownership record and a completion check. It does not prevent a
runaway process; it makes an abandoned one attributable and safely terminable.
That is the correct scope for a small shared helper, and the 009I.5B.R
recommendation is satisfied. No broader subsystem is warranted.
