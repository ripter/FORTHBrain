# 010A — Benchmark/capture subprocess ownership lifecycle

## Background

Recent assignments found abandoned Gforth benchmark processes, including a
previous `probe-c-persistent-state.fs` runaway that had accumulated
approximately 233 CPU-minutes (009I.5B report) and two leftover A/B
benchmark processes. The independent 009I.5B.R review recommended a small
durable improvement: benchmark and capture drivers should record the PIDs
they own under `build/tmp/<assignment-id>/pids/` and remove them on normal
exit, turning manual `ps | grep gforth` discovery into a deterministic
cleanup step.

## Implementation

New shared helper: `tools/bench-pids.py` (no daemon, no orchestration
framework).

- `OwnedProcessTracker(pid_dir, task)`:
  - `record_own()` — the driver records its own pid
    (`<pid>.json` under `build/tmp/<assignment-id>/pids/`) and removes it on
    exit via `atexit`;
  - `record_child(pid, task)` — records a subprocess it owns, installing
    SIGINT/SIGTERM/SIGHUP handlers that clean up and exit;
  - `cleanup_owned(kill=...)` — removes completed records; with `kill=True`
    terminates surviving owned processes **after verifying identity**;
  - `verify_none_running()` — the assignment-completion check.
- `run_recorded(cmd, ...)` — a ready-made driver wrapper: records both the
  driver and the child, and on normal completion, timeout or interruption
  cleans up the owned child and removes all completed records.
- `verify_no_owned(pid_dir)` — standalone completion check.

**Identity verification (never kill a PID you do not own):** each record
captures the process start time and command line at record time (retried
until stable — a freshly spawned process can be invisible to `ps` or in a
transient exec state). Cleanup requires the live pid's command line **and**
start time to match before terminating; a record whose pid now belongs to a
different process (PID reuse) is left untouched and reported as
`skipped_unrelated`.

## Integration

- The 010A capture/test drivers run their gforth subprocesses through
  `run_recorded`:
  `tests/test_qwen_loading_010a.py`, `tests/test_model_load_010a.py`,
  `tests/test_cli_loading_010a.py` — all record under
  `build/tmp/010a/pids/` and leave the directory empty afterwards.
- `AGENTS.md` documents the assignment-completion policy: verify no
  assignment-owned processes remain; never terminate non-matching
  processes; never touch unrelated user processes.
- Historical benchmark scripts (e.g. the 009I.5B archive runner) are not
  rewritten; the helper is the shared integration point for new and
  future drivers.

## Validation evidence

- `tests/test_bench_pids_010a.py` — 5 durable tests:
  1. driver records and removes its own pid;
  2. children are recorded and completed records removed after exit
     (living children keep their records);
  3. timeout kill terminates only identity-verified children and removes
     their records;
  4. PID-reuse safety: a record whose pid is now an unrelated process is
     never killed (`killed=0`, `skipped_unrelated=1`);
  5. `verify_no_owned` passes after cleanup and fails while a recorded
     process is live.
- `evidence/process-lifecycle-demo.json` — driver-level demonstration:
  a capture subprocess overstays its timeout; the tracker terminated it
  (identity verified), removed its record, `verify_no_owned` = true,
  0 stray processes and 0 records remain.
- After every full 010A test run: `build/tmp/010a/pids/` is empty and
  `ps` shows zero stray `gforth-fast` processes.

## Status relative to the 233 CPU-minute finding

With the completion check now part of the policy and the drivers recording
their children, a timed-out or interrupted 010A session leaves a
machine-readable ownership record instead of requiring manual
`ps | grep` discovery; abandoned processes are still only ever killed after
identity verification.
