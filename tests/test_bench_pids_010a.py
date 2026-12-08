#!/usr/bin/env python3
"""010A — benchmark/capture subprocess ownership lifecycle tests.

Verifies the shared helpers in tools/bench-pids.py:

  - drivers record their own pid under build/tmp/010a/pids/ and remove it
    on normal exit;
  - child processes are recorded, verified by identity, and terminated on
    timeout/interrupt, with records removed afterwards;
  - a record whose pid now belongs to an unrelated process (PID reuse) is
    never terminated;
  - ``verify_no_owned`` is the assignment-completion check and reports no
    live owned processes once cleanup has run.

The tests simulate benchmark subprocesses with ``sleep``/``sh`` processes so
the broad regression stays fast and needs no model.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_pids)
OwnedProcessTracker = bench_pids.OwnedProcessTracker
verify_no_owned = bench_pids.verify_no_owned

ASSIGN = "010a"
PID_DIR = ROOT / "build/tmp" / ASSIGN / "pids"


_spawned: list[subprocess.Popen] = []


def spawn_sleep(seconds: float) -> int:
    proc = subprocess.Popen(["sh", "-c", f"sleep {seconds}"])
    _spawned.append(proc)
    return proc.pid


def reap(pid: int) -> None:
    """Wait on the Popen for `pid`, reaping the process (killing and
    waiting if needed) so it cannot linger as a zombie."""
    for proc in list(_spawned):
        if proc.pid != pid:
            continue
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        _spawned.remove(proc)
        return
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    subprocess.run(["kill", str(pid)], capture_output=True, timeout=5)


def _reap_spawned() -> None:
    for proc in _spawned:
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:  # pragma: no cover
            proc.kill()
            proc.wait()
    _spawned.clear()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class TestOwnedProcessTracker010A(unittest.TestCase):
    def setUp(self):
        self.dir = PID_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        for p in self.dir.glob("*.json"):
            p.unlink()

    def test_driver_records_and_removes_own_pid(self):
        tracker = OwnedProcessTracker(self.dir, task="t-own")
        me = tracker.record_own()
        rec = self.dir / f"{me}.json"
        self.assertTrue(rec.exists(), "driver pid record missing")
        data = json.loads(rec.read_text())
        self.assertEqual(data["pid"], me)
        self.assertEqual(data["kind"], "own")
        tracker.remove_own()
        self.assertFalse(rec.exists(), "driver pid record not removed")
        self.assertTrue(verify_no_owned(self.dir))

    def test_child_recorded_and_cleaned_after_exit(self):
        tracker = OwnedProcessTracker(self.dir, task="t-child")
        tracker.record_own()
        child = spawn_sleep(0.4)
        tracker.record_child(child, task="sim-bench")
        rec = self.dir / f"{child}.json"
        self.assertTrue(rec.exists())
        # while the child is alive, the record must be kept
        time.sleep(0.1)
        tracker.cleanup_owned(kill=False)
        self.assertTrue(rec.exists(),
                        "living child record must be retained")
        # after normal completion the cleanup removes the completed record
        time.sleep(1.0)          # let the 0.4 s child finish
        reap(child)              # reap the zombie so it counts as completed
        tracker.cleanup_owned(kill=False)
        self.assertFalse(rec.exists(), "completed record not removed")
        self.assertFalse(alive(child), "completed child still running")
        tracker.remove_own()
        self.assertTrue(verify_no_owned(self.dir))

    def test_timeout_kill_with_identity_verification(self):
        tracker = OwnedProcessTracker(self.dir, task="t-kill")
        tracker.record_own()
        child = spawn_sleep(60)
        tracker.record_child(child, task="sim-runaway")
        stats = tracker.cleanup_owned(kill=True)
        self.assertEqual(stats["killed"], 1, stats)
        reap(child)
        self.assertFalse(alive(child), "runaway child survived cleanup")
        self.assertFalse((self.dir / f"{child}.json").exists(),
                         "record not removed after kill")
        tracker.remove_own()
        self.assertTrue(verify_no_owned(self.dir))

    def test_pid_reuse_never_kills_unrelated_process(self):
        tracker = OwnedProcessTracker(self.dir, task="t-reuse")
        tracker.record_own()
        victim = spawn_sleep(60)          # an unrelated surviving process
        orphan = victim + 1_000_000       # a pid that does not exist
        tracker.record_child(orphan, task="sim-stale-identity")
        # forge the record so its `pid` collides with the victim's pid but
        # the identity facts are fabricated (simulating PID reuse where the
        # record predates the current occupant)
        rec = self.dir / f"{orphan}.json"
        data = json.loads(rec.read_text())
        data["pid"] = victim
        data["identity"] = {"cmd": "totally-different-command",
                            "start": "0:00.00"}
        rec.write_text(json.dumps(data) + "\n")
        stats = tracker.cleanup_owned(kill=True)
        self.assertEqual(stats["killed"], 0, stats)
        self.assertEqual(stats["skipped_unrelated"], 1, stats)
        # cleanup must keep a record whose occupant identity is unverified
        # (it may be reused by an unrelated process later), but also must
        # never have touched the victim
        self.assertTrue(alive(victim), "unrelated process was killed!")
        self.assertTrue(rec.exists(), "unverified record was removed")
        # end of test: clean up the victim ourselves
        os.kill(victim, signal.SIGKILL)
        reap(victim)
        tracker.remove_own()

    def test_assignment_completion_check(self):
        tracker = OwnedProcessTracker(self.dir, task="t-final")
        tracker.record_own()
        child = spawn_sleep(30)
        tracker.record_child(child, task="sim-final")
        tracker.cleanup_owned(kill=True)
        tracker.remove_own()
        self.assertTrue(verify_no_owned(self.dir),
                        "verify_no_owned must pass after cleanup")
        # and a live recorded process must fail the check
        child2 = spawn_sleep(30)
        tracker.record_child(child2, task="sim-leak")
        self.assertFalse(verify_no_owned(self.dir))
        tracker.cleanup_owned(kill=True)
        reap(child2)


def _teardown() -> None:
    _reap_spawned()


import atexit  # noqa: E402
atexit.register(_teardown)

if __name__ == "__main__":
    unittest.main()
