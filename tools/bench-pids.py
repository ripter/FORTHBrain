#!/usr/bin/env python3
"""FORTHBrain 010A — shared benchmark/capture subprocess ownership records.

Background: recent assignments found abandoned gforth benchmark processes
(one had accumulated ~233 CPU-minutes). This small shared helper gives
benchmark and capture drivers a deterministic ownership record so a
timed-out, interrupted or normal session can be cleaned up without ever
touching unrelated user processes.

Conventions:
  - Ownership records live under build/tmp/<assignment-id>/pids/ (gitignored).
  - A driver records its OWN pid at start (``record_own``) and its
    subprocesses (``record_child``); ``atexit``- and signal-driven cleanup
    removes the records on normal exit, timeout or interruption.
  - Cleanup NEVER treats a pid file as sufficient authorization: it verifies
    process identity (live pid + start time + command line captured at
    record time) before terminating anything. A record whose pid has been
    reused by an unrelated process is left untouched and reported.
  - ``verify_no_owned`` is the assignment-completion check: it proves no
    recorded process is still alive and removes completed records.

No daemon, no orchestration framework; this is only a few small functions
for the existing runner scripts.
"""
from __future__ import annotations

import atexit
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

RECORD_VER = 1


def pid_dir_for(assignment_id: str, root: Path | None = None) -> Path:
    """Return build/tmp/<assignment-id>/pids under the checkout root."""
    root = root or Path.cwd()
    d = root / "build" / "tmp" / assignment_id / "pids"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fingerprint(pid: int) -> dict:
    """Identity facts about a pid at record time (used for later verifi-
    cation; start time disambiguates PID reuse on macOS)."""
    facts: dict = {}
    try:
        out = subprocess.run(
            ["ps", "-o", "start=,command=", "-p", str(pid)],
            capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return facts
    line = out.strip()
    if not line:
        return facts
    start, _, cmd = line.partition(" ")
    facts["start"] = start.strip()
    facts["cmd"] = cmd.strip()
    facts["fingerprinted_at"] = int(time.time())
    return facts


def _record_path(d: Path, pid: int) -> Path:
    return d / f"{pid}.json"


def _write_record(path: Path, pid: int, task: str, extra: dict) -> None:
    rec = {
        "ver": RECORD_VER,
        "pid": pid,
        "task": task,
        "created": int(time.time()),
        "identity": _fingerprint(pid),
    }
    rec.update(extra or {})
    try:
        path.write_text(json.dumps(rec, indent=1) + "\n")
    except OSError:
        pass


def _fingerprint_live(pid: int, timeout_s: float = 1.5) -> dict:
    """Fingerprint a freshly spawned pid, retrying briefly: a process that
    is microseconds old can be invisible to ps, or still in a transient
    exec state (e.g. `sh -c` reports `(bash)` for a moment, then the inner
    command). Return only after two consecutive identical reads, so the
    recorded identity is the stable one; an empty identity would make later
    verification (correctly) refuse to kill it."""
    deadline = time.time() + timeout_s
    prev: dict = {}
    while True:
        facts = _fingerprint(pid)
        if facts and facts.get("cmd") == prev.get("cmd") \
                and facts.get("start") == prev.get("start"):
            return facts
        prev = facts
        if time.time() >= deadline:
            return facts
        time.sleep(0.05)


def _remove_record(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


class OwnedProcessTracker:
    """Ownership bookkeeping for one driver process.

    ``record_own`` registers the driver itself (may be removed at exit via
    ``remove_own``), ``record_child`` registers subprocesses whose lifecycle
    the driver owns, and ``cleanup_owned`` verifies identity and terminates
    surviving owned processes on normal exit / timeout / interruption.
    """

    def __init__(self, pid_dir: Path, task: str = "driver"):
        self.dir = Path(pid_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.own_pid = os.getpid()
        self.active_children: dict[int, Path] = {}
        self._installed = False

    def record_own(self) -> int:
        _write_record(_record_path(self.dir, self.own_pid), self.own_pid,
                      task="driver-self", extra={"kind": "own"})
        atexit.register(self.remove_own)
        return self.own_pid

    def remove_own(self) -> None:
        _remove_record(_record_path(self.dir, self.own_pid))

    def record_child(self, pid: int, task: str = "child",
                     extra: dict | None = None) -> None:
        rec = {
            "ver": RECORD_VER,
            "pid": pid,
            "task": task,
            "created": int(time.time()),
            "identity": _fingerprint_live(pid),
        }
        rec.update(extra or {})
        rec["identity"].update({"recorded_cmd": rec["identity"].get("cmd", "")})
        try:
            _record_path(self.dir, pid).write_text(
                json.dumps(rec, indent=1) + "\n")
        except OSError:
            pass
        self.active_children[pid] = _record_path(self.dir, pid)
        if not self._installed:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                try:
                    signal.signal(sig, self._on_signal)
                except (ValueError, OSError):
                    pass
            self._installed = True
        self.active_children[pid] = _record_path(self.dir, pid)
        if not self._installed:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                try:
                    signal.signal(sig, self._on_signal)
                except (ValueError, OSError):
                    pass
            self._installed = True

    def _on_signal(self, _sig, _frame) -> None:  # pragma: no cover
        self.cleanup_owned()
        sys.exit(128 + _sig if isinstance(_sig, int) else 1)

    @staticmethod
    def verify_identity(record: dict) -> tuple[bool, bool]:
        """Return (alive, matches_identity). A live pid whose command line
        or start time no longer matches the record is treated as NOT owned
        (possible PID reuse) and must not be terminated. A pid that ps shows
        as <defunct> (zombie, only awaits its parent's wait) is treated as
        not alive so its completed record is removed rather than stuck."""
        facts = _fingerprint(record.get("pid", -1))
        if not facts or facts.get("cmd") in ("<defunct>", "<defunct> "):
            return False, False
        ident = record.get("identity") or {}
        same_cmd = ident.get("cmd") and facts["cmd"] == ident["cmd"]
        same_start = ident.get("start") and facts["start"] == ident["start"]
        return True, bool(same_cmd and same_start)

    def cleanup_owned(self, kill: bool = True) -> dict:
        """Remove completed records; optionally terminate verified-identity
        survivors. Never touches processes whose identity does not match.
        Returns {removed, killed, skipped_unrelated}."""
        stats = {"removed": 0, "killed": 0, "skipped_unrelated": 0,
                 "stale": 0}
        for pid, path in list(self.active_children.items()):
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                stats["stale"] += 1
                _remove_record(path)
                self.active_children.pop(pid, None)
                continue
            alive, owned = self.verify_identity(record)
            if not alive:
                # completed on its own: remove the completed record
                stats["removed"] += 1
                _remove_record(path)
                self.active_children.pop(pid, None)
                continue
            if not owned:
                # PID reuse or unrelated process; never touch it.
                stats["skipped_unrelated"] += 1
                continue
            if kill:
                try:
                    os.kill(pid, signal.SIGTERM)
                    deadline = time.time() + 5
                    while time.time() < deadline:
                        if not _fingerprint(pid):
                            break
                        time.sleep(0.05)
                    if _fingerprint(pid):
                        os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                stats["killed"] += 1
                _remove_record(path)
                self.active_children.pop(pid, None)
        return stats

    def verify_none_running(self) -> bool:
        """Assignment-completion check: every record is accounted for and no
        recorded process is still alive under a matching identity."""
        ok = True
        for path in sorted(self.dir.glob("*.json")):
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if record.get("kind") == "own" or path.name == f"{self.own_pid}.json":
                # own driver records are expected to linger only during the
                # run; at completion time remove them.
                _remove_record(path)
                continue
            alive, owned = self.verify_identity(record)
            if alive and owned:
                ok = False  # an owned process is still running
        return ok


def verify_no_owned(pid_dir: Path) -> bool:
    """Standalone completion check over a pid directory."""
    tracker = OwnedProcessTracker(pid_dir)
    tracker.own_pid = -1  # do not treat any record as the driver's own
    return tracker.verify_none_running()


def run_recorded(cmd, *, env, cwd, pid_dir, timeout, task="capture",
                 input_text=None):
    """Run a driver subprocess with full ownership bookkeeping.

    The driver's own pid and the child pid are recorded in ``pid_dir``;
    on normal completion, timeout or interrupt the owned child is verified
    by identity and cleaned up, and all completed records are removed.
    Returns (returncode, combined stdout+stderr).
    """
    tracker = OwnedProcessTracker(pid_dir, task=task)
    tracker.record_own()
    proc = subprocess.Popen(
        cmd, env=env, cwd=cwd, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        errors="replace")
    tracker.record_child(proc.pid, task=task)
    try:
        out, err = proc.communicate(input=input_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        tracker.cleanup_owned(kill=True)
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover
            proc.kill()
            proc.communicate()
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        tracker.remove_own()
        raise TimeoutError(f"{task} timed out after {timeout}s: {cmd}")
    finally:
        tracker.cleanup_owned(kill=False)
        tracker.remove_own()
    return proc.returncode, out + err


if __name__ == "__main__":
    print(__doc__)
