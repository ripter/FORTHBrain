"""Run pinned R002.C tooling checks in a scratch snapshot; never write to R002."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

R002C = Path("experiments/r002c-hardware-research-corrections")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    root = args.snapshot.resolve()
    tool = root / R002C / "tools/r002c-run-tools.py"
    spec = importlib.util.spec_from_file_location("pinned_runner", tool)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.WORKTREE = root
    runner.R002C = root / R002C
    runner.LOGDIR = root / "build/r002c"
    runner.SCENARIOS = [
        (name, tool.with_name(script.name), env, rc, status)
        for name, script, env, rc, status in runner.SCENARIOS
    ]
    os.environ["R002C_AB_ROUNDS"] = "2"
    assert runner.main() == 0
    log = (runner.LOGDIR / "ab-bench.log").read_text()
    fields = {
        "binding_pairs": re.findall(r"^R002C_BINDING .*A_xt=\S+.*B_xt=\S+", log, re.M),
        "worker_batch_configs": re.findall(
            r"^R002C_CONFIG .*effective_workers=.*effective_batch=.*pool_active=.*pool_nw=", log, re.M),
        "verified_inputs": re.findall(r"^R002C_AB_INPUT_OK .*blocks_bad=0\b", log, re.M),
    }
    counts = {name: len(lines) for name, lines in fields.items()}
    assert list(counts.values()) == [9, 9, 9], counts
    runner.LOGDIR = root / "build/r002c-negative-runner"
    runner.SCENARIOS = [
        ("pass-with-nonzero", tool, {}, 0, "PASS"),
        ("fail-with-zero", tool, {}, 1, "FAIL"),
    ]
    mismatch = [
        SimpleNamespace(returncode=1, stdout="status=PASS\n", stderr=""),
        SimpleNamespace(returncode=0, stdout="status=FAIL\n", stderr=""),
    ]
    with patch.object(runner.subprocess, "run", side_effect=mismatch):
        assert runner.main() == 1
    print(json.dumps({"normal_scenarios_passed": 4, "status_mismatches_refused": 2, **counts}))


if __name__ == "__main__":
    main()
