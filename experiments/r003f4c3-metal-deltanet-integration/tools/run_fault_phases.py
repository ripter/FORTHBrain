#!/usr/bin/env python3
"""R003.F.4C.3 — run bounded bridge fault-injection phases for graph=3."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence" / "fault-injection"
ASG = ROOT / "build/tmp/r003f4c3"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
SCRIPT = EXP / "forth/qualify-graph3-fault-phases.fs"
PHASES = ["", "buffer", "group_command", "group_encoder", "group_encode",
          "group_barrier", "group_commit", "group_wait", "group_gpu_error"]


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    ASG.mkdir(parents=True, exist_ok=True)
    rows = []
    for phase in PHASES:
        env = os.environ.copy()
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        env["XDG_CACHE_HOME"] = str(ROOT / "build/cache")
        env["TMPDIR"] = str(ASG)
        if phase:
            env["FORTHBRAIN_METAL_FAIL"] = phase
        else:
            env.pop("FORTHBRAIN_METAL_FAIL", None)
        tag = phase or "normal"
        proc = subprocess.run([GFORTH, str(SCRIPT)], cwd=str(ROOT), env=env,
                              capture_output=True, text=True, timeout=180, check=False)
        out = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
        log = EV / f"phase-{tag}.log"
        log.write_text(out)
        caught = None
        for line in proc.stdout.splitlines():
            if "FAULT_PHASE " in line:
                for tok in line.split():
                    if tok.startswith("caught="):
                        caught = int(tok.split("=", 1)[1])
        ok = (proc.returncode == 0 and "live_bufs_closed=0" in proc.stdout
              and "live_grps_closed=0" in proc.stdout
              and "depth=0 fdepth=0" in proc.stdout
              and (phase == "" or caught == -1))
        rows.append({"phase": tag, "rc": proc.returncode, "caught": caught, "ok": ok})
        print(f"[fault] {tag:16s} rc={proc.returncode} caught={caught} ok={ok}", flush=True)
    ok = all(r["ok"] for r in rows)
    (EV / "summary.json").write_text(json.dumps({"all_pass": ok, "phases": rows}, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
