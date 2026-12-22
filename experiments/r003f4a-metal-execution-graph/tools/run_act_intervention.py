#!/usr/bin/env python3
"""Run R003.F.4A Q2 activation inspection & intervention on 0.8B and 27B."""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SCRIPT = EXP / "forth" / "act-intervention-r003f4a.fs"
EV = EXP / "evidence"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))

CASES = [
    ("08b", "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf", "8", "5"),
    ("27b", "/Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf", "10", "10"),
]


def parse_kv(line: str) -> dict:
    out = {}
    for m in re.finditer(r"(\w+)=([^\s]+)", line):
        k, v = m.group(1), m.group(2)
        if re.fullmatch(r"-?\d+", v):
            out[k] = int(v)
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def main() -> int:
    results = {}
    log_parts = []
    all_pass = True
    for tag, model, workers, blk in CASES:
        env = os.environ.copy()
        env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        env["AI_MODEL"] = model
        env["AI_WORKERS"] = workers
        env["AI_BLK"] = blk
        proc = subprocess.run(
            [GFORTH, str(SCRIPT)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        log_parts.append(f"=== {tag} rc={proc.returncode} ===\n{proc.stdout}\n{proc.stderr}")
        if proc.returncode != 0:
            print(f"[{tag}] FAILED rc={proc.returncode}\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
            all_pass = False
            continue
        act_line = next((ln[ln.index("ACT_INT "):] for ln in proc.stdout.splitlines() if "ACT_INT " in ln), "")
        close_line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("LIVE_BUFS_CLOSED=")), "")
        d = parse_kv(act_line)
        d.update(parse_kv(close_line))
        d["model"] = tag
        d["model_path"] = model
        checks = {
            "waits_obs_eq_base_plus_1": d.get("waits_obs") == d.get("waits_base", -99) + 1,
            "obs_diffs_zero": d.get("obs_diffs") == 0,
            "obs_logit_diffs_zero": d.get("obs_logit_diffs") == 0,
            "int_effect_nonzero": d.get("int_effect_diffs", 0) > 0,
            "gx_vs_leg_zero": d.get("gx_vs_leg_diffs") == 0,
            "leg_g1_vs_g0_zero": d.get("leg_g1_vs_g0_diffs") == 0,
            "resume_diffs_zero": d.get("resume_diffs") == 0,
            "waits_resumed_eq_base": d.get("waits_resumed") == d.get("waits_base"),
            "live_bufs_closed_zero": d.get("LIVE_BUFS_CLOSED") == 0,
            "live_grps_closed_zero": d.get("LIVE_GRPS_CLOSED") == 0,
        }
        d["checks"] = checks
        d["passed"] = all(checks.values())
        all_pass = all_pass and d["passed"]
        results[tag] = d
        print(f"[{tag}] passed={d['passed']} waits={d.get('waits_base')}->{d.get('waits_obs')}->{d.get('waits_resumed')} "
              f"obs_diffs={d.get('obs_diffs')} int_effect={d.get('int_effect_diffs')} "
              f"gx_vs_leg={d.get('gx_vs_leg_diffs')} resume={d.get('resume_diffs')}")

    (EV / "activation-intervention.log").write_text("\n".join(log_parts) + "\n")
    (EV / "activation-intervention.json").write_text(json.dumps({
        "all_pass": all_pass,
        "results": results,
    }, indent=2) + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
