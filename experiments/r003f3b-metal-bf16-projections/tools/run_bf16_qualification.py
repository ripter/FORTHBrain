#!/usr/bin/env python3
"""Run R003.F.3B Milestone 3 comprehensive BF16 projection qualification."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f3b"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_qrows(text: str) -> list[dict]:
    rows = []
    for ln in text.splitlines():
        if not ln.startswith("QROW "):
            continue
        kv = {}
        for tok in ln[5:].split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k in ("suite", "kernel"):
                kv[k] = v
            elif k in ("max_abs", "max_rel"):
                kv[k] = float(v)
            else:
                kv[k] = int(v)
        rows.append(kv)
    return rows


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "MTL_DEBUG_LAYER": "1",
    })
    script = EXP / "forth/qualify-bf16-r003f3b.fs"
    code, out = bench_pids.run_recorded(
        [GFORTH, str(script)], env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=600, task="r003f3b-proj-qual",
    )
    (EVIDENCE / "projection-qual-raw.log").write_text(out)
    rows = parse_qrows(out)
    summary_line = next((ln for ln in out.splitlines() if ln.startswith("QSUMMARY ")), "")
    stride_line = next((ln for ln in out.splitlines() if ln.startswith("QSTRIDE ")), "")

    by_kernel = defaultdict(lambda: {
        "track": 0, "rows": 0, "exact_rows": 0, "diff_elems": 0, "diff_bytes": 0,
        "max_abs": 0.0, "max_rel": 0.0, "nonfin_cpu": 0, "nonfin_gpu": 0,
        "nonfin_mism": 0, "nonfin_diff": 0, "repeat_fail": 0, "canary_fail": 0, "stack_fail": 0,
    })
    for r in rows:
        k = by_kernel[r["kernel"]]
        k["track"] = r["track"]
        k["rows"] += 1
        k["exact_rows"] += r["exact"]
        k["diff_elems"] += r["diff_elems"]
        k["diff_bytes"] += r["diff_bytes"]
        k["max_abs"] = max(k["max_abs"], r["max_abs"])
        k["max_rel"] = max(k["max_rel"], r["max_rel"])
        k["nonfin_cpu"] += r["nonfin_cpu"]
        k["nonfin_gpu"] += r["nonfin_gpu"]
        k["nonfin_mism"] += r["nonfin_mism"]
        k["nonfin_diff"] += r["nonfin_diff"]
        k["repeat_fail"] += (1 - r["repeat"])
        k["canary_fail"] += (1 - r["canary"])
        k["stack_fail"] += (1 - r["stack"])

    doc = {
        "exit_code": code,
        "mtl_debug_layer": True,
        "summary_line": summary_line,
        "stride_line": stride_line,
        "total_rows": len(rows),
        "by_kernel": dict(by_kernel),
        "failed_track_a_rows": [r for r in rows if r["track"] == 1 and r["exact"] != 1],
        "rows": rows,
    }
    (EVIDENCE / "projection-qual-summary.json").write_text(json.dumps(doc, indent=2) + "\n")

    print(f"exit={code} {summary_line}")
    print(f"  {stride_line}")
    for kn, st in sorted(by_kernel.items()):
        print(f"  tr{st['track']} {kn:30s} {st['exact_rows']:2d}/{st['rows']:2d} exact  diffs={st['diff_elems']:7d}  max_abs={st['max_abs']:.3g}  nfm={st['nonfin_mism']:3d}  nfd={st['nonfin_diff']:3d}")
    if code != 0 or not summary_line:
        print("TAIL:\n" + out[-1200:])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
