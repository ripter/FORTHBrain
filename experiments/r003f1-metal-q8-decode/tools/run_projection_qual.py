#!/usr/bin/env python3
"""Run R003.F.1 projection-level numerical qualification and save structured JSON."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f1"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_kv(ln: str, prefix: str) -> dict:
    d = {}
    for tok in ln[len(prefix):].strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                d[k] = int(v)
            except ValueError:
                try:
                    d[k] = float(v)
                except ValueError:
                    d[k] = v
    return d


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
    })
    code, out = bench_pids.run_recorded(
        [GFORTH, str(EXP / "forth/projection-qual-test.fs")],
        env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=300, task="r003f1-proj-qual",
    )
    (EVIDENCE / "projection-qualification.log").write_text(out)
    rows = [parse_kv(ln, "QROW ") for ln in out.splitlines() if ln.startswith("QROW ")]
    summ = [parse_kv(ln, "QSUMMARY ") for ln in out.splitlines() if ln.startswith("QSUMMARY ")]
    summary = summ[-1] if summ else {}

    by_kern = {}
    for r in rows:
        k = r["kern"]
        e = by_kern.setdefault(k, {
            "count": 0, "b1_byte_eq_count": 0, "nonfinite_count": 0,
            "max_b1_abs": 0.0, "max_b1_rel": 0.0, "max_r64_abs": 0.0, "max_r64_rel": 0.0,
        })
        e["count"] += 1
        e["b1_byte_eq_count"] += 1 if r["b1_eq"] == 1 else 0
        e["nonfinite_count"] += r["nonfin"]
        e["max_b1_abs"] = max(e["max_b1_abs"], float(r["b1_abs"]))
        e["max_b1_rel"] = max(e["max_b1_rel"], float(r["b1_rel"]))
        e["max_r64_abs"] = max(e["max_r64_abs"], float(r["r64_abs"]))
        e["max_r64_rel"] = max(e["max_r64_rel"], float(r["r64_rel"]))

    res = {
        "exit_code": code,
        "summary": summary,
        "by_kernel": by_kern,
        "rows": rows,
        "ok": (code == 0 and summary.get("fail", 1) == 0 and summary.get("live_bufs", 1) == 0 and summary.get("live_grps", 1) == 0),
    }
    (EVIDENCE / "projection-qualification.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"PROJECTION QUAL: rc={code} pass={summary.get('pass')} fail={summary.get('fail')} "
          f"live_bufs={summary.get('live_bufs')} live_grps={summary.get('live_grps')}")
    for k, v in by_kern.items():
        print(f"  {k:13s}: {v['b1_byte_eq_count']}/{v['count']} byte-identical to b1, "
              f"nonfin={v['nonfinite_count']}, max_b1_abs={v['max_b1_abs']:.3e}, max_r64_rel={v['max_r64_rel']:.3e}")
    if not res["ok"]:
        print(out[-1500:], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
