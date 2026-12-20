#!/usr/bin/env python3
"""Run R003.F.2 projection-level adversarial & edge-case qualification."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f2"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_kv(line: str, prefix: str) -> dict:
    d = {}
    for tok in line[len(prefix):].strip().split():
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
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        [GFORTH, str(EXP / "forth/projection-qual-test.fs")],
        env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=300, task="r003f2-proj-qual",
    )
    dt = time.monotonic() - t0
    (EVIDENCE / "projection-qualification.log").write_text(out)
    rows = [parse_kv(ln, "QROW ") for ln in out.splitlines() if ln.startswith("QROW ")]
    summ = next((parse_kv(ln, "QSUMMARY ") for ln in out.splitlines() if ln.startswith("QSUMMARY ")), {})
    exact_rows = [r for r in rows if r.get("kern") != "sgmm_f32_exp"]
    sgmm_rows = [r for r in rows if r.get("kern") == "sgmm_f32_exp"]
    exact_ok = all(r.get("b1_eq") == 1 and r.get("b1_mism") == 0 and r.get("nonfin") == 0 for r in exact_rows)
    by_kern = {}
    for r in rows:
        k = r["kern"]
        by_kern.setdefault(k, {"total": 0, "b1_eq": 0, "nonfin": 0, "max_b1_abs": 0.0, "max_b1_rel": 0.0})
        by_kern[k]["total"] += 1
        by_kern[k]["b1_eq"] += int(r["b1_eq"] == 1)
        by_kern[k]["nonfin"] += int(r["nonfin"])
        by_kern[k]["max_b1_abs"] = max(by_kern[k]["max_b1_abs"], float(r.get("b1_abs", 0.0)))
        by_kern[k]["max_b1_rel"] = max(by_kern[k]["max_b1_rel"], float(r.get("b1_rel", 0.0)))
    doc = {
        "exit_code": code,
        "wall_s": round(dt, 2),
        "summary": summ,
        "exact_ok": exact_ok,
        "by_kernel": by_kern,
        "rows": rows,
    }
    (EVIDENCE / "projection-qualification.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Projection qual: rc={code} wall={dt:.1f}s summary={summ} exact_ok={exact_ok}")
    for k, v in by_kern.items():
        print(f"  {k:14s}: total={v['total']} b1_eq={v['b1_eq']}/{v['total']} nonfin={v['nonfin']} "
              f"max_b1_abs={v['max_b1_abs']} max_b1_rel={v['max_b1_rel']}")
    return 0 if (code == 0 and exact_ok and summ.get("fail") == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
