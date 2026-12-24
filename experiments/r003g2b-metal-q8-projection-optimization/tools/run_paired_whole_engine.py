#!/usr/bin/env python3
"""R003.G.2B — focused same-process adjacent-pair whole-engine check.

Runs bench-paired-driver.fs (one model load per workload; alternating adjacent
A/B order per repetition across opt/q8opt and graph2/graph4; 12 new tokens
[11 committed decode steps] for tighter pairing under shared-host contention).
This supplements the primary 48-new-token rotated whole-engine benchmark.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence" / "paired-whole-engine"
TMP = ROOT / "build/tmp/r003g2b"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
DRIVER = EXP / "forth/bench-paired-driver.fs"
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
PROMPT_DIR = TMP / "bench-prompts"

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)
spec_hc = importlib.util.spec_from_file_location("host_conditions", EXP / "tools/host_conditions.py")
host_conditions = importlib.util.module_from_spec(spec_hc)
assert spec_hc.loader
spec_hc.loader.exec_module(host_conditions)


def parse_kv(line: str) -> dict:
    out = {}
    for tok in line.strip().split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k in ("label", "kernel", "ids"):
            out[k] = v
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "paired-whole-engine.json"))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--workloads", default="w3_short,card185")
    a = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g2b-paired-whole")
    tracker.record_own()
    host_before = host_conditions.snapshot()
    results = {}
    ok = True
    try:
        for wl in a.workloads.split(","):
            env = os.environ.copy()
            env.update({
                "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
                "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
                "FORTHBRAIN_METAL_VSUM": "optimized",
                "PAIR_MODEL": MODEL_27B,
                "PAIR_PROMPT_FILE": str(PROMPT_DIR / f"27b-{wl}.ids"),
                "PAIR_REPS": str(a.reps), "PAIR_MAX_NEW": str(a.max_new),
                "PAIR_WORKERS": "10",
            })
            t0 = time.monotonic()
            code, out = bench_pids.run_recorded(
                [GFORTH, str(DRIVER)], env=env, cwd=ROOT, pid_dir=PID_DIR,
                timeout=1200, task=f"r003g2b-paired-{wl}")
            wall = time.monotonic() - t0
            logp = EV / f"{wl}.log"
            logp.write_text(out)
            rows = [parse_kv(ln[5:]) for ln in out.splitlines()
                    if ln.startswith("PAIR ")]
            by = {}
            for r in rows:
                by.setdefault(r["label"], []).append(r)
            pairs = {}
            for graph, inc_l, opt_l in (("g2", "g2_inc", "g2_q8opt"),
                                         ("g4", "g4_inc", "g4_q8opt")):
                inc = by.get(inc_l, [])
                opt = by.get(opt_l, [])
                n = min(len(inc), len(opt))
                if n == 0:
                    ok = False
                    continue
                rec = {"reps": n, "incumbent": {}, "optimized": {}, "ratios": {}}
                for field in ("prefill_us", "decode_us", "gpu_exec_us", "total_us", "ttft_us"):
                    iv = [inc[i][field] for i in range(n)]
                    ov = [opt[i][field] for i in range(n)]
                    ratios = [ov[i] / iv[i] for i in range(n)]
                    rec["incumbent"][field] = statistics.median(iv)
                    rec["optimized"][field] = statistics.median(ov)
                    rec["ratios"][field] = {
                        "median": statistics.median(ratios),
                        "min": min(ratios), "max": max(ratios),
                        "samples": ratios,
                    }
                # throughputs from medians (prefill uses new_n tokens; decode uses committed decode_steps)
                new_n = statistics.median([x["new_n"] for x in inc])
                dec_steps = statistics.median([x["decode_steps"] for x in inc])
                rec["new_n"] = new_n
                rec["decode_steps"] = dec_steps
                for phase, usec, count in (("prefill_tps", "prefill_us", new_n),
                                            ("decode_tps", "decode_us", dec_steps)):
                    iv = rec["incumbent"][usec]
                    ov = rec["optimized"][usec]
                    rec["incumbent"][phase] = count * 1e6 / iv if iv else None
                    rec["optimized"][phase] = count * 1e6 / ov if ov else None
                    rec["ratios"][phase] = {
                        "incumbent": rec["incumbent"][phase],
                        "optimized": rec["optimized"][phase],
                        "improvement_pct": (iv / ov - 1) * 100 if ov else None,
                    }
                # checks
                rec["checks"] = {
                    "opt_q8_used_only_in_q8opt": all(x["q8_dec"] > 0 and x["q8_fb"] == 0 for x in opt),
                    "inc_q8_counters_zero": all(x["q8_dec"] == 0 and x["q8_r4b4"] == 0
                                                and x["q8_r4b8"] == 0 for x in inc),
                    "fallbacks_zero": all(x["q8_fb"] == 0 for x in rows),
                    "token_agreement": len({x["ids"] for x in rows}) == 1,
                }
                pairs[graph] = rec
            results[wl] = {"wall_s": round(wall, 2), "exit_code": code,
                           "log": str(logp.relative_to(EXP)), "pairs": pairs,
                           "ok": code == 0 and all(
                               all(v["checks"].values()) for v in pairs.values())}
            ok = ok and results[wl]["ok"]
            print(f"paired {wl}: wall={wall:.1f}s rc={code} ok={results[wl]['ok']} "
                  f"g2 prefill {pairs.get('g2',{}).get('ratios',{}).get('prefill_us',{}).get('median')} "
                  f"g2 decode {pairs.get('g2',{}).get('ratios',{}).get('decode_us',{}).get('median')} "
                  f"g4 prefill {pairs.get('g4',{}).get('ratios',{}).get('prefill_us',{}).get('median')} "
                  f"g4 decode {pairs.get('g4',{}).get('ratios',{}).get('decode_us',{}).get('median')}",
                  flush=True)
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    doc = {
        "description": "R003.G.2B focused paired whole-engine check (single process per workload; adjacent alternating A/B; 12 new tokens = 11 committed decode steps; 27B)",
        "results": results,
        "all_ok": bool(ok and no_owned),
        "no_owned_remain": bool(no_owned),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
    }
    Path(a.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"PAIRED_WHOLE_ENGINE all_ok={doc['all_ok']} no_owned={no_owned}")
    return 0 if doc["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
