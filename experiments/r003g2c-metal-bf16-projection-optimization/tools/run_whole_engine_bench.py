#!/usr/bin/env python3
"""R003.G.2C Milestone 8 — whole-engine 27B performance comparison.

Modes:
  primary  separate gforth process per run, 48 new tokens (47 committed decode
           steps), rotated repetitions over the four configurations
           (graph=2/graph=4 x BF16 selector inc/a7).
  paired   single process per workload, adjacent alternating A/B repetitions
           (12 new tokens) between the incumbent and a7 selectors, as a
           supplement for shared-host conditions.

The Q8 selector (q8opt), the exact vsum (optimized), worker/batch/context
settings and prompt token ids are identical across configurations.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
TMP = ROOT / "build/tmp/r003g2c"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
WORKLOADS = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"
PROMPT_DIR = TMP / "bench-prompts"
PRIMARY_DRIVER = EXP / "forth/bench-driver-bf16.fs"
PAIRED_DRIVER = EXP / "forth/bench-paired-driver-bf16.fs"
CONFIGS = [("g2_inc", 2, "inc"), ("g2_a7", 2, "a7"), ("g4_inc", 4, "inc"), ("g4_a7", 4, "a7")]
STR_KEYS = {"model", "backend", "bf16", "graph", "kernel", "q8_decode", "q8_gemm", "vsum",
            "vsum_selector", "vsum_kernel", "reason", "ids", "bf16_kernel", "label"}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


bench_pids = _load("bench_pids", ROOT / "tools/bench-pids.py")
host_conditions = _load("host_conditions",
                        ROOT / "experiments/r003g2b-metal-q8-projection-optimization/tools/host_conditions.py")


def parse_kv(text: str) -> dict:
    out = {}
    for tok in text.strip().split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k in STR_KEYS:
            out[k] = v
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def prompt_ids() -> dict[str, list[int]]:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    ids = {k: list(v["token_ids"]) for k, v in json.loads(WORKLOADS.read_text())["workloads"].items()}
    for wl, toks in ids.items():
        (PROMPT_DIR / f"27b-{wl}.ids").write_text(" ".join(str(x) for x in toks) + "\n")
    return ids


def base_env() -> dict:
    env = os.environ.copy()
    env.update({"TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
                "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
                "FORTHBRAIN_METAL_KERNEL": "q8opt", "FORTHBRAIN_METAL_VSUM": "optimized"})
    return env


def med(vals):
    return statistics.median(vals) if vals else None


def run_primary(args, tracker) -> int:
    ids = prompt_ids()
    outdir = EV / "whole-engine"
    outdir.mkdir(parents=True, exist_ok=True)
    workloads = [w for w in args.workloads.split(",") if w]
    runs = []
    plan = []
    for rep in range(args.reps):
        order = CONFIGS[rep % len(CONFIGS):] + CONFIGS[:rep % len(CONFIGS)]
        for wl in workloads:
            for label, graph, kern in order:
                plan.append((rep, wl, label, graph, kern))
    for rep, wl, label, graph, kern in plan:
        env = base_env()
        env.update({
            "FORTHBRAIN_METAL_BF16_KERNEL": kern, "B4D_BF16_KERNEL": kern,
            "B4D_MODEL": MODEL_27B, "B4D_PROMPT_FILE": str(PROMPT_DIR / f"27b-{wl}.ids"),
            "B4D_BACKEND": "metal", "B4D_BF16": "auto", "B4D_WORKERS": "10",
            "B4D_BATCH": "32", "B4D_CONTEXT": "4096", "B4D_MAX_NEW": str(args.max_new),
            "B4D_BF16_GROUP": "1", "B4D_GRAPH": str(graph), "B4D_WARMUP": "1", "B4D_REUSE": "0",
        })
        t0 = time.monotonic()
        code, out = bench_pids.run_recorded([GFORTH, str(PRIMARY_DRIVER)], env=env, cwd=ROOT,
                                           pid_dir=PID_DIR, timeout=3600,
                                           task=f"r003g2c-bench-{wl}-{label}-r{rep}")
        wall = time.monotonic() - t0
        logp = outdir / f"{wl}-{label}-r{rep}.log"
        logp.write_text(out)
        meta = next((parse_kv(ln[5:]) for ln in out.splitlines() if ln.startswith("META ")), {})
        meas = next((parse_kv(ln[9:]) for ln in out.splitlines() if ln.startswith("MEASURED ")), {})
        close = next((parse_kv(ln[6:]) for ln in out.splitlines() if ln.startswith("CLOSE ")), {})
        ok = code == 0 and bool(meas)
        rec = {"rep": rep, "workload": wl, "config": label, "graph": graph,
               "bf16_kernel_env": kern, "exit_code": code, "wall_s": round(wall, 1), "ok": ok,
               "prompt_tokens": len(ids[wl]), "meta": meta, "measured": meas, "close": close,
               "log": str(logp.relative_to(EXP))}
        if ok:
            m = meas
            rec["prefill_tps"] = m.get("new_n", 0) * 1e6 / m["prefill_us"] if m.get("prefill_us") else None
            rec["decode_tps"] = m.get("decode_steps", 0) * 1e6 / m["decode_us"] if m.get("decode_us") else None
            rec["ttft_ms"] = m.get("ttft_us", 0) / 1e3
            rec["e2e_s"] = m.get("total_us", 0) / 1e6
            rec["gpu_active_s"] = m.get("gpu_exec_us", 0) / 1e6
        runs.append(rec)
        print(f"[{rep}] {wl:9s} {label:7s} rc={code} wall={wall:6.1f}s "
              f"prefill={rec.get('prefill_tps')} decode={rec.get('decode_tps')} "
              f"l2={meas.get('bf16_l2_rows')} l3={meas.get('bf16_l3_rows')}", flush=True)
        doc = {"description": "R003.G.2C primary whole-engine benchmark (27B, 48 new tokens, rotated reps)",
               "runs": runs, "summary": summarize_primary(runs, workloads)}
        (EV / "whole-engine-bench.json").write_text(json.dumps(doc, indent=1) + "\n")
    s = summarize_primary(runs, workloads)
    print("PRIMARY all_ok=", all(r["ok"] for r in runs), "workloads=", workloads)
    return 0 if all(r["ok"] for r in runs) else 1


def summarize_primary(runs, workloads) -> dict:
    out = {}
    for wl in workloads:
        rs = [r for r in runs if r["workload"] == wl and r["ok"]]
        by = {}
        for r in rs:
            by.setdefault(r["config"], []).append(r)
        entry = {}
        for cfg, rr in by.items():
            def vals(k):
                return [x[k] for x in rr if x.get(k) is not None]
            entry[cfg] = {
                "reps": len(rr),
                "prefill_tps_median": med(vals("prefill_tps")),
                "prefill_tps_range": [min(vals("prefill_tps")), max(vals("prefill_tps"))] if rr else None,
                "decode_tps_median": med(vals("decode_tps")),
                "decode_tps_range": [min(vals("decode_tps")), max(vals("decode_tps"))] if rr else None,
                "ttft_ms_median": med(vals("ttft_ms")),
                "e2e_s_median": med(vals("e2e_s")),
                "gpu_active_s_median": med(vals("gpu_active_s")),
                "sync_waits": sorted({x["measured"].get("sync_waits") for x in rr}),
                "bf16_a7_calls": sorted({x["measured"].get("bf16_a7_calls") for x in rr}),
                "bf16_l2_rows": sorted({x["measured"].get("bf16_l2_rows") for x in rr}),
                "bf16_l3_rows": sorted({x["measured"].get("bf16_l3_rows") for x in rr}),
                "kv_uploads": sorted({x["measured"].get("kv_uploads") for x in rr}),
                "kv_downloads": sorted({x["measured"].get("kv_downloads") for x in rr}),
                "mapped_b": sorted({x["meta"].get("mapped_b") for x in rr}),
                "copied_b": sorted({x["meta"].get("copied_b") for x in rr}),
            }
        ids_set = {x["measured"].get("ids") for x in rs}
        for a, b in (("g2_inc", "g2_a7"), ("g4_inc", "g4_a7")):
            if a in entry and b in entry:
                pa, pb = entry[a], entry[b]
                entry[f"{b}_vs_{a}"] = {
                    "prefill_improvement_pct": (pb["prefill_tps_median"] / pa["prefill_tps_median"] - 1) * 100
                    if pa["prefill_tps_median"] and pb["prefill_tps_median"] else None,
                    "decode_improvement_pct": (pb["decode_tps_median"] / pa["decode_tps_median"] - 1) * 100
                    if pa["decode_tps_median"] and pb["decode_tps_median"] else None,
                }
        entry["token_agreement"] = len(ids_set) == 1
        entry["token_ids_sample"] = next(iter(ids_set), "")
        out[wl] = entry
    return out


def run_paired(args, tracker) -> int:
    ids = prompt_ids()
    outdir = EV / "paired-whole-engine"
    outdir.mkdir(parents=True, exist_ok=True)
    workloads = [w for w in args.workloads.split(",") if w]
    results = {}
    ok = True
    for wl in workloads:
        env = base_env()
        env.update({"FORTHBRAIN_METAL_BF16_KERNEL": "a7", "PAIR_MODEL": MODEL_27B,
                    "PAIR_PROMPT_FILE": str(PROMPT_DIR / f"27b-{wl}.ids"),
                    "PAIR_REPS": str(args.reps), "PAIR_MAX_NEW": str(args.paired_new),
                    "PAIR_WORKERS": "10"})
        t0 = time.monotonic()
        code, out = bench_pids.run_recorded([GFORTH, str(PAIRED_DRIVER)], env=env, cwd=ROOT,
                                           pid_dir=PID_DIR, timeout=3600,
                                           task=f"r003g2c-paired-{wl}")
        wall = time.monotonic() - t0
        logp = outdir / f"{wl}.log"
        logp.write_text(out)
        rows = [parse_kv(ln[5:]) for ln in out.splitlines() if ln.startswith("PAIR ")]
        by = {}
        for r in rows:
            by.setdefault(r["label"], []).append(r)
        pairs = {}
        for graph, inc_l, opt_l in (("g2", "g2_bf16inc", "g2_bf16a7"),
                                    ("g4", "g4_bf16inc", "g4_bf16a7"),
                                    ("g4all", "g4_bf16inc", "g4_bf16all")):
            inc, opt = by.get(inc_l, []), by.get(opt_l, [])
            n = min(len(inc), len(opt))
            if n == 0:
                ok = False
                continue
            rec = {"reps": n, "incumbent": {}, "optimized": {}, "ratios": {}}
            for field in ("prefill_us", "decode_us", "gpu_exec_us", "total_us", "ttft_us"):
                iv = [inc[i][field] for i in range(n)]
                ov = [opt[i][field] for i in range(n)]
                ratios = [ov[i] / iv[i] for i in range(n)]
                rec["incumbent"][field] = med(iv)
                rec["optimized"][field] = med(ov)
                rec["ratios"][field] = {"median": med(ratios), "min": min(ratios),
                                        "max": max(ratios), "samples": ratios}
            new_n = med([x["new_n"] for x in inc])
            dec_steps = med([x["decode_steps"] for x in inc])
            rec["new_n"], rec["decode_steps"] = new_n, dec_steps
            for phase, usec, count in (("prefill_tps", "prefill_us", new_n),
                                       ("decode_tps", "decode_us", dec_steps)):
                iv, ov = rec["incumbent"][usec], rec["optimized"][usec]
                rec["incumbent"][phase] = count * 1e6 / iv if iv else None
                rec["optimized"][phase] = count * 1e6 / ov if ov else None
                rec["ratios"][phase] = {"incumbent": rec["incumbent"][phase],
                                        "optimized": rec["optimized"][phase],
                                        "improvement_pct": (iv / ov - 1) * 100 if ov else None}
            rec["optimizer_rows"] = {"bf16_l2_rows": sorted({x.get("bf16_l2_rows") for x in opt}),
                                     "bf16_l3_rows": sorted({x.get("bf16_l3_rows") for x in opt}),
                                     "bf16_a7_calls": sorted({x.get("bf16_a7_calls") for x in opt})}
            rec["checks"] = {
                "a7_used_only_in_a7": all(x.get("bf16_a7_calls", 0) > 0 for x in opt) and
                all((x.get("bf16_a7_calls", 0) == 0 and x.get("bf16_a7_fallbacks", 0) == 0) for x in inc),
                "no_fallbacks": all(x.get("bf16_a7_fallbacks", 0) == 0 for x in rows),
                "token_agreement": len({x["ids"] for x in rows}) == 1,
            }
            pairs[graph] = rec
        results[wl] = {"wall_s": round(wall, 1), "exit_code": code,
                       "log": str(logp.relative_to(EXP)), "pairs": pairs,
                       "ok": code == 0 and all(all(v["checks"].values()) for v in pairs.values())}
        ok = ok and results[wl]["ok"]
        print(f"paired {wl}: wall={wall:.1f}s rc={code} ok={results[wl]['ok']} "
              + " ".join(f"{g} prefill {pairs.get(g,{}).get('ratios',{}).get('prefill_us',{}).get('median')} "
                         f"decode {pairs.get(g,{}).get('ratios',{}).get('decode_us',{}).get('median')}"
                         for g in ("g2", "g4")), flush=True)
        doc = {"description": "R003.G.2C paired whole-engine check (single process per workload; adjacent alternating A/B)",
               "results": results, "all_ok": bool(ok),
               "host_before": host_conditions.snapshot()}
        (EV / "paired-whole-engine.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("PAIRED all_ok=", ok)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["primary", "paired"], default="primary")
    ap.add_argument("--workloads", default="w3_short,card185")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--paired-new", type=int, default=12)
    a = ap.parse_args()
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task=f"r003g2c-{a.mode}")
    tracker.record_own()
    try:
        rc = run_primary(a, tracker) if a.mode == "primary" else run_paired(a, tracker)
    finally:
        tracker.remove_own()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
