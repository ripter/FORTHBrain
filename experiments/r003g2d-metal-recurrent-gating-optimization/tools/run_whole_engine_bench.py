#!/usr/bin/env python3
"""R003.G.2D Milestone 7 — whole-engine 27B graph=4 incumbent-vs-optimized
recurrent gating benchmark, plus bounded 0.8B comparison and paired check."""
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
TMP = ROOT / "build/tmp/r003g2d"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
WORKLOADS = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"
PROMPT_DIR = TMP / "bench-prompts"
PRIMARY_DRIVER = EXP / "forth/bench-driver-rec.fs"
PAIRED_DRIVER = EXP / "forth/bench-paired-driver-rec.fs"
CONFIGS = [("g4_recinc", "inc"), ("g4_recopt", "opt")]
STR_KEYS = {"model", "backend", "bf16", "graph", "kernel", "q8_decode", "q8_gemm", "vsum",
            "vsum_selector", "vsum_kernel", "reason", "ids", "bf16_kernel", "rec_kernel",
            "label", "q8_decode"}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); assert spec.loader; spec.loader.exec_module(mod)
    return mod


def parse_kv(text):
    out = {}
    for tok in text.strip().split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k in STR_KEYS:
            out[k] = v
        else:
            try: out[k] = int(v)
            except ValueError:
                try: out[k] = float(v)
                except ValueError: out[k] = v
    return out


def prompt_ids():
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    ids = {k: list(v["token_ids"]) for k, v in json.loads(WORKLOADS.read_text())["workloads"].items()}
    for wl, toks in ids.items():
        (PROMPT_DIR / f"27b-{wl}.ids").write_text(" ".join(str(x) for x in toks) + "\n")
    return ids


def med(v): return statistics.median(v) if v else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["primary", "paired", "08b"], default="primary")
    ap.add_argument("--workloads", default="w3_short,card185,long512")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--paired-new", type=int, default=12)
    ap.add_argument("--out", default=None)
    ap.add_argument("--paired-model", choices=["27b", "08b"], default="27b")
    args = ap.parse_args()
    PID_DIR.mkdir(parents=True, exist_ok=True)
    bench_pids = _load("bench_pids", ROOT / "tools/bench-pids.py")
    host_conditions = _load("host_conditions", ROOT / "experiments/r003g2b-metal-q8-projection-optimization/tools/host_conditions.py")
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task=f"r003g2d-{args.mode}")
    tracker.record_own()
    ids = prompt_ids()
    try:
        if args.mode in ("primary", "08b"):
            is08 = args.mode == "08b"
            model = MODEL_08B if is08 else MODEL_27B
            workloads = [w for w in args.workloads.split(",") if w]
            if is08:
                workloads = ["w3_short"]
            outdir = EV / (f"whole-engine-08b" if is08 else "whole-engine")
            outdir.mkdir(parents=True, exist_ok=True)
            runs = []
            plan = []
            for rep in range(args.reps):
                order = CONFIGS[rep % 2:] + CONFIGS[:rep % 2]
                for wl in workloads:
                    for label, kern in order:
                        plan.append((rep, wl, label, kern))
            for rep, wl, label, kern in plan:
                env = os.environ.copy()
                env.update({
                    "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
                    "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
                    "FORTHBRAIN_METAL_KERNEL": "q8opt", "FORTHBRAIN_METAL_VSUM": "optimized",
                    "FORTHBRAIN_METAL_BF16_KERNEL": "a7",
                    "B4D_REC_KERNEL": kern, "B4D_MODEL": model,
                    "B4D_PROMPT_FILE": str(PROMPT_DIR / f"27b-{wl}.ids"),
                    "B4D_BACKEND": "metal", "B4D_BF16": "auto",
                    "B4D_WORKERS": "8" if is08 else "10",
                    "B4D_BATCH": "32", "B4D_CONTEXT": "4096" if not is08 else "1024",
                    "B4D_MAX_NEW": str(args.max_new if not is08 else min(args.max_new, 24)),
                    "B4D_BF16_GROUP": "1", "B4D_GRAPH": "4",
                    "B4D_WARMUP": "1", "B4D_REUSE": "0",
                })
                t0 = time.monotonic()
                code, out = bench_pids.run_recorded([GFORTH, str(PRIMARY_DRIVER)], env=env, cwd=ROOT,
                                                    pid_dir=PID_DIR, timeout=3600,
                                                    task=f"r003g2d-{args.mode}-{wl}-{label}-r{rep}")
                wall = time.monotonic() - t0
                logp = outdir / f"{wl}-{label}-r{rep}.log"; logp.write_text(out)
                meta = next((parse_kv(ln[5:]) for ln in out.splitlines() if ln.startswith("META ")), {})
                meas = next((parse_kv(ln[9:]) for ln in out.splitlines() if ln.startswith("MEASURED ")), {})
                close = next((parse_kv(ln[6:]) for ln in out.splitlines() if ln.startswith("CLOSE ")), {})
                ok = code == 0 and bool(meas)
                rec = {"rep": rep, "workload": wl, "config": label, "rec_kernel_env": kern,
                       "exit_code": code, "wall_s": round(wall, 1), "ok": ok,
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
                print(f"[{rep}] {wl} {label} rc={code} wall={wall:.1f}s prefill={rec.get('prefill_tps')} decode={rec.get('decode_tps')} rec_fb={meas.get('rec_gate_req_fallback')}", flush=True)
            summary = {}
            for wl in workloads:
                rs = [r for r in runs if r["workload"] == wl and r["ok"]]
                by = {}
                for r in rs: by.setdefault(r["config"], []).append(r)
                entry = {}
                for cfg, rr in by.items():
                    def vals(k): return [x[k] for x in rr if x.get(k) is not None]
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
                        "rec_gate_req_total": sorted({x["measured"].get("rec_gate_req_total") for x in rr}),
                        "rec_gate_req_fallback": sorted({x["measured"].get("rec_gate_req_fallback") for x in rr}),
                        "rec_gate_req_guard": sorted({x["measured"].get("rec_gate_req_guard") for x in rr}),
                        "rec_gate_req_cert": sorted({x["measured"].get("rec_gate_req_cert") for x in rr}),
                        "rec_sig_req_total": sorted({x["measured"].get("rec_sig_req_total") for x in rr}),
                        "rec_sig_req_fallback": sorted({x["measured"].get("rec_sig_req_fallback") for x in rr}),
                        "rec_kernel": sorted({x["measured"].get("rec_kernel") for x in rr}),
                        "kv_uploads": sorted({x["measured"].get("kv_uploads") for x in rr}),
                        "kv_downloads": sorted({x["measured"].get("kv_downloads") for x in rr}),
                        "mapped_b": sorted({x["meta"].get("mapped_b") for x in rr}),
                        "copied_b": sorted({x["meta"].get("copied_b") for x in rr}),
                    }
                a, b = "g4_recinc", "g4_recopt"
                if a in entry and b in entry:
                    pa, pb = entry[a], entry[b]
                    entry["recopt_vs_recinc"] = {
                        "prefill_improvement_pct": (pb["prefill_tps_median"] / pa["prefill_tps_median"] - 1) * 100 if pa["prefill_tps_median"] else None,
                        "decode_improvement_pct": (pb["decode_tps_median"] / pa["decode_tps_median"] - 1) * 100 if pa["decode_tps_median"] else None,
                        "prefill_time_ratio_medians": pa["prefill_tps_median"] / pb["prefill_tps_median"] if pb["prefill_tps_median"] else None,
                        "decode_time_ratio_medians": pa["decode_tps_median"] / pb["decode_tps_median"] if pb["decode_tps_median"] else None,
                    }
                entry["token_agreement"] = len({x["measured"].get("ids") for x in rs}) == 1
                entry["token_ids_sample"] = next((x["measured"].get("ids") for x in rs), "")
                summary[wl] = entry
            doc = {"description": f"R003.G.2D {args.mode} whole-engine benchmark",
                   "host_before": host_conditions.snapshot(), "runs": runs, "summary": summary}
            out = Path(args.out) if args.out else (EV / ("whole-engine-bench-08b.json" if is08 else "whole-engine-bench.json"))
            out.write_text(json.dumps(doc, indent=1) + "\n")
            print("all_ok=", all(r["ok"] for r in runs), "out=", out)
        else:
            workloads = [w for w in args.workloads.split(",") if w]
            pmodel = MODEL_08B if args.paired_model == "08b" else MODEL_27B
            pworkers = "8" if args.paired_model == "08b" else "10"
            outfile = "paired-whole-engine-08b.json" if args.paired_model == "08b" else "paired-whole-engine.json"
            outdir = EV / ("paired-whole-engine-08b" if args.paired_model == "08b" else "paired-whole-engine")
            outdir.mkdir(parents=True, exist_ok=True)
            results = {}; ok_all = True
            for wl in workloads:
                env = os.environ.copy()
                env.update({"TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
                            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
                            "FORTHBRAIN_METAL_KERNEL": "q8opt", "FORTHBRAIN_METAL_VSUM": "optimized",
                            "FORTHBRAIN_METAL_BF16_KERNEL": "a7",
                            "PAIR_MODEL": pmodel,
                            "PAIR_PROMPT_FILE": str(PROMPT_DIR / f"27b-{wl}.ids"),
                            "PAIR_REPS": str(args.reps), "PAIR_MAX_NEW": str(args.paired_new),
                            "PAIR_WORKERS": pworkers})
                t0 = time.monotonic()
                code, out = bench_pids.run_recorded([GFORTH, str(PAIRED_DRIVER)], env=env, cwd=ROOT,
                                                    pid_dir=PID_DIR, timeout=3600,
                                                    task=f"r003g2d-paired-{wl}")
                wall = time.monotonic() - t0
                logp = outdir / f"{wl}.log"; logp.write_text(out)
                rows = [parse_kv(ln[5:]) for ln in out.splitlines() if ln.startswith("PAIR ")]
                by = {}
                for r in rows: by.setdefault(r["label"], []).append(r)
                inc = by.get("g4_arch", []) or by.get("g4_recinc", [])
                opt = by.get("g4_recopt", [])
                n = min(len(inc), len(opt))
                rec = {"reps": n, "incumbent": {}, "optimized": {}, "ratios": {}, "checks": {}}
                if n == 0:
                    results[wl] = {"ok": False, "exit_code": code, "log": str(logp)}
                    ok_all = False; continue
                fields = ("prefill_us", "decode_us", "gpu_exec_us", "total_us", "ttft_us", "sync_waits")
                for f in fields:
                    iv = [inc[i].get(f) for i in range(n)]
                    ov = [opt[i].get(f) for i in range(n)]
                    rec["incumbent"][f] = med(iv); rec["optimized"][f] = med(ov)
                    if f != "sync_waits":
                        ratios = [ov[i] / iv[i] for i in range(n)]
                        rec["ratios"][f] = {"median": med(ratios), "min": min(ratios), "max": max(ratios), "samples": ratios}
                rec["baseline_label"] = "g4_arch" if by.get("g4_arch") else "g4_recinc"
                new_n = med([x["new_n"] for x in inc]); dec_steps = med([x["decode_steps"] for x in inc])
                rec["new_n"], rec["decode_steps"] = new_n, dec_steps
                for phase, usec, count in (("prefill_tps", "prefill_us", new_n), ("decode_tps", "decode_us", dec_steps)):
                    iv, ov = rec["incumbent"][usec], rec["optimized"][usec]
                    rec["incumbent"][phase] = count * 1e6 / iv if iv else None
                    rec["optimized"][phase] = count * 1e6 / ov if ov else None
                    rec["ratios"][phase] = {"improvement_pct": (iv / ov - 1) * 100 if ov else None}
                rec["opt_fallback_counts"] = [x.get("rec_gate_req_fallback", 0) for x in opt]
                rec["opt_fallback_total"] = sum(x.get("rec_gate_req_fallback", 0) for x in opt)
                rec["checks"] = {
                    "token_agreement": len({x["ids"] for x in rows}) == 1,
                    "selector_effective": all(x.get("rec_kernel") == "opt" for x in opt),
                    "fallbacks_reported": all("rec_gate_req_fallback" in x for x in opt),
                }
                results[wl] = {"wall_s": round(wall, 1), "exit_code": code, "log": str(logp.relative_to(EXP)),
                               "pairs": rec, "ok": code == 0 and all(rec["checks"].values())}
                ok_all = ok_all and results[wl]["ok"]
                print("paired", wl, "ok", results[wl]["ok"], "prefill ratio", rec["ratios"]["prefill_us"]["median"], "decode ratio", rec["ratios"]["decode_us"]["median"], flush=True)
                doc = {"description": "R003.G.2D paired whole-engine check (single process per workload; adjacent alternating A/B)",
                       "results": results, "all_ok": bool(ok_all), "host_before": host_conditions.snapshot()}
                (EV / outfile).write_text(json.dumps(doc, indent=1) + "\n")
            print("PAIRED all_ok=", ok_all)
            return 0 if ok_all else 1
    finally:
        tracker.remove_own()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
