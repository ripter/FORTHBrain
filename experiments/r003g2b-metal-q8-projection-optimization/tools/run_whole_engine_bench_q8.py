#!/usr/bin/env python3
"""R003.G.2B Milestone 7.2 — whole-engine 27B / 0.8B benchmark orchestrator
(q8 projection incumbent `opt` vs optimized `q8opt`; graph=4 uses optimized exact vsum).

Primary controlled comparison: Metal graph=4 with original vsum (incumbent)
versus graph=4 with optimized vsum, using identical prompt IDs, context
allocation, sampling, model, batch, workers and BF16/Q8 selectors, rotated
across three repetitions for all four 27B workloads (55/166/547/1352 prompt
tokens, 48 new tokens, 47 committed decode steps).

Secondary fresh comparison points: native CPU R002, Metal graph=2, Metal
graph=3 on 55/166/547-token 27B workloads (one rep each), and a bounded 0.8B
comparison across all five configurations.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence" / "bench-whole"
TMP = ROOT / "build/tmp/r003g2b"
PID_DIR = TMP / "pids"
PROMPT_DIR = TMP / "bench-prompts"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
DRIVER = EXP / "forth/bench-driver-q8.fs"
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
WORKLOADS_27B = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"
LONG_27B = ROOT / "experiments/r003f2-metal-tiled-prefill/evidence/bench-27b-long-raw.json"
IDS_08B = ROOT / "experiments/r003f3b-metal-bf16-projections/evidence/bench-08b-raw.json"

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)
spec_hc = importlib.util.spec_from_file_location("host_conditions", EXP / "tools/host_conditions.py")
host_conditions = importlib.util.module_from_spec(spec_hc)
assert spec_hc.loader
spec_hc.loader.exec_module(host_conditions)

ENGINES = {
    "metal_g2_inc": {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 2, "kernel": "opt", "vsum": None},
    "metal_g2_q8opt": {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 2, "kernel": "q8opt", "vsum": None},
    "metal_g4_inc": {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 4, "kernel": "opt", "vsum": "optimized"},
    "metal_g4_q8opt": {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 4, "kernel": "q8opt", "vsum": "optimized"},
}
GRAPH_NAME = {
    "metal_g2_inc": "layer-conn",
    "metal_g2_q8opt": "layer-conn",
    "metal_g4_inc": "attn-full",
    "metal_g4_q8opt": "attn-full",
}

def load_prompt_ids():
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    ids27 = {k: list(v["token_ids"]) for k, v in json.loads(WORKLOADS_27B.read_text())["workloads"].items()}
    ld = json.loads(LONG_27B.read_text())
    ids27["long1200"] = list(ld["workload"]["token_ids"])
    assert {k: len(v) for k, v in ids27.items()} == {
        "w3_short": 55, "card185": 166, "long512": 547, "long1200": 1352}
    ids08d = json.loads(IDS_08B.read_text())["token_ids"]
    ids08 = {k: list(v) for k, v in ids08d.items()}
    assert {k: len(v) for k, v in ids08.items()} == {"w3_short": 55, "card185": 166, "long512": 547}
    for tag, mp in (("27b", ids27), ("08b", ids08)):
        for wl, ids in mp.items():
            (PROMPT_DIR / f"{tag}-{wl}.ids").write_text(" ".join(str(x) for x in ids) + "\n")
    return {"27b": ids27, "08b": ids08}


def compact_snapshot() -> dict:
    s = host_conditions.snapshot()
    return {
        "date_utc": s["date_utc"],
        "memory_available_bytes_est": s["memory"]["available_bytes_est"],
        "pages_free": s["memory"]["pages_free"],
        "memory_pressure_free_pct": s["memory_pressure"].get("free_percentage"),
        "swap_used_mib": s["swap"].get("used_mib"),
        "swap_total_mib": s["swap"].get("total_mib"),
        "load1": s["loadavg"].get("load1"),
        "load5": s["loadavg"].get("load5"),
        "load15": s["loadavg"].get("load15"),
        "power_battery": (s["power_thermal"].get("battery") or "").splitlines()[0] if s["power_thermal"].get("battery") else "",
        "power_thermal": s["power_thermal"].get("thermal"),
        "gpu_activity": s.get("gpu_activity"),
        "busy_processes": s.get("busy_processes", [])[:10],
    }


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        idx = ln.find(prefix)
        if idx < 0:
            continue
        out = {}
        for tok in ln[idx + len(prefix):].strip().split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k == "ids":
                out[k] = [int(x) for x in v.split(",") if x]
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    out[k] = v
        return out
    return {}


def parse_rss_bytes(text: str) -> int:
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    return int(m.group(1)) if m else 0


def parse_time_user_sys(text: str):
    mu = re.search(r"(\d+\.\d+)\s+user", text)
    ms = re.search(r"(\d+\.\d+)\s+sys", text)
    return (float(mu.group(1)) if mu else 0.0, float(ms.group(1)) if ms else 0.0)


def run_one(tag: str, model: str, engine: str, workload: str, ids_file: Path,
            rep: int, workers: int, max_new: int, ctx: int, warmup: int = 1,
            timeout_s: int = 900) -> dict:
    cfg = ENGINES[engine]
    pre = compact_snapshot()
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "B4D_MODEL": model, "B4D_PROMPT_FILE": str(ids_file),
        "B4D_BACKEND": cfg["backend"], "B4D_WORKERS": str(workers),
        "B4D_BATCH": str(cfg["batch"]), "B4D_CONTEXT": str(ctx),
        "B4D_MAX_NEW": str(max_new), "B4D_BF16": cfg["bf16"],
        "B4D_BF16_GROUP": "1", "B4D_GRAPH": str(cfg["graph"]),
        "B4D_WARMUP": str(warmup), "B4D_REUSE": "0",
    })
    if cfg["vsum"] is not None:
        env["FORTHBRAIN_METAL_VSUM"] = cfg["vsum"]
    if cfg.get("kernel") is not None:
        env["FORTHBRAIN_METAL_KERNEL"] = cfg["kernel"]
    cmd = ["/usr/bin/time", "-l", GFORTH, str(DRIVER)]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=timeout_s,
        task=f"r003g2b-bench-{tag}-{engine}-{workload}-r{rep}")
    wall_s = time.monotonic() - t0
    log_name = f"{tag}-{workload}-{engine}-r{rep}.log"
    (EV / log_name).write_text(out)
    meta = parse_kv(out, "META ")
    meas = parse_kv(out, "MEASURED ")
    close = parse_kv(out, "CLOSE ")
    rss = parse_rss_bytes(out)
    user_s, sys_s = parse_time_user_sys(out)
    pf_tps = (meas["new_n"] / (meas["prefill_us"] / 1e6)) if meas.get("prefill_us", 0) > 0 else 0.0
    if meas.get("prefill_us", 0) == 0 and meas.get("prompt_n", 0) > meas.get("reused_n", 0):
        pf_tps = 0.0
    dc_tps = (meas["decode_steps"] / (meas["decode_us"] / 1e6)) if meas.get("decode_us", 0) > 0 else 0.0
    e2e_tps = (meas["gen_n"] / (meas["total_us"] / 1e6)) if meas.get("total_us", 0) > 0 else 0.0
    post = compact_snapshot()
    eff_b = max(1, int(meas.get("eff_b", 1)))
    prompt_n = int(meas.get("prompt_n", 0))
    dec_steps = int(meas.get("decode_steps", 0))
    chunks = math.ceil(prompt_n / eff_b) if prompt_n else 0
    fwd = chunks + dec_steps
    checks = {
        "graph_ok": meta.get("graph") == GRAPH_NAME[engine],
        "close_ok": close.get("live_bufs", -1) == 0 and close.get("live_grps", -1) == 0,
        "decode_steps_ok": dec_steps == max(0, int(meas.get("gen_n", 0)) - 1),
        "warmup_reset_ok": out.count("MEASURED ") == 1,
        "zero_copy_ok": (meta.get("copied_b") == 0 and meta.get("mapped_b", 0) > 0),
        "cpu_q8_zero": meas.get("cpu_q8_calls") == 0,
    }
    want_kernel = cfg["kernel"]
    if want_kernel == "q8opt":
        checks.update({
            "kernel_selector_ok": meta.get("kernel") == "q8opt",
            "q8_decode_effective_ok": meta.get("q8_decode") == "s32_r1_u16",
            "q8_gemm_effective_ok": str(meta.get("q8_gemm", "")).startswith("r4_b8(B32,M>=1024,K>=4096)"),
            "q8_decode_calls_positive": meas.get("q8_decode_calls", 0) > 0,
            "q8_fallbacks_zero": meas.get("q8_fallbacks", -1) == 0,
            "q8_r4b4_calls_positive": meas.get("q8_r4b4_calls", 0) > 0,
        })
        if tag == "27b":
            checks["q8_r4b8_calls_positive"] = meas.get("q8_r4b8_calls", 0) > 0
        else:
            checks["q8_r4b8_calls_zero_08b"] = meas.get("q8_r4b8_calls", -1) == 0
    else:
        checks.update({
            "kernel_selector_ok": meta.get("kernel") == "opt",
            "q8_decode_effective_ok": meta.get("q8_decode") == "incumbent-opt-dispatch",
            "q8_gemm_effective_ok": meta.get("q8_gemm") == "r2_b8/r4_b4(opt-dispatch)",
            "q8opt_counters_zero": all(meas.get(k, -1) == 0 for k in
                ("q8_decode_calls", "q8_r2b8_calls", "q8_r4b4_calls",
                 "q8_r4b8_calls", "q8_fallbacks")),
        })
    if engine.startswith("metal_g4"):
        n_full_gpu = 16 if tag == "27b" else 3
        expected_blocks = n_full_gpu * fwd
        want_vsum = "optimized"
        checks.update({
            "vsum_kernel_ok": meas.get("vsum_kernel") == want_vsum,
            "vsum_selector_ok": meas.get("vsum_selector") == want_vsum,
            "vsum_calls_ok": (meas.get("vsum_opt_calls", -1) == expected_blocks and
                              meas.get("vsum_inc_calls", -1) == 0 and
                              meas.get("vsum_fallbacks", -1) == 0),
            "attn_blocks_ok": meas.get("attn_blocks") == expected_blocks,
            "kv_upload_zero": meas.get("kv_upload_b") == 0,
            "kv_download_zero": meas.get("kv_download_b") == 0,
            "meta_vsum_ok": meta.get("vsum") == want_vsum and meta.get("vsum_selector") == want_vsum,
        })
        if tag == "27b":
            checks.update({
                "attn_fallbacks_zero": meas.get("attn_fallbacks") == 0,
                "sync_waits_one_per_forward": meas.get("sync_waits") == fwd,
                "waits_per_forward": (meas.get("sync_waits", 0) / fwd) if fwd else None,
            })
    else:
        checks["graph2_sync_waits_positive"] = meas.get("sync_waits", 0) > 0
    ok = code == 0 and bool(meas) and bool(meta) and all(checks.values())
    return {
        "model": tag, "engine": engine, "workload": workload, "rep": rep,
        "warmup": warmup, "exit_code": code, "process_wall_s": round(wall_s, 3),
        "process_user_s": user_s, "process_sys_s": sys_s,
        "peak_rss_bytes": rss, "log_file": log_name,
        "meta": meta, "measured": meas, "close": close,
        "prefill_tps": round(pf_tps, 4),
        "decode_tps": round(dc_tps, 4),
        "e2e_gen_tps": round(e2e_tps, 4),
        "ttft_ms": round(meas.get("ttft_us", 0) / 1000.0, 3),
        "e2e_ms": round(meas.get("total_us", 0) / 1000.0, 3),
        "prefill_ms": round(meas.get("prefill_us", 0) / 1000.0, 3),
        "decode_ms": round(meas.get("decode_us", 0) / 1000.0, 3),
        "gpu_exec_ms": round(meas.get("gpu_exec_us", 0) / 1000.0, 3),
        "sync_waits": meas.get("sync_waits", 0),
        "forward_calls": fwd,
        "waits_per_forward": (meas.get("sync_waits", 0) / fwd) if fwd else None,
        "checks": checks, "ok": bool(ok),
        "host_pre": pre, "host_post": post,
    }


def save(doc: dict, outpath: Path):
    doc["summary"] = summarize(doc["runs"])
    doc["all_ok"] = all(r["ok"] for r in doc["runs"]) and all(
        v["match"] for v in doc["token_agreement"].values())
    outpath.write_text(json.dumps(doc, indent=2) + "\n")


def summarize(runs: list[dict]) -> dict:
    out = {}
    for r in runs:
        key = f"{r['model']}/{r['workload']}/{r['engine']}"
        blk = out.setdefault(key, {"prefill_tps": [], "decode_tps": [], "ttft_ms": [],
                                   "e2e_ms": [], "gpu_exec_ms": [], "sync_waits": [],
                                   "runs": 0})
        blk["runs"] += 1
        for f in ("prefill_tps", "decode_tps", "ttft_ms", "e2e_ms", "gpu_exec_ms", "sync_waits"):
            blk[f].append(r[f])
    for key, blk in out.items():
        for f in ("prefill_tps", "decode_tps", "ttft_ms", "e2e_ms", "gpu_exec_ms", "sync_waits"):
            vals = sorted(blk[f])
            blk[f] = {
                "median": vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2,
                "min": vals[0], "max": vals[-1], "samples": vals,
            }
    return out


def update_token_agreement(doc: dict):
    for tag in ("27b", "08b"):
        wls = sorted({r["workload"] for r in doc["runs"] if r["model"] == tag})
        for wl in wls:
            rs = [r for r in doc["runs"] if r["model"] == tag and r["workload"] == wl and r["ok"]]
            if not rs:
                doc["token_agreement"][f"{tag}/{wl}"] = {"match": False, "unique_outputs": 0, "runs": 0}
                continue
            ids_set = {tuple(r["measured"].get("ids", [])) for r in rs}
            engines = sorted({r["engine"] for r in rs})
            doc["token_agreement"][f"{tag}/{wl}"] = {
                "match": len(ids_set) == 1, "unique_outputs": len(ids_set),
                "runs": len(rs), "engines": engines,
                "ids_len": len(next(iter(ids_set))) if ids_set else 0,
            }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all",
                    choices=["all", "27b-primary", "08b"])
    ap.add_argument("--reps-primary", type=int, default=3)
    ap.add_argument("--long-reps", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--out", default=str(EXP / "evidence" / "whole-engine-bench.json"))
    ap.add_argument("--workloads", default=None,
                    help="optional comma-separated workload subset for resume/debug")
    ap.add_argument("--engines", default=None,
                    help="optional comma-separated engine subset")
    args = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    ids = load_prompt_ids()
    outpath = Path(args.out)
    doc = json.loads(outpath.read_text()) if outpath.exists() else {}
    doc.setdefault("description",
                   "R003.G.2B whole-engine benchmark: 27B graph=2/graph=4 incumbent opt vs q8opt (graph=4 optimized vsum), rotated primary reps; bounded 0.8B comparison")
    doc.setdefault("host_before", compact_snapshot())
    doc.setdefault("runs", [])
    doc.setdefault("token_agreement", {})
    want_wl = set(args.workloads.split(",")) if args.workloads else None
    want_eng = set(args.engines.split(",")) if args.engines else None
    eng27 = ["metal_g2_inc", "metal_g2_q8opt", "metal_g4_inc", "metal_g4_q8opt"]
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g2b-whole-engine")
    tracker.record_own()
    def do_run(tag, model, eng, wl, rep, workers, max_new, ctx):
        if want_wl and wl not in want_wl:
            return
        if want_eng and eng not in want_eng:
            return
        rec = run_one(tag, model, eng, wl, PROMPT_DIR / f"{tag}-{wl}.ids",
                      rep, workers, max_new, ctx)
        doc["runs"].append(rec)
        update_token_agreement(doc)
        save(doc, outpath)
        print(f"[{tag}] {wl:8s} r{rep} {eng:16s} pf={rec['prefill_tps']:6.2f} "
              f"dc={rec['decode_tps']:5.2f} ttft={rec['ttft_ms']:7.1f}ms "
              f"e2e={rec['e2e_ms']/1000:6.2f}s gpu={rec['gpu_exec_ms']/1000:6.2f}s "
              f"waits={rec['sync_waits']} ok={rec['ok']} wall={rec['process_wall_s']:.1f}s",
              flush=True)
    try:
        if args.suite in ("all", "27b-primary"):
            plan = [("w3_short", args.reps_primary), ("card185", args.reps_primary),
                    ("long512", args.reps_primary), ("long1200", args.long_reps)]
            for wl, reps in plan:
                for r in range(1, reps + 1):
                    shift = (r - 1) % len(eng27)
                    order = eng27[shift:] + eng27[:shift]
                    for eng in order:
                        do_run("27b", MODEL_27B, eng, wl, r, 10, args.max_new, 4096)
        if args.suite in ("all", "08b"):
            for wl in ("w3_short", "card185", "long512"):
                for r in (1, 2):
                    shift = (r - 1) % len(eng27)
                    order = eng27[shift:] + eng27[:shift]
                    for eng in order:
                        do_run("08b", MODEL_08B, eng, wl, r, 8, args.max_new, 4096)
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    doc["host_after"] = compact_snapshot()
    doc["no_owned_remain"] = bool(no_owned)
    save(doc, outpath)
    print(f"WHOLE_ENGINE_BENCH all_ok={doc['all_ok']} runs={len(doc['runs'])} no_owned={no_owned}")
    return 0 if doc["all_ok"] and no_owned else 1


if __name__ == "__main__":
    raise SystemExit(main())
