#!/usr/bin/env python3
"""R003.G.1 — Fresh, rotated, controlled baseline comparison campaign.

Engines on the same GGUF and preserved prompt token IDs:
  - cpu_r002  : native CPU R002 (best current native CPU config; B=32, BF16 auto)
  - metal_g2  : Metal graph=2 (layer-conn, Metal default)
  - metal_g3  : Metal graph=3 (rec-deltanet)
  - metal_g4  : Metal graph=4 (attn-full, strict exact attention)
Every run uses a fresh process, 2-token warmup + fb-reset, greedy sampler,
max_new=48 (47 committed decode steps), context=4096, batch=32.
Raw logs and structured evidence are written under evidence/.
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
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003g1"
PID_DIR = TMP / "pids"
PROMPT_DIR = TMP / "bench-prompts"

GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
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
    "cpu_r002": {"backend": "native", "batch": 32, "bf16": "auto", "graph": 0},
    "metal_g2": {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 2},
    "metal_g3": {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 3},
    "metal_g4": {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 4},
}
ENGINE_ORDER = ["cpu_r002", "metal_g2", "metal_g3", "metal_g4"]
WAITS_PER_FORWARD = {
    "27b": {"metal_g2": 65, "metal_g3": 17, "metal_g4": 1},
    "08b": {"metal_g2": 27, "metal_g3": 61, "metal_g4": 58},
}
EXPECTED_REC_ARENA = {"27b": 156893184, "08b": 20201472}
GRAPH_MODE_NAME = {"metal_g2": "layer-conn", "metal_g3": "rec-deltanet", "metal_g4": "attn-full"}


def compact_snapshot() -> dict:
    s = host_conditions.snapshot()
    m = s["memory"]
    return {
        "date_utc": s["date_utc"],
        "memory_available_bytes_est": m["available_bytes_est"],
        "memory_pages_free": m["pages_free"],
        "memory_pressure_free_pct": s["memory_pressure"].get("free_percentage"),
        "swap": s["swap"],
        "loadavg": s["loadavg"],
        "power_thermal": {
            "battery": s["power_thermal"]["battery"].splitlines()[0] if s["power_thermal"]["battery"] else "",
            "thermal": s["power_thermal"]["thermal"],
        },
        "gpu_activity": s["gpu_activity"],
        "busy_processes": s["busy_processes"][:12],
    }


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        idx = ln.find(prefix)
        if idx >= 0:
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


def parse_time_user_sys(text: str) -> tuple[float, float]:
    mu = re.search(r"(\d+\.\d+)\s+user", text)
    ms = re.search(r"(\d+\.\d+)\s+sys", text)
    return (float(mu.group(1)) if mu else 0.0, float(ms.group(1)) if ms else 0.0)


def load_prompt_ids() -> dict[str, dict[str, list[int]]]:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    ids27 = {k: list(v["token_ids"]) for k, v in json.loads(WORKLOADS_27B.read_text())["workloads"].items()}
    ld = json.loads(LONG_27B.read_text())
    ids27["long1200"] = list(ld["workload"]["token_ids"])
    assert {k: len(v) for k, v in ids27.items()} == {
        "w3_short": 55, "card185": 166, "long512": 547, "long1200": 1352}
    ids08d = json.loads(IDS_08B.read_text())["token_ids"]
    ids08 = {k: list(v) for k, v in ids08d.items()}
    assert {k: len(v) for k, v in ids08.items()} == {"w3_short": 55, "card185": 166, "long512": 547}
    for tag, ids_map in (("27b", ids27), ("08b", ids08)):
        for wl, ids in ids_map.items():
            (PROMPT_DIR / f"{tag}-{wl}.ids").write_text(" ".join(str(x) for x in ids) + "\n")
    return {"27b": ids27, "08b": ids08}


def run_one(tag: str, model: str, engine: str, cfg: dict, workload: str, ids_file: Path,
            rep: int, max_new: int, ctx: int, workers: int, warmup: int = 1,
            log_prefix: str = "bench", timeout_s: int = 1800) -> dict:
    pre = compact_snapshot()
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "B4D_MODEL": model,
        "B4D_PROMPT_FILE": str(ids_file),
        "B4D_BACKEND": cfg["backend"],
        "B4D_WORKERS": str(workers),
        "B4D_BATCH": str(cfg["batch"]),
        "B4D_CONTEXT": str(ctx),
        "B4D_MAX_NEW": str(max_new),
        "B4D_BF16": cfg["bf16"],
        "B4D_BF16_GROUP": "1",
        "B4D_GRAPH": str(cfg["graph"]),
        "B4D_WARMUP": str(warmup),
        "B4D_REUSE": "0",
    })
    cmd = ["/usr/bin/time", "-l", GFORTH, str(EXP / "forth/bench-driver.fs")]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=timeout_s,
        task=f"r003g1-{log_prefix}-{tag}-{engine}-{workload}-r{rep}",
    )
    wall_s = time.monotonic() - t0
    log_name = f"{log_prefix}-{tag}-{engine}-{workload}-r{rep}.log"
    (EVIDENCE / log_name).write_text(out)
    meta = parse_kv(out, "META ")
    meas = parse_kv(out, "MEASURED ")
    close = parse_kv(out, "CLOSE ")
    rss = parse_rss_bytes(out)
    user_s, sys_s = parse_time_user_sys(out)
    pf_tps = (meas["prompt_n"] / (meas["prefill_us"] / 1e6)) if meas.get("prefill_us", 0) > 0 else 0.0
    dc_tps = (meas["decode_steps"] / (meas["decode_us"] / 1e6)) if meas.get("decode_us", 0) > 0 else 0.0
    e2e_tps = (meas["gen_n"] / (meas["total_us"] / 1e6)) if meas.get("total_us", 0) > 0 else 0.0
    forward_checks = {}
    if meas and engine in WAITS_PER_FORWARD[tag]:
        eff_b = max(1, int(meas.get("eff_b", 1)))
        chunks = math.ceil(int(meas["prompt_n"]) / eff_b)
        dec_steps = int(meas.get("decode_steps", 0))
        fwd = chunks + dec_steps
        exp_wait = fwd * WAITS_PER_FORWARD[tag][engine]
        forward_checks = {
            "prefill_chunks": chunks,
            "decode_steps": dec_steps,
            "forward_calls": fwd,
            "expected_sync_waits": exp_wait,
            "actual_sync_waits": int(meas.get("sync_waits", -1)),
            "sync_waits_match": int(meas.get("sync_waits", -1)) == exp_wait,
            "waits_per_forward": WAITS_PER_FORWARD[tag][engine],
        }
    metal = cfg["backend"] == "metal"
    zc_ok = (not metal) or (
        int(meta.get("copied_b", -1)) == 0
        and int(meta.get("mapped_b", 0)) > 0
        and int(meas.get("nocopy_hits", 0)) > 0
        and int(meas.get("copy_hits", -1)) == 0
    )
    rec_arena = int(meas.get("rec_arena_b", 0))
    rec_uploads = int(meas.get("rec_state_uploads", 0))
    rec_downloads = int(meas.get("rec_state_downloads", 0))
    rec_layers = int(meas.get("rec_core_gpu_layers", 0))
    rec_fallbacks = int(meas.get("rec_cpu_fallbacks", 0))
    if engine in ("metal_g3", "metal_g4"):
        rec_ok = (
            rec_arena == EXPECTED_REC_ARENA[tag] and rec_uploads == 1 and rec_downloads == 0
            and rec_layers > 0
            and (tag != "27b" or rec_fallbacks == 0)
        )
    elif engine == "metal_g2":
        rec_ok = rec_arena == 0 and rec_uploads == 0 and rec_downloads == 0 and rec_layers == 0 and rec_fallbacks == 0
    else:
        rec_ok = True
    g4 = None
    if engine == "metal_g4":
        n_full = 6 if tag == "08b" else 16
        kv_dim = 512 if tag == "08b" else 1024
        n_gpu_blocks = 3 if tag == "08b" else 16
        eff_b = max(1, int(meas.get("eff_b", 1)))
        chunks = math.ceil(int(meas.get("prompt_n", 1)) / eff_b)
        dec_steps = int(meas.get("decode_steps", 0))
        fwd = chunks + dec_steps
        exp_kv_alloc = 2 * n_full * ctx * kv_dim * 4
        exp_kv_pop = (int(meas.get("prompt_n", 0)) + dec_steps) * kv_dim * 8
        exp_kv_writes = n_gpu_blocks * (int(meas.get("prompt_n", 0)) + dec_steps)
        exp_attn_blocks = n_gpu_blocks * fwd
        exp_fallbacks = 0 if tag == "27b" else 3 * fwd
        g4 = {
            "attn_blocks": int(meas.get("attn_blocks", -1)),
            "attn_batch_blocks": int(meas.get("attn_batch_blocks", -1)),
            "attn_fallbacks": int(meas.get("attn_fallbacks", -1)),
            "kv_writes": int(meas.get("kv_writes", -1)),
            "kv_alloc_b": int(meas.get("kv_alloc_b", -1)),
            "kv_populated_b": int(meas.get("kv_populated_b", -1)),
            "kv_scratch_b": int(meas.get("kv_scratch_b", -1)),
            "expected_kv_alloc_b": exp_kv_alloc,
            "expected_kv_populated_b": exp_kv_pop,
            "expected_kv_writes": exp_kv_writes,
            "expected_attn_blocks": exp_attn_blocks,
            "expected_attn_fallbacks": exp_fallbacks,
            "ok": (
                int(meas.get("kv_alloc_b", -1)) == exp_kv_alloc
                and int(meas.get("kv_populated_b", -1)) == exp_kv_pop
                and int(meas.get("kv_writes", -1)) == exp_kv_writes
                and int(meas.get("attn_blocks", -1)) == exp_attn_blocks
                and int(meas.get("attn_fallbacks", -1)) == exp_fallbacks
            ),
        }
    expected_graph = GRAPH_MODE_NAME.get(engine)
    graph_ok = (not metal) or (meta.get("graph") == expected_graph)
    fastpath = {
        "arith_probe_ok": (not metal) or int(meas.get("arith_ok", 0)) == 1,
        "zero_copy_ok": bool(zc_ok),
        "cpu_q8_calls_zero": (not metal) or int(meas.get("cpu_q8_calls", -1)) == 0,
        "rec_core_layers": rec_layers,
        "rec_cpu_fallbacks": rec_fallbacks,
        "rec_state_uploads": rec_uploads,
        "rec_state_downloads": rec_downloads,
        "rec_arena_b": rec_arena,
        "recurrent_fastpath_ok": bool(rec_ok),
        "graph_mode_ok": bool(graph_ok),
        "g4": g4,
    }
    post = compact_snapshot()
    ok = (
        code == 0
        and bool(meas)
        and close.get("live_bufs", -1) == 0
        and close.get("live_grps", -1) == 0
        and (not forward_checks or forward_checks.get("sync_waits_match", False))
        and bool(fastpath["recurrent_fastpath_ok"])
        and bool(fastpath["arith_probe_ok"])
        and bool(fastpath["zero_copy_ok"])
        and bool(fastpath["cpu_q8_calls_zero"])
        and bool(fastpath["graph_mode_ok"])
        and (g4 is None or bool(g4["ok"]))
    )
    return {
        "model": tag,
        "engine": engine,
        "workload": workload,
        "rep": rep,
        "warmup": warmup,
        "exit_code": code,
        "process_wall_s": round(wall_s, 3),
        "process_user_s": user_s,
        "process_sys_s": sys_s,
        "peak_rss_bytes": rss,
        "host_pre": pre,
        "host_post": post,
        "log_file": log_name,
        "meta": meta,
        "measured": meas,
        "close": close,
        "prefill_tps": round(pf_tps, 3),
        "decode_tps": round(dc_tps, 3),
        "e2e_gen_tps": round(e2e_tps, 4),
        "waits_check": forward_checks,
        "zero_copy": bool(zc_ok) if metal else None,
        "fastpath": fastpath,
        "ok": bool(ok),
    }


def save_progress(tag: str, doc: dict) -> None:
    (EVIDENCE / f"bench-{tag}-raw.json").write_text(json.dumps(doc, indent=2) + "\n")


def run_suite(tag: str, model: str, workload_plan: list[tuple[str, int]],
              ids_map: dict[str, list[int]], workers: int, max_new: int = 48,
              ctx: int = 4096, log_prefix: str = "bench") -> dict:
    host_before = compact_snapshot()
    host_hw = host_conditions.hardware_info()
    runs = []
    doc = {
        "model": tag,
        "model_path": model,
        "workers": workers,
        "context": ctx,
        "max_new": max_new,
        "hardware": host_hw,
        "host_before": host_before,
        "host_after": None,
        "prompt_lengths": {wl: len(ids_map[wl]) for wl, _ in workload_plan},
        "token_agreement": {},
        "runs": runs,
    }
    for wl, reps in workload_plan:
        ids_file = PROMPT_DIR / f"{tag}-{wl}.ids"
        # For long1200 context-scaling runs, rotate only the two long-context
        # Metal modes that explain graph=3 vs graph=4 scaling; all primary
        # workloads rotate the full four-engine set.
        engine_names = ["metal_g3", "metal_g4"] if wl == "long1200" else ENGINE_ORDER
        for r in range(1, reps + 1):
            rot = engine_names[(r - 1) % len(engine_names):] + engine_names[:(r - 1) % len(engine_names)]
            for eng_name in rot:
                cfg = ENGINES[eng_name]
                rec = run_one(tag, model, eng_name, cfg, wl, ids_file, r, max_new, ctx, workers, warmup=1, log_prefix=log_prefix)
                runs.append(rec)
                m = rec["measured"]
                wc = rec.get("waits_check") or {}
                print(f"[{tag}] {wl:8s} r{r} {eng_name:10s} pf={rec['prefill_tps']:6.2f} dc={rec['decode_tps']:5.2f} "
                      f"ttft={m.get('ttft_us',0)/1e3:7.1f}ms total={m.get('total_us',0)/1e6:6.2f}s "
                      f"waits={m.get('sync_waits',0)}/{wc.get('expected_sync_waits',0)} "
                      f"rec_fb={m.get('rec_cpu_fallbacks',0)} attn_b={m.get('attn_blocks',0)} "
                      f"attn_fb={m.get('attn_fallbacks',0)} ok={rec['ok']}", flush=True)
                save_progress(tag, doc)
    doc["host_after"] = compact_snapshot()
    for wl, _ in workload_plan:
        wl_runs = [x for x in runs if x["workload"] == wl and x["ok"]]
        ids_set = {tuple(x["measured"].get("ids", [])) for x in wl_runs}
        doc["token_agreement"][wl] = {
            "unique_outputs": len(ids_set),
            "run_count": len(wl_runs),
            "match": len(ids_set) == 1,
            "ids": list(next(iter(ids_set))) if ids_set else [],
        }
    save_progress(tag, doc)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["08b", "27b"], choices=["08b", "27b"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--long-reps", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--log-prefix", default="bench")
    args = ap.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    ids = load_prompt_ids()
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g1-baseline")
    tracker.record_own()
    try:
        if "08b" in args.models:
            res08 = run_suite("08b", MODEL_08B,
                              [("w3_short", args.reps), ("card185", args.reps), ("long512", args.reps)],
                              ids["08b"], workers=8, max_new=args.max_new, log_prefix=args.log_prefix)
            if not all(v["match"] for v in res08["token_agreement"].values()):
                print("ERROR: 0.8B token agreement failed")
                return 1
            if not all(r["ok"] for r in res08["runs"]):
                print("ERROR: 0.8B run failure:", [r["log_file"] for r in res08["runs"] if not r["ok"]])
                return 1
        if "27b" in args.models:
            res27 = run_suite("27b", MODEL_27B,
                              [("w3_short", args.reps), ("card185", args.reps),
                               ("long512", args.reps), ("long1200", args.long_reps)],
                              ids["27b"], workers=10, max_new=args.max_new, log_prefix=args.log_prefix)
            if not all(v["match"] for v in res27["token_agreement"].values()):
                print("ERROR: 27B token agreement failed")
                return 1
            if not all(r["ok"] for r in res27["runs"]):
                print("ERROR: 27B run failure:", [r["log_file"] for r in res27["runs"] if not r["ok"]])
                return 1
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    print(f"BENCH_DONE no_owned_remain={no_owned}", flush=True)
    return 0 if no_owned else 1


if __name__ == "__main__":
    sys.exit(main())
