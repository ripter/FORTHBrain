#!/usr/bin/env python3
"""R003.F.4D — Rotated sequential whole-model benchmark campaign (CPU R002, graph=3, graph=4).

Sequential, bounded campaign on Apple M3 Max comparing:
  - cpu_r002  : native CPU R002 (nw=10/8, B=32)
  - metal_g3  : Metal graph=3 (rec-deltanet, bf16=auto)
  - metal_g4  : Metal graph=4 (attn-full, bf16=auto; strict exact attention)

Every run records raw log + /usr/bin/time -l output under evidence/.
Prompts are preserved token IDs (27B: 55/166/547/1352; 0.8B: 55/166/547).
Three rotated sequential reps per workload/model; cold vs warm card185 runs
recorded separately. PID ownership under build/tmp/r003f4d/pids via
tools/bench-pids.py. No overlapping large-model processes.
"""
from __future__ import annotations

import argparse
import ast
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
TMP = ROOT / "build/tmp/r003f4d"
PID_DIR = TMP / "pids"
PROMPT_DIR = TMP / "bench-prompts"

GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
R003E_WORKLOADS = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"
R003F2_LONG = ROOT / "experiments/r003f2-metal-tiled-prefill/evidence/bench-27b-long-raw.json"

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)

ENGINES = [
    ("cpu_r002", {"backend": "native", "batch": 32, "bf16": "auto", "graph": 0}),
    ("metal_g3", {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 3}),
    ("metal_g4", {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 4}),
]

# Qualified sync waits per forward call (prefill batch or decode step)
WAITS_PER_CALL = {
    "27b": {"metal_g3": 17, "metal_g4": 1},
    "08b": {"metal_g3": 61, "metal_g4": 58},
}


def host_snap() -> dict:
    snap = {}
    for k, cmd in [
        ("date_utc", ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]),
        ("swap", ["sysctl", "vm.swapusage"]),
        ("pressure", ["memory_pressure", "-Q"]),
        ("loadavg", ["sysctl", "vm.loadavg"]),
    ]:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        snap[k] = p.stdout.strip()
    p = subprocess.run(["ps", "-axo", "pid,pcpu,rss,comm"], capture_output=True, text=True, timeout=15)
    busy = []
    for ln in p.stdout.splitlines()[1:]:
        parts = ln.split(None, 3)
        if len(parts) < 4:
            continue
        pid, cpu, rss, comm = parts
        try:
            cpuf = float(cpu)
        except ValueError:
            continue
        if cpuf > 10.0 or any(t in comm for t in ("llama-server", "ollama", "mlx", "acestep")):
            busy.append({"pid": int(pid), "cpu_pct": cpuf, "rss_kb": int(rss), "comm": comm})
    snap["busy_procs"] = busy
    return snap


def parse_rss_bytes(text: str) -> int:
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    return int(m.group(1)) if m else 0


def parse_time_user_sys(text: str) -> tuple[float, float]:
    mu = re.search(r"(\d+\.\d+)\s+user", text)
    ms = re.search(r"(\d+\.\d+)\s+sys", text)
    return (float(mu.group(1)) if mu else 0.0, float(ms.group(1)) if ms else 0.0)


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


def load_27b_ids() -> dict[str, list[int]]:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    w = json.loads(R003E_WORKLOADS.read_text())["workloads"]
    ids_map = {k: v["token_ids"] for k, v in w.items()}
    ld = json.loads(R003F2_LONG.read_text())
    ids_map["long1200"] = ld["workload"]["token_ids"]
    assert len(ids_map["long1200"]) == 1352, f"unexpected long1200 len={len(ids_map['long1200'])}"
    for k, ids in ids_map.items():
        (PROMPT_DIR / f"27b-{k}.ids").write_text(" ".join(str(x) for x in ids) + "\n")
    return ids_map


def tokenize_08b(workloads: list[str]) -> dict[str, list[int]]:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    r003e_py = (ROOT / "experiments/r003e-metal-qwen27b/tools/run_27b_benchmark.py").read_text()
    tree = ast.parse(r003e_py)
    texts = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "WORKLOAD_TEXTS":
                    texts = ast.literal_eval(node.value)
    assert texts is not None, "WORKLOAD_TEXTS not found"
    lines = [
        f'require {ROOT}/forthbrain.fs',
        f's" {MODEL_08B}" 4096 fb-load',
        "Create tbuf 8192 cells allot",
        ": tok-one ( pa pu na nu -- )",
        "  { pa pu na nu | fa fn cnt }",
        "  pa pu slurp-file to fn to fa",
        "  fa fn tbuf 8192 fb-tokenize to cnt",
        '  ." TOK " na nu type space cnt 0 .r space',
        "  cnt 0 ?do i if [char] , emit then tbuf i cells + @ 0 .r loop cr",
        "  fa free throw ;",
    ]
    for w in workloads:
        tp = PROMPT_DIR / f"08b-{w}.txt"
        tp.write_text(texts[w])
        lines.append(f's" {tp}" s" {w}" tok-one')
    lines.append("fb-close bye")
    sc = TMP / "tok-08b.fs"
    sc.write_text("\n".join(lines) + "\n")
    env = os.environ.copy()
    env.update({"TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"), "FORTHBRAIN_LIBDIR": str(ROOT / "build")})
    code, out = bench_pids.run_recorded([GFORTH, str(sc)], env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=120, task="r003f4d-tok08b")
    assert code == 0, out[-800:]
    ids_map = {}
    for ln in out.splitlines():
        if ln.startswith("TOK "):
            parts = ln.split()
            ids = [int(x) for x in parts[3].split(",") if x]
            ids_map[parts[1]] = ids
            (PROMPT_DIR / f"08b-{parts[1]}.ids").write_text(" ".join(str(x) for x in ids) + "\n")
    return ids_map


def run_one(tag: str, model: str, engine: str, cfg: dict, workload: str, ids_file: Path,
            rep: int, max_new: int, ctx: int, workers: int, warmup: int = 1,
            log_prefix: str = "bench", timeout_s: int = 1200) -> dict:
    pre = host_snap()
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
        task=f"r003f4d-{log_prefix}-{tag}-{engine}-{workload}-r{rep}",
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
    forward_checks = {}
    if meas and engine in WAITS_PER_CALL[tag]:
        eff_b = max(1, int(meas.get("eff_b", 1)))
        chunks = math.ceil(int(meas["prompt_n"]) / eff_b)
        dec_steps = int(meas.get("decode_steps", 0))
        fwd = chunks + dec_steps
        exp_wait = fwd * WAITS_PER_CALL[tag][engine]
        forward_checks = {
            "prefill_chunks": chunks,
            "decode_steps": dec_steps,
            "forward_calls": fwd,
            "expected_sync_waits": exp_wait,
            "actual_sync_waits": int(meas.get("sync_waits", -1)),
            "sync_waits_match": int(meas["sync_waits"]) == exp_wait,
            "waits_per_forward": WAITS_PER_CALL[tag][engine],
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
    expected_rec_arena = {"27b": 156893184, "08b": 20201472}[tag]
    if engine in ("metal_g3", "metal_g4"):
        rec_ok = (
            rec_arena == expected_rec_arena and rec_uploads == 1 and rec_downloads == 0
            and rec_layers > 0
            and (tag != "27b" or rec_fallbacks == 0)
        )
    else:
        rec_ok = rec_arena == 0 and rec_uploads == 0 and rec_downloads == 0 and rec_layers == 0 and rec_fallbacks == 0
    g4 = None
    if engine == "metal_g4":
        n_full = 6 if tag == "08b" else 16
        kv_dim = 512 if tag == "08b" else 1024
        n_gpu_blocks = 3 if tag == "08b" else 16
        chunks = math.ceil(int(meas.get("prompt_n", 1)) / max(1, int(meas.get("eff_b", 1))))
        dec_steps = int(meas.get("decode_steps", 0))
        fwd = chunks + dec_steps
        exp_kv_alloc = 2 * n_full * ctx * kv_dim * 4
        exp_kv_pop = (int(meas.get("prompt_n", 0)) + dec_steps) * kv_dim * 8
        exp_kv_writes = n_gpu_blocks * (int(meas.get("prompt_n", 0)) + dec_steps)
        exp_attn_blocks = n_gpu_blocks * fwd
        g4 = {
            "attn_blocks": int(meas.get("attn_blocks", -1)),
            "attn_batch_blocks": int(meas.get("attn_batch_blocks", -1)),
            "attn_fallbacks": int(meas.get("attn_fallbacks", -1)),
            "kv_writes": int(meas.get("kv_writes", -1)),
            "kv_alloc_b": int(meas.get("kv_alloc_b", -1)),
            "kv_populated_b": int(meas.get("kv_populated_b", -1)),
            "expected_kv_alloc_b": exp_kv_alloc,
            "expected_kv_populated_b": exp_kv_pop,
            "expected_kv_writes": exp_kv_writes,
            "expected_attn_blocks": exp_attn_blocks,
            "kv_alloc_ok": int(meas.get("kv_alloc_b", -1)) == exp_kv_alloc,
            "kv_populated_ok": int(meas.get("kv_populated_b", -1)) == exp_kv_pop,
            "kv_writes_ok": int(meas.get("kv_writes", -1)) == exp_kv_writes,
            "attn_blocks_ok": int(meas.get("attn_blocks", -1)) == exp_attn_blocks,
            "fallbacks_zero": int(meas.get("attn_fallbacks", -1)) == 0,
            "fallbacks_expected_by_cpu_blocks": int(meas.get("attn_fallbacks", -1)) == (0 if tag == "27b" else 3 * fwd),
            "ok": (
                int(meas.get("kv_alloc_b", -1)) == exp_kv_alloc
                and int(meas.get("kv_populated_b", -1)) == exp_kv_pop
                and int(meas.get("kv_writes", -1)) == exp_kv_writes
                and int(meas.get("attn_blocks", -1)) == exp_attn_blocks
                and (tag != "27b" or int(meas.get("attn_fallbacks", -1)) == 0)
            ),
        }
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
        "g4": g4,
    }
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
        "log_file": log_name,
        "meta": meta,
        "measured": meas,
        "close": close,
        "prefill_tps": round(pf_tps, 3),
        "decode_tps": round(dc_tps, 3),
        "waits_check": forward_checks,
        "zero_copy": bool(zc_ok) if metal else None,
        "fastpath": fastpath,
        "ok": (
            code == 0
            and bool(meas)
            and close.get("live_bufs", -1) == 0
            and close.get("live_grps", -1) == 0
            and (not forward_checks or forward_checks.get("sync_waits_match", False))
            and bool(fastpath["recurrent_fastpath_ok"])
            and bool(fastpath["arith_probe_ok"])
            and bool(fastpath["zero_copy_ok"])
            and bool(fastpath["cpu_q8_calls_zero"])
            and (g4 is None or bool(g4["ok"]))
        ),
    }


def run_suite(tag: str, model: str, workload_plan: list[tuple[str, int, list]],
              ids_map: dict[str, list[int]], workers: int, max_new: int = 48, ctx: int = 4096) -> dict:
    host_before = host_snap()
    runs = []
    for wl, reps, engines in workload_plan:
        ids_file = PROMPT_DIR / f"{tag}-{wl}.ids"
        for r in range(1, reps + 1):
            rot = engines[(r - 1) % len(engines):] + engines[:(r - 1) % len(engines)]
            for eng_name, cfg in rot:
                rec = run_one(tag, model, eng_name, cfg, wl, ids_file, r, max_new, ctx, workers, warmup=1)
                runs.append(rec)
                m = rec["measured"]
                wc = rec.get("waits_check") or {}
                print(f"[{tag}] {wl:8s} r{r} {eng_name:10s} pf={rec['prefill_tps']:6.2f} dc={rec['decode_tps']:5.2f} "
                      f"ttft={m.get('ttft_us',0)/1e3:7.1f}ms total={m.get('total_us',0)/1e6:6.2f}s "
                      f"waits={m.get('sync_waits',0)}/{wc.get('expected_sync_waits',0)} "
                      f"rec_fb={m.get('rec_cpu_fallbacks',0)} attn_b={m.get('attn_blocks',0)} "
                      f"attn_fb={m.get('attn_fallbacks',0)} ok={rec['ok']}", flush=True)

    cold_warm = None

    host_after = host_snap()
    token_checks = {}
    for wl, _, _ in workload_plan:
        wl_runs = [x for x in runs if x["workload"] == wl and x["ok"]]
        ids_set = {tuple(x["measured"].get("ids", [])) for x in wl_runs}
        token_checks[wl] = {
            "unique_outputs": len(ids_set),
            "count": len(wl_runs),
            "match": len(ids_set) == 1,
            "ids": list(next(iter(ids_set))) if ids_set else [],
        }

    return {
        "model": tag,
        "model_path": model,
        "workers": workers,
        "context": ctx,
        "max_new": max_new,
        "host_before": host_before,
        "host_after": host_after,
        "prompt_lengths": {wl: len(ids_map[wl]) for wl, _, _ in workload_plan},
        "token_agreement": token_checks,
        "cold_vs_warm": cold_warm,
        "runs": runs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["08b", "27b"], choices=["08b", "27b"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--workloads", nargs="+", default=None)
    args = ap.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003f4d-benchmarks")
    tracker.record_own()

    try:
        if "08b" in args.models:
            ids08 = tokenize_08b(["w3_short", "card185", "long512"])
            # Confirm preserved prompt token counts
            assert {k: len(v) for k, v in ids08.items()} == {"w3_short": 55, "card185": 166, "long512": 547}, {k: len(v) for k, v in ids08.items()}
            plan08 = [("w3_short", args.reps, ENGINES), ("card185", args.reps, ENGINES), ("long512", args.reps, ENGINES)]
            if args.workloads:
                plan08 = [x for x in plan08 if x[0] in args.workloads]
            res08 = run_suite("08b", MODEL_08B, plan08, ids08, workers=8, max_new=args.max_new)
            (EVIDENCE / "bench-08b-raw.json").write_text(json.dumps(res08, indent=2) + "\n")
            if not all(v["match"] for v in res08["token_agreement"].values()):
                print("ERROR: 0.8B token agreement failed:", res08["token_agreement"])
                return 1
            if not all(r["ok"] for r in res08["runs"]):
                print("ERROR: 0.8B run failure")
                return 1

        if "27b" in args.models:
            ids27 = load_27b_ids()
            assert {k: len(v) for k, v in ids27.items()} == {"w3_short": 55, "card185": 166, "long512": 547, "long1200": 1352}
            plan27 = [
                ("w3_short", args.reps, ENGINES),
                ("card185", args.reps, ENGINES),
                ("long512", args.reps, ENGINES),
                ("long1200", args.reps, ENGINES),
            ]
            if args.workloads:
                plan27 = [x for x in plan27 if x[0] in args.workloads]
            res27 = run_suite("27b", MODEL_27B, plan27, ids27, workers=10, max_new=args.max_new)
            (EVIDENCE / "bench-27b-raw.json").write_text(json.dumps(res27, indent=2) + "\n")
            if not all(v["match"] for v in res27["token_agreement"].values()):
                print("ERROR: 27B token agreement failed:", res27["token_agreement"])
                return 1
            if not all(r["ok"] for r in res27["runs"]):
                print("ERROR: 27B run failure")
                return 1
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    print(f"BENCH_DONE no_owned_remain={no_owned}", flush=True)
    return 0 if no_owned else 1


if __name__ == "__main__":
    sys.exit(main())
