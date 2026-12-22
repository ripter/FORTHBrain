#!/usr/bin/env python3
"""R003.F.4B Milestone 7 — Rotated sequential whole-model benchmark campaign."""
from __future__ import annotations
import argparse
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f4b"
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

ENGINES_27B_PRIMARY = [
    ("cpu_r002",        {"backend": "native", "batch": 32, "bf16": "auto",   "graph": 0}),
    ("metal_auto_g0",   {"backend": "metal",  "batch": 32, "bf16": "auto",   "graph": 0}),
    ("metal_auto_g1",   {"backend": "metal",  "batch": 32, "bf16": "auto",   "graph": 1}),
    ("metal_auto_g2",   {"backend": "metal",  "batch": 32, "bf16": "auto",   "graph": 2}),
    ("metal_strict_g1", {"backend": "metal",  "batch": 32, "bf16": "strict", "graph": 1}),
    ("metal_strict_g2", {"backend": "metal",  "batch": 32, "bf16": "strict", "graph": 2}),
]

ENGINES_27B_EXTENDED = [
    ("cpu_r002",        {"backend": "native", "batch": 32, "bf16": "auto",   "graph": 0}),
    ("metal_auto_g0",   {"backend": "metal",  "batch": 32, "bf16": "auto",   "graph": 0}),
    ("metal_auto_g1",   {"backend": "metal",  "batch": 32, "bf16": "auto",   "graph": 1}),
    ("metal_auto_g2",   {"backend": "metal",  "batch": 32, "bf16": "auto",   "graph": 2}),
    ("metal_strict_g2", {"backend": "metal",  "batch": 32, "bf16": "strict", "graph": 2}),
]

ENGINES_08B = [
    ("cpu_r002",      {"backend": "native", "batch": 32, "bf16": "auto", "graph": 0}),
    ("metal_auto_g0", {"backend": "metal",  "batch": 32, "bf16": "auto", "graph": 0}),
    ("metal_auto_g1", {"backend": "metal",  "batch": 32, "bf16": "auto", "graph": 1}),
    ("metal_auto_g2", {"backend": "metal",  "batch": 32, "bf16": "auto", "graph": 2}),
]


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
    code, out = bench_pids.run_recorded([GFORTH, str(sc)], env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=120, task="r003f4b-tok08b")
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
            log_prefix: str = "bench") -> dict:
    pre = host_snap()
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "B4B_MODEL": model,
        "B4B_PROMPT_FILE": str(ids_file),
        "B4B_BACKEND": cfg["backend"],
        "B4B_WORKERS": str(workers),
        "B4B_BATCH": str(cfg["batch"]),
        "B4B_CONTEXT": str(ctx),
        "B4B_MAX_NEW": str(max_new),
        "B4B_BF16": cfg["bf16"],
        "B4B_BF16_GROUP": "1",
        "B4B_GRAPH": str(cfg["graph"]),
        "B4B_WARMUP": str(warmup),
        "B4B_REUSE": "0",
    })
    cmd = ["/usr/bin/time", "-l", GFORTH, str(EXP / "forth/bench-driver.fs")]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=900,
        task=f"r003f4b-{log_prefix}-{tag}-{engine}-{workload}-r{rep}",
    )
    wall_s = time.monotonic() - t0
    log_name = f"{log_prefix}-{tag}-{engine}-{workload}-r{rep}.log"
    (EVIDENCE / log_name).write_text(out)
    meta = parse_kv(out, "META ")
    meas = parse_kv(out, "MEASURED ")
    close = parse_kv(out, "CLOSE ")
    rss = parse_rss_bytes(out)
    pf_tps = (meas["prompt_n"] / (meas["prefill_us"] / 1e6)) if meas.get("prefill_us", 0) > 0 else 0.0
    dc_tps = (meas["decode_steps"] / (meas["decode_us"] / 1e6)) if meas.get("decode_us", 0) > 0 else 0.0
    return {
        "model": tag,
        "engine": engine,
        "workload": workload,
        "rep": rep,
        "warmup": warmup,
        "exit_code": code,
        "process_wall_s": round(wall_s, 3),
        "peak_rss_bytes": rss,
        "loadavg_pre": pre["loadavg"],
        "log_file": log_name,
        "meta": meta,
        "measured": meas,
        "close": close,
        "prefill_tps": round(pf_tps, 3),
        "decode_tps": round(dc_tps, 3),
        "ok": (code == 0 and bool(meas) and close.get("live_bufs", -1) == 0 and close.get("live_grps", -1) == 0),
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
                print(f"[{tag}] {wl:8s} r{r} {eng_name:16s} pf={rec['prefill_tps']:6.2f} dc={rec['decode_tps']:5.2f} "
                      f"ttft={m.get('ttft_us',0)/1e3:7.1f}ms waits={m.get('sync_waits',0)} "
                      f"arena={m.get('arena_b',0)/1e6:5.2f}MB ok={rec['ok']}", flush=True)

    # Record cold vs warm comparison on card185 for metal_auto_g2
    cold_warm = None
    if "card185" in ids_map:
        ids_file = PROMPT_DIR / f"{tag}-card185.ids"
        cfg_g2 = {"backend": "metal", "batch": 32, "bf16": "auto", "graph": 2}
        cold = run_one(tag, model, "metal_auto_g2", cfg_g2, "card185", ids_file, 1, max_new, ctx, workers,
                       warmup=0, log_prefix="cold")
        warm = run_one(tag, model, "metal_auto_g2", cfg_g2, "card185", ids_file, 1, max_new, ctx, workers,
                       warmup=1, log_prefix="warm")
        cold_warm = {"cold": cold, "warm": warm}
        print(f"[{tag}] cold_vs_warm card185 g2: cold(pf={cold['prefill_tps']:.2f}, dc={cold['decode_tps']:.2f}) "
              f"warm(pf={warm['prefill_tps']:.2f}, dc={warm['decode_tps']:.2f})", flush=True)

    host_after = host_snap()
    token_checks = {}
    for wl, _, _ in workload_plan:
        wl_runs = [x for x in runs if x["workload"] == wl and x["ok"]]
        ids_set = {tuple(x["measured"].get("ids", [])) for x in wl_runs}
        token_checks[wl] = {"unique_outputs": len(ids_set), "count": len(wl_runs), "match": len(ids_set) == 1}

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
    args = ap.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)

    if "08b" in args.models:
        ids08 = tokenize_08b(["w3_short", "card185", "long512"])
        plan08 = [
            ("w3_short", 3, ENGINES_08B),
            ("card185",  3, ENGINES_08B),
            ("long512",  3, ENGINES_08B),
        ]
        res08 = run_suite("08b", MODEL_08B, plan08, ids08, workers=8)
        (EVIDENCE / "bench-08b-raw.json").write_text(json.dumps(res08, indent=2) + "\n")
        if not all(v["match"] for v in res08["token_agreement"].values()):
            print("ERROR: 0.8B token agreement failed:", res08["token_agreement"])
            return 1

    if "27b" in args.models:
        ids27 = load_27b_ids()
        plan27 = [
            ("w3_short", 3, ENGINES_27B_PRIMARY),
            ("card185",  3, ENGINES_27B_PRIMARY),
            ("long512",  3, ENGINES_27B_PRIMARY),
            ("long1200", 2, ENGINES_27B_EXTENDED),
        ]
        res27 = run_suite("27b", MODEL_27B, plan27, ids27, workers=10)
        (EVIDENCE / "bench-27b-raw.json").write_text(json.dumps(res27, indent=2) + "\n")
        if not all(v["match"] for v in res27["token_agreement"].values()):
            print("ERROR: 27B token agreement failed:", res27["token_agreement"])
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
