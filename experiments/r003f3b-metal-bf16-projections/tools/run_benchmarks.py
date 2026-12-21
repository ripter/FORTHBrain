#!/usr/bin/env python3
"""R003.F.3B Milestone 5 — Clean rotated sequential whole-model benchmark campaign."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f3b"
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
    orb_cpu = 0.0
    for ln in p.stdout.splitlines()[1:]:
        parts = ln.split(None, 3)
        if len(parts) < 4:
            continue
        pid, cpu, rss, comm = parts
        try:
            cpuf = float(cpu)
        except ValueError:
            continue
        if "OrbStack" in comm:
            orb_cpu += cpuf
        if cpuf > 10.0 or any(t in comm for t in ("OrbStack", "llama-server", "ollama", "acestep")):
            busy.append({"pid": int(pid), "cpu_pct": cpuf, "rss_kb": int(rss), "comm": comm})
    snap["orbstack_cpu_pct"] = round(orb_cpu, 1)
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
    if R003F2_LONG.exists():
        ld = json.loads(R003F2_LONG.read_text())
        if "workload" in ld and "token_ids" in ld["workload"]:
            ids_map["long1200"] = ld["workload"]["token_ids"]
        elif "long1200_token_ids" in ld:
            ids_map["long1200"] = ld["long1200_token_ids"]
    # Also save ids files
    for k, ids in ids_map.items():
        (PROMPT_DIR / f"27b-{k}.ids").write_text(" ".join(str(x) for x in ids) + "\n")
    return ids_map


def tokenize_08b(workloads: list[str]) -> dict[str, list[int]]:
    import ast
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
    code, out = bench_pids.run_recorded([GFORTH, str(sc)], env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=120, task="r003f3b-tok08b")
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
            rep: int, max_new: int, ctx: int, workers: int) -> dict:
    pre = host_snap()
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "B3B_MODEL": model,
        "B3B_PROMPT_FILE": str(ids_file),
        "B3B_BACKEND": cfg["backend"],
        "B3B_WORKERS": str(workers),
        "B3B_BATCH": str(cfg["batch"]),
        "B3B_CONTEXT": str(ctx),
        "B3B_MAX_NEW": str(max_new),
        "B3B_BF16": cfg.get("bf16", "auto"),
        "B3B_BF16_GROUP": str(cfg.get("bf16_grp", 1)),
        "B3B_WARMUP": "1",
        "B3B_REUSE": "0",
    })
    cmd = ["/usr/bin/time", "-l", GFORTH, str(EXP / "forth/bench-driver.fs")]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=900,
        task=f"r003f3b-bench-{tag}-{engine}-{workload}-r{rep}",
    )
    wall_s = time.monotonic() - t0
    log_name = f"bench-{tag}-{engine}-{workload}-r{rep}.log"
    (EVIDENCE / log_name).write_text(out)
    meta = parse_kv(out, "META ")
    meas = parse_kv(out, "MEASURED ")
    rss = parse_rss_bytes(out)
    pf_tps = (meas["prompt_n"] / (meas["prefill_us"] / 1e6)) if meas.get("prefill_us", 0) > 0 else 0.0
    dc_tps = (meas["decode_steps"] / (meas["decode_us"] / 1e6)) if meas.get("decode_us", 0) > 0 else 0.0
    return {
        "model": tag,
        "engine": engine,
        "workload": workload,
        "rep": rep,
        "exit_code": code,
        "process_wall_s": round(wall_s, 3),
        "peak_rss_bytes": rss,
        "orbstack_cpu_pct_pre": pre["orbstack_cpu_pct"],
        "loadavg_pre": pre["loadavg"],
        "log_file": log_name,
        "meta": meta,
        "measured": meas,
        "prefill_tps": round(pf_tps, 3),
        "decode_tps": round(dc_tps, 3),
        "ok": (code == 0 and bool(meas)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["27b", "08b", "long", "all"], default="all")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=48)
    args = ap.parse_args()

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if args.suite in ("27b", "all"):
        ids27 = load_27b_ids()
        wlist = ["w3_short", "card185", "long512"]
        engines = [
            ("fb-cpu-r002", {"backend": "native", "batch": 8}),
            ("fb-metal-f2-b32", {"backend": "metal", "batch": 32, "bf16": "off"}),
            ("fb-metal-bf16-auto-b32", {"backend": "metal", "batch": 32, "bf16": "auto"}),
            ("fb-metal-bf16-output-b32", {"backend": "metal", "batch": 32, "bf16": "output"}),
            ("fb-metal-bf16-strict-b32", {"backend": "metal", "batch": 32, "bf16": "strict", "bf16_grp": 1}),
            ("fb-metal-bf16-strict-nogrp-b32", {"backend": "metal", "batch": 32, "bf16": "strict", "bf16_grp": 0}),
        ]
        runs = []
        before = host_snap()
        for rep in range(args.reps):
            order = engines[rep % len(engines):] + engines[:rep % len(engines)]
            print(f"\n=== 27B Rep {rep}: {[e[0] for e in order]} ===", flush=True)
            for en, cfg in order:
                for w in wlist:
                    r = run_one("27b", MODEL_27B, en, cfg, w, PROMPT_DIR / f"27b-{w}.ids", rep, args.max_new, 4096, 10)
                    print(f"  {en:32s} {w:8s} r{rep}: pf={r['prefill_tps']:6.2f} dc={r['decode_tps']:5.2f} "
                          f"bf16_gpu={r['measured'].get('bf16_gpu_calls',0):4d} bf16_cpu={r['measured'].get('bf16_cpu_calls',0):4d} "
                          f"cmds={r['measured'].get('cmd_bufs',0):5d} ok={r['ok']}", flush=True)
                    runs.append(r)
        after = host_snap()
        (EVIDENCE / "bench-27b-raw.json").write_text(json.dumps({"host_before": before, "host_after": after, "runs": runs}, indent=2) + "\n")

    if args.suite in ("long", "all"):
        ids27 = load_27b_ids()
        if "long1200" not in ids27:
            # Fallback: build exact long1200 from r003f2 evidence log
            r003f2_txt = R003F2_LONG.read_text()
            m = re.search(r'"long1200_ids"\s*:\s*\[([^\]]+)\]', r003f2_txt)
            if m:
                ids27["long1200"] = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
                (PROMPT_DIR / "27b-long1200.ids").write_text(" ".join(str(x) for x in ids27["long1200"]) + "\n")
        if "long1200" in ids27:
            engines = [
                ("fb-cpu-r002", {"backend": "native", "batch": 8}),
                ("fb-metal-f2-b32", {"backend": "metal", "batch": 32, "bf16": "off"}),
                ("fb-metal-bf16-auto-b32", {"backend": "metal", "batch": 32, "bf16": "auto"}),
                ("fb-metal-bf16-output-b32", {"backend": "metal", "batch": 32, "bf16": "output"}),
                ("fb-metal-bf16-strict-b32", {"backend": "metal", "batch": 32, "bf16": "strict", "bf16_grp": 1}),
            ]
            runs = []
            before = host_snap()
            for rep in range(args.reps):
                order = engines[rep % len(engines):] + engines[:rep % len(engines)]
                print(f"\n=== 27B long1200 Rep {rep}: {[e[0] for e in order]} ===", flush=True)
                for en, cfg in order:
                    r = run_one("27b", MODEL_27B, en, cfg, "long1200", PROMPT_DIR / "27b-long1200.ids", rep, args.max_new, 4096, 10)
                    print(f"  {en:32s} long1200 r{rep}: pf={r['prefill_tps']:6.2f} dc={r['decode_tps']:5.2f} ok={r['ok']}", flush=True)
                    runs.append(r)
            after = host_snap()
            (EVIDENCE / "bench-27b-long-raw.json").write_text(json.dumps({"host_before": before, "host_after": after, "long1200_token_ids": ids27["long1200"], "runs": runs}, indent=2) + "\n")

    if args.suite in ("08b", "all"):
        wlist = ["w3_short", "card185", "long512"]
        ids08 = tokenize_08b(wlist)
        engines = [
            ("fb-cpu-r002", {"backend": "native", "batch": 8}),
            ("fb-metal-f2-b32", {"backend": "metal", "batch": 32, "bf16": "off"}),
            ("fb-metal-bf16-auto-b32", {"backend": "metal", "batch": 32, "bf16": "auto"}),
        ]
        runs = []
        before = host_snap()
        for rep in range(args.reps):
            order = engines[rep % len(engines):] + engines[:rep % len(engines)]
            print(f"\n=== 0.8B Rep {rep}: {[e[0] for e in order]} ===", flush=True)
            for en, cfg in order:
                for w in wlist:
                    r = run_one("08b", MODEL_08B, en, cfg, w, PROMPT_DIR / f"08b-{w}.ids", rep, args.max_new, 4096, 8)
                    print(f"  {en:32s} {w:8s} r{rep}: pf={r['prefill_tps']:6.2f} dc={r['decode_tps']:5.2f} ok={r['ok']}", flush=True)
                    runs.append(r)
        after = host_snap()
        (EVIDENCE / "bench-08b-raw.json").write_text(json.dumps({"host_before": before, "host_after": after, "token_ids": ids08, "runs": runs}, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
