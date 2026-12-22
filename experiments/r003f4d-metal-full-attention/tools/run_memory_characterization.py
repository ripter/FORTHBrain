#!/usr/bin/env python3
"""R003.F.4D — measured memory characterization for graph=3 and graph=4.

Runs one bounded probe per model/graph under /usr/bin/time -l, records owned
PIDs through tools/bench-pids.py, and writes raw logs + structured JSON.
Metrics are explicitly scoped: whole-process peak RSS vs accounted device/GPU
buffer bytes vs zero-copy mapped host weight bytes (not resident RSS).
"""
from __future__ import annotations

import argparse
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
EV = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f4d"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODELS = {
    "08b": str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
    "27b": str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"),
}
WORKERS = {"08b": 8, "27b": 10}

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        idx = ln.find(prefix)
        if idx >= 0:
            out = {}
            for tok in ln[idx + len(prefix):].strip().split():
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                try:
                    out[k] = int(v)
                except ValueError:
                    out[k] = v
            return out
    return {}


def parse_time(text: str) -> dict:
    out = {}
    for key in ("real", "user", "sys"):
        m = re.search(rf"(\d+\.\d+)\s+{key}", text)
        if m:
            out[key] = float(m.group(1))
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    out["peak_rss_bytes"] = int(m.group(1)) if m else 0
    return out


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
    return snap


def run_one(tag: str, model: str, graph: int, context: int) -> dict:
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "G4_MODEL": model,
        "G4_WORKERS": str(WORKERS[tag]),
        "G4_CONTEXT": str(context),
        "G4_GRAPH": str(graph),
        "G4_BACKEND": "metal",
    })
    cmd = ["/usr/bin/time", "-l", GFORTH, str(EXP / "forth/memory-probe.fs")]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=600,
        task=f"r003f4d-memory-{tag}-g{graph}-ctx{context}",
    )
    wall_s = time.monotonic() - t0
    name = f"memory-{tag}-g{graph}-ctx{context}.log"
    (EV / name).write_text(out)
    mem = parse_kv(out, "MEMORY")
    close = parse_kv(out, "CLOSE")
    tim = parse_time(out)
    # Derived figures with explicit names/scope.
    kv_per_layer_slots = mem.get("n_full", 0)
    return {
        "model": tag,
        "graph": graph,
        "context_cap": context,
        "workers": WORKERS[tag],
        "exit_code": code,
        "process_wall_s": round(wall_s, 3),
        "process_time": tim,
        "peak_rss_mib": round(tim.get("peak_rss_bytes", 0) / (1024 * 1024), 2),
        "memory": mem,
        "close": close,
        "log_file": name,
        "ok": code == 0 and bool(mem) and close.get("live_bufs", -1) == 0 and close.get("live_grps", -1) == 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["08b", "27b"], choices=["08b", "27b"])
    ap.add_argument("--graphs", nargs="+", type=int, default=[3, 4], choices=[3, 4])
    ap.add_argument("--context", type=int, default=4096)
    args = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003f4d-memory")
    tracker.record_own()
    res = {
        "source": "raw logs evidence/memory-*.log parsed by tools/run_memory_characterization.py; process timing /usr/bin/time -l",
        "metric_scopes": {
            "peak_rss_mib": "observed whole-process peak RSS from /usr/bin/time -l (includes CPU-side mapped/touched pages; GPU-only zero-copy mapped weights are not necessarily resident RSS)",
            "kv_alloc_b": "device KV buffers allocated for the graph=4 context: 2 * n_full * capacity * (n_kv*hd) * 4 bytes (K and V)",
            "kv_populated_b": "device KV bytes corresponding to populated sequence positions: populated_len * kv_dim * 8 bytes (all full-attention layers share sequence length)",
            "kv_scratch_b": "device attention scratch buffers: probs F32 + exp F64 + per-row max F32 + cached RoPE table for the g4 context",
            "gx_arena_b": "graph=3/4 gx arena scratch bytes (transient activation slots; includes overwritten/reused buffers)",
            "gx_rec_b": "persistent recurrent GPU state (Conv1D history + DeltaNet state) per context",
            "mapped_b": "zero-copy mapped host weight bytes reported by the Metal backend (not resident RSS)",
            "copied_b": "copied GPU weight bytes reported by the Metal backend",
        },
        "runs": [],
        "all_ok": True,
    }
    try:
        for tag in args.models:
            for graph in args.graphs:
                rec = run_one(tag, MODELS[tag], graph, args.context)
                res["runs"].append(rec)
                res["all_ok"] = res["all_ok"] and rec["ok"]
                print(f"[{tag}] graph={graph} ctx={args.context} peak_rss={rec['peak_rss_mib']}MiB "
                      f"kv_alloc={rec['memory'].get('kv_alloc_b')} kv_pop={rec['memory'].get('kv_populated_b')} "
                      f"scratch={rec['memory'].get('kv_scratch_b')} rec={rec['memory'].get('gx_rec_b')} "
                      f"ok={rec['ok']}", flush=True)
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    res["no_owned_remain"] = no_owned
    res["all_ok"] = res["all_ok"] and no_owned
    res["host_snapshot"] = host_snap()
    (EV / "memory-characterization.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"MEMORY_DONE all_ok={res['all_ok']} no_owned_remain={no_owned}")
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
