#!/usr/bin/env python3
"""R003.G.1 — Fresh current-installed llama.cpp Metal comparator.

Uses the current installed llama-server binary and the exact same GGUF files and
preserved prompt token-ID arrays as the FORTHBrain benchmark. Records exact
binary/version/commit, flags, runtime n_ctx/n_batch/n_ubatch/flash-attn/KV,
thread count, GPU offload, prompt/generated-token agreement, internal timings,
SSE committed 47-step decode throughput, TTFT, and end-to-end client timings.
GPU execution time and blocking synchronization counts are not exposed by
llama-server and are recorded as unavailable.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
TMP = ROOT / "build/tmp/r003g1"
PID_DIR = TMP / "pids"
LLAMA_SERVER = os.environ.get("LLAMA_SERVER_BIN",
                              "/opt/homebrew/bin/llama-server")
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
PORT = int(os.environ.get("LLAMA_COMPARE_PORT", "18651"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)
spec_hc = importlib.util.spec_from_file_location("host_conditions", EXP / "tools/host_conditions.py")
host_conditions = importlib.util.module_from_spec(spec_hc)
assert spec_hc.loader
spec_hc.loader.exec_module(host_conditions)


def wait_port(timeout_s: float = 180.0) -> bool:
    dl = time.monotonic() + timeout_s
    while time.monotonic() < dl:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def get_props() -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=10) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {"error": str(e)}


def post_stream(prompt_ids: list[int], max_new: int) -> dict:
    payload = json.dumps({
        "prompt": prompt_ids,
        "n_predict": max_new,
        "temperature": 0.0,
        "top_k": 1,
        "cache_prompt": False,
        "stream": True,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=payload, headers={"Content-Type": "application/json"}, method="POST",
    )
    t0 = time.monotonic()
    tok_times = []
    tokens = []
    timings = {}
    stop_type = ""
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data: "):
                continue
            d = json.loads(ln[6:])
            now = (time.monotonic() - t0) * 1000.0
            if d.get("tokens"):
                for tok in d["tokens"]:
                    tokens.append(tok)
                    tok_times.append(round(now, 3))
            if d.get("stop"):
                timings = d.get("timings", {})
                stop_type = d.get("stop_type", "")
                break
    total_ms = (time.monotonic() - t0) * 1000.0
    ttft_ms = tok_times[0] if tok_times else None
    committed_steps = max(len(tok_times) - 1, 0)
    committed_ms = (tok_times[-1] - tok_times[0]) if committed_steps > 0 else 0.0
    committed_tps = (committed_steps / (committed_ms / 1000.0)) if committed_ms > 0 else 0.0
    return {
        "client_ttft_ms": ttft_ms,
        "client_total_ms": round(total_ms, 3),
        "client_committed_steps": committed_steps,
        "client_committed_decode_ms": round(committed_ms, 3),
        "client_committed_decode_tps": round(committed_tps, 3),
        "tokens": tokens,
        "timings": timings,
        "stop_type": stop_type,
    }


def parse_rss_bytes(text: str) -> int:
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    return int(m.group(1)) if m else 0


def parse_runtime_meta(raw_log: str) -> dict:
    meta = {}
    for key, pat in [
        ("n_ctx", r"n_ctx\s*=\s*(\d+)"),
        ("n_batch", r"n_batch\s*=\s*(\d+)"),
        ("n_ubatch", r"n_ubatch\s*=\s*(\d+)"),
        ("n_seq_max", r"n_seq_max\s*=\s*(\d+)"),
        ("flash_attn", r"flash_attn\s*=\s*(\w+)"),
        ("n_gpu_layers", r"offloaded\s+(\d+/\d+)\s+layers\s+to\s+GPU"),
        ("kv_type", r"type_k\s*=\s*(\w+).*type_v\s*=\s*(\w+)"),
        ("metal", r"(Metal[^\n]*)"),
    ]:
        m = re.search(pat, raw_log, re.IGNORECASE)
        if m:
            meta[key] = m.groups() if len(m.groups()) > 1 else m.group(1)
    # pull context lines
    lines = [ln.strip() for ln in raw_log.splitlines() if
             any(t in ln for t in ("n_ctx", "n_batch", "n_ubatch", "flash_attn",
                                   "offloaded", "type_k", "model_type", "ggml_metal"))]
    meta["log_lines"] = lines[:20]
    return meta


def binary_metadata() -> dict:
    out = {"path": LLAMA_SERVER}
    p = Path(LLAMA_SERVER)
    if p.exists():
        out["binary_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        out["binary_size"] = p.stat().st_size
    for flag in ("--version",):
        try:
            r = subprocess.run([LLAMA_SERVER, flag], capture_output=True, text=True, timeout=15)
            out["version_output"] = (r.stdout + r.stderr).strip()
        except Exception as e:
            out["version_output"] = f"error: {e}"
    # try git metadata for the build tree
    src = Path(LLAMA_SERVER).parents[2]  # ~/dev/llama.cpp from build/bin/llama-server
    for cmd, key in ((["git", "-C", str(src), "rev-parse", "HEAD"], "git_commit"),
                     (["git", "-C", str(src), "describe", "--always", "--dirty"], "git_describe")):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            out[key] = r.stdout.strip() if r.returncode == 0 else ""
        except Exception:
            out[key] = ""
    return out


def load_inputs():
    wl27 = {k: list(v["token_ids"]) for k, v in json.loads(
        (ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json").read_text())["workloads"].items()}
    wl27.pop("long1200", None)
    long_p = ROOT / "experiments/r003f2-metal-tiled-prefill/evidence/bench-27b-long-raw.json"
    if long_p.exists():
        wl27["long1200"] = list(json.loads(long_p.read_text())["workload"]["token_ids"])
    wl08 = {k: list(v) for k, v in json.loads(
        (ROOT / "experiments/r003f3b-metal-bf16-projections/evidence/bench-08b-raw.json").read_text())["token_ids"].items()}
    refs = {}
    for tag, p, extra in (
        ("27b", EV / "bench-27b-raw.json", None),
        ("08b", EV / "bench-08b-raw.json", None),
    ):
        if p.exists():
            d = json.loads(p.read_text())
            refs[tag] = {wl: v.get("ids", []) for wl, v in d.get("token_agreement", {}).items()}
        else:
            refs[tag] = {}
    return {"27b": wl27, "08b": wl08}, refs


def run_model(tag: str, model: str, ids_map: dict, max_new: int, threads: int,
              reps: int, refs: dict) -> dict:
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"port {PORT} busy")
    log_path = TMP / f"llama-current-{tag}.log"
    cmd = [
        "/usr/bin/time", "-l",
        LLAMA_SERVER, "-m", model, "-ngl", "999", "-c", "4096",
        "-np", "1", "-t", str(threads), "-fa", "on", "-ctk", "f16", "-ctv", "f16",
        "--host", "127.0.0.1", "--port", str(PORT), "--no-warmup", "-lv", "4",
    ]
    env = os.environ.copy()
    env["TMPDIR"] = str(TMP)
    all_runs = []
    props = {}
    host_before = host_conditions.snapshot()
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task=f"r003g1-llama-{tag}")
    t_start = time.monotonic()
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        tracker.record_child(proc.pid, task=f"r003g1-llama-{tag}")
        try:
            assert wait_port(), f"llama-server failed to start for {tag}"
            load_ms = round((time.monotonic() - t_start) * 1000.0, 1)
            props = get_props()
            # Warmup unrelated tokens, then a short real-prompt/decode request
            # so Metal pipelines/shaders are compiled before measured requests.
            _ = post_stream([999, 1000], 2)
            first_ids = next(iter(ids_map.values()))
            _ = post_stream(first_ids[:min(55, len(first_ids))], 8)
            wls = list(ids_map.keys())
            for r in range(reps):
                order = wls[r % len(wls):] + wls[:r % len(wls)]
                for wname in order:
                    pids = ids_map[wname]
                    obs = post_stream(pids, max_new)
                    tm = obs["timings"]
                    ref_t = refs.get(tag, {}).get(wname, [])
                    got_t = obs["tokens"]
                    match_n = sum(1 for a, b in zip(ref_t, got_t) if a == b)
                    div_pos = next((i for i, (a, b) in enumerate(zip(ref_t, got_t)) if a != b), None)
                    print(f"[llama {tag}] r{r+1} {wname:8s} pf={tm.get('prompt_per_second',0):7.2f} "
                          f"int_dc={tm.get('predicted_per_second',0):6.2f} "
                          f"sse_dc={obs['client_committed_decode_tps']:6.2f} "
                          f"ttft={obs['client_ttft_ms'] or 0:7.1f}ms "
                          f"tok_match={match_n}/{min(len(ref_t),len(got_t))} div={div_pos}", flush=True)
                    all_runs.append({
                        "model": tag, "workload": wname, "rep": r + 1,
                        "load_ms": load_ms, "prompt_tokens": len(pids),
                        "max_new": max_new, "obs": obs,
                        "token_match_vs_forthbrain": match_n,
                        "first_divergence_pos": div_pos,
                    })
        finally:
            try:
                cp = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True, timeout=5)
                kids = [int(x) for x in cp.stdout.split() if x.strip().isdigit()]
                targets = kids if kids else [proc.pid]
                for kp in targets:
                    try:
                        os.kill(kp, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                proc.wait(timeout=20)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
            tracker.cleanup_owned(kill=False)
    raw_log = log_path.read_text(errors="replace")
    (EV / f"llamacpp-current-{tag}.log").write_text(raw_log)
    rss = parse_rss_bytes(raw_log)
    meta = parse_runtime_meta(raw_log)
    for run in all_runs:
        run["peak_rss_bytes"] = rss
    host_after = host_conditions.snapshot()
    return {
        "model": tag, "model_path": model, "version": binary_metadata(),
        "flags": f"-ngl 999 -c 4096 -np 1 -t {threads} -fa on -ctk f16 -ctv f16 --no-warmup",
        "runtime_meta": meta,
        "props_excerpt": {k: props.get(k) for k in (
            "default_generation_settings", "total_slots", "model_path", "n_ctx",
            "build_info", "modalities") if k in props},
        "host_before": host_before, "host_after": host_after,
        "runs": all_runs,
    }


def summarize(block: dict) -> dict:
    out = {}
    by_w: dict[str, list[dict]] = {}
    for r in block["runs"]:
        by_w.setdefault(r["workload"], []).append(r)
    for wn, rs in by_w.items():
        def med(fn):
            vals = [fn(r) for r in rs if fn(r) is not None]
            if not vals:
                return None
            sv = sorted(vals)
            return {"n": len(vals), "median": round(statistics.median(vals), 4),
                    "min": round(sv[0], 4), "max": round(sv[-1], 4)}
        out[wn] = {
            "prompt_tokens": rs[0]["prompt_tokens"],
            "internal_prefill_tps": med(lambda r: r["obs"]["timings"].get("prompt_per_second")),
            "internal_decode_tps": med(lambda r: r["obs"]["timings"].get("predicted_per_second")),
            "sse_committed_decode_tps": med(lambda r: r["obs"]["client_committed_decode_tps"]),
            "client_ttft_ms": med(lambda r: r["obs"]["client_ttft_ms"]),
            "client_total_ms": med(lambda r: r["obs"]["client_total_ms"]),
            "internal_prompt_ms": med(lambda r: r["obs"]["timings"].get("prompt_ms")),
            "internal_predicted_ms": med(lambda r: r["obs"]["timings"].get("predicted_ms")),
            "token_match_vs_forthbrain": rs[0]["token_match_vs_forthbrain"],
            "first_divergence_pos": rs[0]["first_divergence_pos"],
            "peak_rss_bytes": rs[0].get("peak_rss_bytes"),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["08b", "27b"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=48)
    args = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    ids, refs = load_inputs()
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g1-llama-comparison")
    tracker.record_own()
    raw = {"27b": None, "08b": None}
    try:
        if "08b" in args.models:
            raw["08b"] = run_model("08b", MODEL_08B, ids["08b"], args.max_new, 8, args.reps, refs)
            save_raw = dict(raw)
            (EV / "llamacpp-current-raw.json").write_text(json.dumps(save_raw, indent=2) + "\n")
        if "27b" in args.models:
            raw["27b"] = run_model("27b", MODEL_27B, ids["27b"], args.max_new, 10, args.reps, refs)
            (EV / "llamacpp-current-raw.json").write_text(json.dumps(raw, indent=2) + "\n")
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    summary = {tag: summarize(block) for tag, block in raw.items() if block}
    (EV / "llamacpp-current-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"LLAMA_COMPARISON_DONE no_owned={no_owned}")
    return 0 if no_owned else 1


if __name__ == "__main__":
    raise SystemExit(main())
