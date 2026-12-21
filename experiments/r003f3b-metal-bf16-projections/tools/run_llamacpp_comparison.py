#!/usr/bin/env python3
"""R003.F.3B Milestone 6 — Fresh cross-engine comparison vs llama.cpp Metal.

Fixes R003.E accounting deficiencies by recording BOTH:
  - llama-server internal timings (prompt_n, prompt_ms, predicted_n, predicted_ms)
  - SSE per-token arrival timestamps giving exact matched 47-step committed decode
    (t_tok[-1] - t_tok[0]) matching FORTHBrain's decode accounting!
Also records exact runtime n_batch / n_ubatch / GPU offload metadata from logs/props
and compares exact generated token IDs (agreement count + first divergence position).
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f3b"
PID_DIR = TMP / "pids"

LLAMA_SERVER = os.environ.get("LLAMA_SERVER_BIN", "/opt/homebrew/bin/llama-server")
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
PORT = 18641

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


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
    with urllib.request.urlopen(req, timeout=300) as resp:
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
        ("flash_attn", r"flash_attn\s*=\s*(\w+)"),
        ("n_gpu_layers", r"offloaded\s+(\d+/\d+)\s+layers\s+to\s+GPU"),
    ]:
        m = re.search(pat, raw_log)
        if m:
            val = m.group(1)
            meta[key] = int(val) if val.isdigit() else val
    return meta


def run_model(tag: str, model: str, ids_map: dict[str, list[int]], reps: int, max_new: int, threads: int,
              fb_ref_tokens: dict[str, list[int]]) -> dict:
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"port {PORT} busy")
    ver = subprocess.run([LLAMA_SERVER, "--version"], capture_output=True, text=True).stdout.strip()
    all_runs = []
    props = {}
    runtime_meta = {}
    for rep in range(reps):
        log_path = TMP / f"llama-{tag}-r{rep}.log"
        cmd = [
            "/usr/bin/time", "-l",
            LLAMA_SERVER, "-m", model, "-ngl", "999", "-c", "4096",
            "-np", "1", "-t", str(threads), "-fa", "on", "-ctk", "f16", "-ctv", "f16",
            "--host", "127.0.0.1", "--port", str(PORT), "--no-warmup", "-lv", "4",
        ]
        env = os.environ.copy()
        env["TMPDIR"] = str(TMP)
        t_start = time.monotonic()
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            tracker = bench_pids.OwnedProcessTracker(PID_DIR, task=f"r003f3b-llama-{tag}-r{rep}")
            tracker.record_child(proc.pid, task=f"r003f3b-llama-{tag}-r{rep}")
            try:
                assert wait_port(), f"llama-server failed to start for {tag} r{rep}"
                load_ms = round((time.monotonic() - t_start) * 1000.0, 1)
                if rep == 0:
                    props = get_props()
                # Warmup unrelated tokens
                _ = post_stream([999, 1000], 2)
                for wname, pids in ids_map.items():
                    obs = post_stream(pids, max_new)
                    tm = obs["timings"]
                    pf_tps = tm.get("prompt_per_second", 0.0)
                    dc_tps = tm.get("predicted_per_second", 0.0)
                    ref_t = fb_ref_tokens.get(wname, [])
                    got_t = obs["tokens"]
                    match_n = sum(1 for a, b in zip(ref_t, got_t) if a == b)
                    div_pos = next((i for i, (a, b) in enumerate(zip(ref_t, got_t)) if a != b), None)
                    print(f"  [llama {tag}] r{rep} {wname:8s}: pf={pf_tps:6.2f} int_dc={dc_tps:5.2f} "
                          f"sse_dc={obs['client_committed_decode_tps']:5.2f} tok_match={match_n}/{min(len(ref_t),len(got_t))} div={div_pos}", flush=True)
                    all_runs.append({
                        "model": tag, "workload": wname, "rep": rep, "load_ms": load_ms,
                        "prompt_tokens": len(pids), "max_new": max_new, "obs": obs,
                        "token_match_vs_fb": match_n, "first_divergence_pos": div_pos,
                    })
            finally:
                try:
                    cp = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True, timeout=5)
                    kids = [int(x) for x in cp.stdout.split() if x.strip().isdigit()]
                    if kids:
                        for kp in kids:
                            try:
                                os.kill(kp, signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                    else:
                        proc.send_signal(signal.SIGTERM)
                    proc.wait(timeout=20)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=5)
                tracker.cleanup_owned(kill=False)
        raw_log = log_path.read_text(errors="replace")
        if rep == 0:
            runtime_meta = parse_runtime_meta(raw_log)
        rss = parse_rss_bytes(raw_log)
        (EVIDENCE / f"llamacpp-{tag}-r{rep}.log").write_text(raw_log)
        for r in all_runs:
            if r["rep"] == rep:
                r["peak_rss_bytes"] = rss
    return {"version": ver, "runtime_meta": runtime_meta, "props_excerpt": {k: props.get(k) for k in ("default_generation_settings", "total_slots", "model_path", "n_ctx", "chat_template") if k in props}, "flags": f"-ngl 999 -c 4096 -np 1 -t {threads} -fa on -ctk f16 -ctv f16 --no-warmup", "runs": all_runs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=48)
    args = ap.parse_args()

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    # Load exact raw token IDs used by FORTHBrain benchmarks
    ids27 = {k: v["token_ids"] for k, v in json.loads((ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json").read_text())["workloads"].items()}
    long_p = EVIDENCE / "bench-27b-long-raw.json"
    if long_p.exists():
        ld = json.loads(long_p.read_text())
        if "long1200_token_ids" in ld:
            ids27["long1200"] = ld["long1200_token_ids"]

    fb_ref_27b: dict[str, list[int]] = {}
    for p in (EVIDENCE / "bench-27b-raw.json", long_p):
        if p.exists():
            for r in json.loads(p.read_text()).get("runs", []):
                if r["engine"] == "fb-metal-bf16-auto-b32" and r["workload"] not in fb_ref_27b:
                    fb_ref_27b[r["workload"]] = r["measured"].get("ids", [])

    print("=== Fresh llama.cpp Metal: Qwen3.8-27B ===", flush=True)
    res27 = run_model("27b", MODEL_27B, ids27, args.reps, args.max_new, 10, fb_ref_27b)

    res08 = None
    b08_p = EVIDENCE / "bench-08b-raw.json"
    if b08_p.exists():
        b08 = json.loads(b08_p.read_text())
        ids08 = b08.get("token_ids", {})
        fb_ref_08b = {}
        for r in b08.get("runs", []):
            if r["engine"] == "fb-metal-bf16-auto-b32" and r["workload"] not in fb_ref_08b:
                fb_ref_08b[r["workload"]] = r["measured"].get("ids", [])
        if ids08:
            print("=== Fresh llama.cpp Metal: Qwen3.5-0.8B ===", flush=True)
            res08 = run_model("08b", MODEL_08B, ids08, args.reps, args.max_new, 8, fb_ref_08b)

    raw_doc = {"27b": res27, "08b": res08}
    (EVIDENCE / "llamacpp-comparison-raw.json").write_text(json.dumps(raw_doc, indent=2) + "\n")

    # Compute clean summary medians
    import statistics
    summary = {"27b": {}, "08b": {}, "metadata": {}}
    for tag, block in raw_doc.items():
        if not block:
            continue
        summary["metadata"][tag] = {
            "version": block.get("version"),
            "flags": block.get("flags"),
            "runtime_meta": block.get("runtime_meta", {}),
        }
        by_w: dict[str, list[dict]] = {}
        for r in block["runs"]:
            by_w.setdefault(r["workload"], []).append(r)
        for wn, rs in by_w.items():
            summary[tag][wn] = {
                "prompt_tokens": rs[0]["prompt_tokens"],
                "internal_prefill_tps_median": round(statistics.median(r["obs"]["timings"].get("prompt_per_second", 0.0) for r in rs), 2),
                "internal_decode_tps_median": round(statistics.median(r["obs"]["timings"].get("predicted_per_second", 0.0) for r in rs), 2),
                "sse_committed_decode_tps_median": round(statistics.median(r["obs"]["client_committed_decode_tps"] for r in rs), 2),
                "client_ttft_ms_median": round(statistics.median(r["obs"]["client_ttft_ms"] for r in rs if r["obs"]["client_ttft_ms"] is not None), 2),
                "token_match_vs_fb": rs[0]["token_match_vs_fb"],
                "first_divergence_pos": rs[0]["first_divergence_pos"],
            }
    (EVIDENCE / "llamacpp-comparison-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Wrote llamacpp-comparison-raw.json and llamacpp-comparison-summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
