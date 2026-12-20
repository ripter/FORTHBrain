#!/usr/bin/env python3
"""Reusable Qwen3.8-27B cross-engine benchmark entry point (R003.E Milestone 5).

Compares sequentially (with rotated repetition order):
  - fb-cpu-r002        : FORTHBrain native CPU (workers=10, B=8, R002 GEMM + native elem)
  - fb-metal-stock-b16 : FORTHBrain hybrid Metal (nocopy, grouped, B=16, stock CPU base)
  - fb-metal-r002-b16  : FORTHBrain hybrid Metal (nocopy, grouped, B=16, R002 BF16 GEMM + native elem)
  - llamacpp-metal     : /opt/homebrew/bin/llama-server (-ngl 999 -fa on -ctk f16 -ctv f16 -t 10 -c 4096)

Feeds IDENTICAL exact integer token-ID arrays to all engines.
Wraps every process in /usr/bin/time -l via tools/bench-pids.py.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003e"
PID_DIR = TMP / "pids"
PROMPT_DIR = TMP / "bench-prompts"

GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
LLAMA_SERVER = os.environ.get("LLAMA_SERVER_BIN", "/opt/homebrew/bin/llama-server")
LLAMA_PORT = int(os.environ.get("R003E_LLAMA_PORT", "18639"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)

WORKLOAD_TEXTS = {
    "w3_short": (
        "<|im_start|>system\n"
        "Keep answers brief and factual.<|im_end|>\n"
        "<|im_start|>user\n"
        "Explain in three short bullet points why unified memory bandwidth governs "
        "autoregressive large language model token generation on CPU, and distinguish "
        "prefill from single-token decode.<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    ),
    "card185": (
        "<|im_start|>system\n"
        "You are Captain Mira Vance, a veteran astrogator aboard the independent survey vessel "
        "Meridian. You speak concisely, favor concrete engineering tradeoffs over speculation, "
        "and keep an accurate mental log of fuel reserves, thruster wear, and orbital windows. "
        "Never break character. When asked for recommendations, provide two actionable options "
        "with clear risks and resource estimates.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "We just picked up a faint beacon from the derelict relay orbiting Europa's outer shelf. "
        "Our delta-v margin is twelve percent above return minimum, and the secondary coolant "
        "loop has been drifting warm since Jupiter perijove. Should we alter course to inspect "
        "the relay now, or maintain trajectory for Ganymede and report the coordinates? Keep your "
        "assessment brief and grounded in our current ship state.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    "long512": (
        "Systems architecture review notes for a Forth-controlled hybrid inference engine on Apple Silicon.\n\n"
        "1. Control plane and separation of concerns:\n"
        "The host Forth runtime owns model loading, memory mapping, tensor validation, numerical contract "
        "selection, prompt batching eligibility, command-buffer grouping boundaries, async CPU/GPU overlap "
        "placement, error recovery, and resource release. The Objective-C Metal bridge remains a minimal "
        "platform interoperability layer exposing explicit handles for device, queue, shared buffers, "
        "library compilation, pipeline creation, single dispatch, and grouped command-buffer lifecycle. "
        "No neural scheduling policy or model execution state lives inside Objective-C.\n\n"
        "2. Numerical contracts and safety:\n"
        "CPU backends retain their existing binary64 portable scalar, GGML, FUSED2, and strict-parity "
        "qualification contracts without modification. Experimental binary32 Metal Q8_0 projections are "
        "registered under a separate opt-in contract tier (TIER-METAL-FUSED2-EXP) requiring an explicit "
        "profile flag, even matrix row counts, K as a positive multiple of 32, and batch sizes within the "
        "qualified ceiling. Requests exceeding max-b fall back cleanly at the prefill batch gate rather "
        "than silently dropping checks or altering arithmetic. TIER-EXPERIMENTAL remains permanently "
        "un-qualifiable and ineligible for batching.\n\n"
        "3. Memory and concurrency discipline:\n"
        "Immutable GGUF Q8_0 weight tensors are addressed directly through a validated zero-copy mmap "
        "wrapper keyed by brain generation, mapping address, and length, with copy fallback retained for "
        "diagnostics. Mutable activation scratch buffers are pre-allocated and reused across projections "
        "with 256-byte sub-buffer alignment so consecutive ops sharing an input activation upload those "
        "bytes only once per command buffer. Every error or abort path drains any committed GPU command "
        "buffer before releasing handles or returning control, and invalidates affected recurrent and KV "
        "state so partial results can never silently feed subsequent tokens.\n\n"
        "4. Scheduling across hybrid blocks:\n"
        "Qwen3.5 combines Gated DeltaNet recurrent layers with periodic causal full-attention layers. "
        "Linear projections across prompt tokens can execute together as batched Q8_0 matrices, whereas "
        "depthwise convolution history updates, recurrent delta-rule state transitions, per-head RMSNorm, "
        "NEOX RoPE, KV cache writes, and causal grouped-query attention must advance strictly in causal "
        "token order. By overlapping independent Q8_0 GPU command buffers with CPU BF16 projections within "
        "the same block, CPU and GPU work execute concurrently while preserving exact output ordering.\n\n"
        "5. Measurement methodology:\n"
        "Benchmarks alternate configurations sequentially inside a controlled single-repository workspace "
        "with identical model bytes, context capacity, worker count, sampler settings, and generation "
        "budgets. Summarize the key architectural tradeoffs in two sentences."
    ),
}

ENGINES = [
    ("fb-cpu-r002", "forthbrain", {"backend": "native", "batch": 8, "r002": 1}),
    ("fb-metal-stock-b16", "forthbrain", {"backend": "metal", "batch": 16, "r002": 0}),
    ("fb-metal-r002-b16", "forthbrain", {"backend": "metal", "batch": 16, "r002": 1}),
    ("llamacpp-metal", "llamacpp", {}),
]


def host_snapshot() -> dict:
    snap = {}
    for k, cmd in [
        ("date_utc", ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]),
        ("swap", ["sysctl", "vm.swapusage"]),
        ("pressure", ["memory_pressure", "-Q"]),
        ("loadavg", ["sysctl", "vm.loadavg"]),
    ]:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        snap[k] = p.stdout.strip()
    p = subprocess.run(["ps", "-axo", "pid,rss,comm,args"], capture_output=True, text=True, timeout=15)
    snap["services"] = [
        ln for ln in p.stdout.splitlines()
        if any(t in ln for t in ("llama-server", "acestep", "ollama", "gforth-fast", "mlx"))
    ]
    return snap


def parse_rss_bytes(text: str) -> int:
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    return int(m.group(1)) if m else 0


def parse_kv(text: str, prefix: str) -> dict:
    for line in text.splitlines():
        if line.startswith(prefix):
            out = {}
            for tok in line[len(prefix):].strip().split():
                if "=" in tok:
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


def tokenize_with_forthbrain(texts: dict[str, str], ctx: int) -> dict[str, list[int]]:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    tok_script = TMP / "tokenize-workloads.fs"
    lines = [
        "require ../../../forthbrain.fs",
        f's" {MODEL}" {ctx} fb-load',
        "Create tbuf 8192 cells allot",
        ": tok-one ( pa pu na nu -- )",
        "  { pa pu na nu | fa fn cnt }",
        "  pa pu slurp-file to fn to fa",
        "  fa fn tbuf 8192 fb-tokenize to cnt",
        '  ." TOK " na nu type space cnt 0 .r space',
        "  cnt 0 ?do i if [char] , emit then tbuf i cells + @ 0 .r loop cr",
        "  fa free throw ;",
    ]
    for name, txt in texts.items():
        tp = PROMPT_DIR / f"{name}.txt"
        tp.write_text(txt)
        lines.append(f's" {tp}" s" {name}" tok-one')
    lines.append("fb-close bye")
    tok_script.write_text("\n".join(lines) + "\n")
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
    })
    code, out = bench_pids.run_recorded(
        [GFORTH, str(tok_script)], env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=120, task="r003e-tokenize-workloads",
    )
    assert code == 0, f"tokenize failed:\n{out[-1200:]}"
    ids_map = {}
    for ln in out.splitlines():
        if ln.startswith("TOK "):
            parts = ln.split()
            name = parts[1]
            count = int(parts[2])
            ids = [int(x) for x in parts[3].split(",") if x]
            assert len(ids) == count
            ids_map[name] = ids
            (PROMPT_DIR / f"{name}.ids").write_text(" ".join(str(x) for x in ids) + "\n")
    return ids_map


def run_forthbrain_one(engine: str, cfg: dict, workload: str, ids_file: Path,
                       rep: int, max_new: int, ctx: int) -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "B27_MODEL": MODEL,
        "B27_PROMPT_FILE": str(ids_file),
        "B27_BACKEND": cfg["backend"],
        "B27_WORKERS": "10",
        "B27_BATCH": str(cfg["batch"]),
        "B27_CONTEXT": str(ctx),
        "B27_MAX_NEW": str(max_new),
        "B27_R002": str(cfg["r002"]),
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
        "B27_REUSE": "0",
        "B27_WARMUP": "1",
    })
    cmd = ["/usr/bin/time", "-l", GFORTH, str(EXP / "forth/bench-27b-driver.fs")]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=600, task=f"r003e-bench-{engine}-{workload}-r{rep}",
    )
    wall_s = time.monotonic() - t0
    log_name = f"bench-{engine}-{workload}-r{rep}.log"
    (EVIDENCE / log_name).write_text(out)
    meta = parse_kv(out, "META ")
    warm = parse_kv(out, "WARMUP ")
    meas = parse_kv(out, "MEASURED ")
    rss = parse_rss_bytes(out)
    return {
        "engine": engine,
        "workload": workload,
        "rep": rep,
        "exit_code": code,
        "process_wall_s": round(wall_s, 3),
        "peak_rss_bytes": rss,
        "log_file": log_name,
        "meta": meta,
        "warmup": warm,
        "measured": meas,
        "ok": (code == 0 and bool(meas)),
    }


def wait_port(port: int, timeout_s: float = 120.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def post_completion_stream(port: int, prompt_ids: list[int], max_new: int) -> dict:
    payload = json.dumps({
        "prompt": prompt_ids,
        "n_predict": max_new,
        "temperature": 0.0,
        "top_k": 1,
        "cache_prompt": False,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_ms = None
    tokens = []
    timings = {}
    stop_type = ""
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = json.loads(line[6:])
            if ttft_ms is None and (data.get("content") or data.get("tokens")):
                ttft_ms = (time.monotonic() - t0) * 1000.0
            if data.get("tokens"):
                tokens.extend(data["tokens"])
            if data.get("stop"):
                timings = data.get("timings", {})
                stop_type = data.get("stop_type", "")
                break
    total_ms = (time.monotonic() - t0) * 1000.0
    return {
        "client_ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "client_total_ms": round(total_ms, 3),
        "tokens": tokens,
        "timings": timings,
        "stop_type": stop_type,
    }


def run_llamacpp_rep(workloads: list[str], ids_map: dict[str, list[int]],
                     rep: int, max_new: int, ctx: int, check_tokenize: bool = False) -> tuple[list[dict], dict | None]:
    # Check port unoccupied
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", LLAMA_PORT)) == 0:
            raise RuntimeError(f"port {LLAMA_PORT} is already in use")
    log_path = TMP / f"llama-server-r{rep}.log"
    cmd = [
        "/usr/bin/time", "-l",
        LLAMA_SERVER,
        "-m", MODEL,
        "-ngl", "999",
        "-c", str(ctx),
        "-np", "1",
        "-t", "10",
        "-fa", "on",
        "-ctk", "f16",
        "-ctv", "f16",
        "--host", "127.0.0.1",
        "--port", str(LLAMA_PORT),
        "--no-warmup",
        "-lv", "4",
    ]
    env = os.environ.copy()
    env["TMPDIR"] = str(TMP)
    t_start = time.monotonic()
    tok_check = None
    results = []
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        tracker = bench_pids.OwnedProcessTracker(PID_DIR, task=f"r003e-llama-r{rep}")
        tracker.record_child(proc.pid, task=f"r003e-llama-r{rep}")
        try:
            ready = wait_port(LLAMA_PORT, timeout_s=180.0)
            load_s = time.monotonic() - t_start
            if not ready:
                raise RuntimeError(f"llama-server failed to start on port {LLAMA_PORT}")
            if check_tokenize:
                tok_check = {}
                for w in workloads:
                    pl = json.dumps({"content": WORKLOAD_TEXTS[w], "add_special": False}).encode("utf-8")
                    rq = urllib.request.Request(
                        f"http://127.0.0.1:{LLAMA_PORT}/tokenize",
                        data=pl, headers={"Content-Type": "application/json"}, method="POST",
                    )
                    with urllib.request.urlopen(rq, timeout=30) as resp:
                        l_ids = json.loads(resp.read().decode())["tokens"]
                    tok_check[w] = {
                        "fb_len": len(ids_map[w]),
                        "llama_len": len(l_ids),
                        "exact_match": (ids_map[w] == l_ids),
                    }
            # Warmup with unrelated tokens (excluded from steady-state, avoids LCP overlap)
            _ = post_completion_stream(LLAMA_PORT, [999, 1000], 2)
            for w in workloads:
                obs = post_completion_stream(LLAMA_PORT, ids_map[w], max_new)
                results.append({
                    "engine": "llamacpp-metal",
                    "workload": w,
                    "rep": rep,
                    "load_us": int(round(load_s * 1e6)),
                    "prompt_tokens": len(ids_map[w]),
                    "max_new": max_new,
                    "obs": obs,
                    "ok": True,
                })
        finally:
            try:
                # Signal child llama-server directly so /usr/bin/time -l prints peak RSS
                cp = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True, timeout=5)
                child_pids = [int(x) for x in cp.stdout.split() if x.strip().isdigit()]
                if child_pids:
                    for cpid in child_pids:
                        try:
                            os.kill(cpid, signal.SIGTERM)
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
    rss = parse_rss_bytes(raw_log)
    # Archive clean copy of llama-server startup + RSS log
    out_log = f"bench-llamacpp-metal-r{rep}.log"
    (EVIDENCE / out_log).write_text(raw_log)
    for r in results:
        r["peak_rss_bytes"] = rss
        r["log_file"] = out_log
        r["exit_code"] = proc.returncode
    return results, tok_check


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", default="w3_short,card185,long512")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        workloads = ["w3_short"]
        reps = 1
        max_new = 16
    else:
        workloads = [x.strip() for x in args.workloads.split(",") if x.strip()]
        reps = args.reps
        max_new = args.max_new

    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    print(f"Tokenizing workloads: {workloads} ...", flush=True)
    ids_map = tokenize_with_forthbrain(
        {w: WORKLOAD_TEXTS[w] for w in workloads}, args.context
    )
    for w in workloads:
        print(f"  {w}: {len(ids_map[w])} tokens", flush=True)

    before = host_snapshot()
    all_runs = []
    llama_tok_check = None

    for rep in range(reps):
        order = ENGINES[rep % len(ENGINES):] + ENGINES[:rep % len(ENGINES)]
        print(f"\n=== Rep {rep} order: {[e[0] for e in order]} ===", flush=True)
        for ename, ekind, ecfg in order:
            if ekind == "forthbrain":
                for w in workloads:
                    print(f"  Running {ename} / {w} / r{rep} ...", flush=True)
                    r = run_forthbrain_one(ename, ecfg, w, PROMPT_DIR / f"{w}.ids", rep, max_new, args.context)
                    m = r["measured"]
                    print(f"    ok={r['ok']} load={r['meta'].get('load_us',0)/1e3:.0f}ms "
                          f"prefill={m.get('prefill_us',0)/1e3:.0f}ms "
                          f"ttft={m.get('ttft_us',0)/1e3:.0f}ms "
                          f"dec_steps={m.get('decode_steps',0)} "
                          f"dec={m.get('decode_us',0)/1e3:.0f}ms "
                          f"rss={r['peak_rss_bytes']/1024**2:.1f}MiB", flush=True)
                    all_runs.append(r)
            else:
                print(f"  Running {ename} / {workloads} / r{rep} ...", flush=True)
                lruns, tc = run_llamacpp_rep(
                    workloads, ids_map, rep, max_new, args.context,
                    check_tokenize=(rep == 0),
                )
                if tc is not None:
                    llama_tok_check = tc
                    print(f"    tokenizer cross-check vs llama-server: {tc}", flush=True)
                for r in lruns:
                    tm = r["obs"]["timings"]
                    print(f"    {r['workload']}: load={r['load_us']/1e3:.0f}ms "
                          f"prompt_ms={tm.get('prompt_ms',0):.1f} "
                          f"pred_n={tm.get('predicted_n',0)} "
                          f"pred_ms={tm.get('predicted_ms',0):.1f} "
                          f"pred_tps={tm.get('predicted_per_second',0):.2f} "
                          f"rss={r['peak_rss_bytes']/1024**2:.1f}MiB", flush=True)
                all_runs.extend(lruns)

    after = host_snapshot()
    workloads_doc = {
        "context": args.context,
        "max_new": max_new,
        "reps": reps,
        "model": MODEL,
        "workloads": {
            w: {"text_bytes": len(WORKLOAD_TEXTS[w].encode("utf-8")), "token_count": len(ids_map[w]), "token_ids": ids_map[w]}
            for w in workloads
        },
        "llamacpp_tokenizer_cross_check": llama_tok_check,
    }
    (EVIDENCE / "workloads.json").write_text(json.dumps(workloads_doc, indent=2) + "\n")
    (EVIDENCE / "bench-raw.json").write_text(json.dumps({
        "host_before": before,
        "host_after": after,
        "runs": all_runs,
    }, indent=2) + "\n")
    print("\nWrote evidence/workloads.json and evidence/bench-raw.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
