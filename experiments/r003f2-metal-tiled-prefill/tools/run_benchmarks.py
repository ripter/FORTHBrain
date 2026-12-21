#!/usr/bin/env python3
"""R003.F.2 Milestone 4 — Whole-model rotated sequential benchmark campaign.

Suites:
  08b : w3_short, card185, long512 (3 rotated reps, nw=8, ctx=4096, max_new=48)
  27b : w3_short, card185, long512 (3 rotated reps, nw=10, ctx=4096, max_new=48, exact R003.E IDs)
  long: long1200 (~1,200-1,400 tokens, 2 rotated reps, nw=10, ctx=4096, max_new=16)
  inc : 2-turn incremental continuation on 27B (card185 -> +~40 tokens)
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f2"
PID_DIR = TMP / "pids"
PROMPT_DIR = TMP / "bench-prompts"

GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
R003E_WORKLOADS = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"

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

LONG1200_TEXT = (
    WORKLOAD_TEXTS["card185"]
    + "Hold position for a two-hour telemetry sweep while running coolant diagnostics; reserve delta-v for Ganymede intercept.\n"
    + "<|im_end|>\n<|im_start|>user\n"
    + "Copy that, Captain. Here is the archived engineering review for our shipboard inference core:\n\n"
    + WORKLOAD_TEXTS["long512"]
    + "\n\nAnd here is the second mission log covering tiled quantization scheduling across long contexts:\n\n"
    + WORKLOAD_TEXTS["long512"]
    + "\n\nNow summarize in two concise sentences how weight reuse scales across our 1,200-token log.<|im_end|>\n<|im_start|>assistant\n"
)

INC_FOLLOWUP_SUFFIX = (
    "Recommend holding course for Ganymede while logging the relay coordinates.\n"
    "<|im_end|>\n<|im_start|>user\n"
    "Understood. Give me the exact two-step coolant purge checklist before our Ganymede burn.<|im_end|>\n<|im_start|>assistant\n"
)

ENGINES = [
    ("fb-cpu-r002",            {"backend": "native", "kernel": "none",   "batch": 8,  "r002": 1}),
    ("fb-metal-r002-b16-f1",   {"backend": "metal",  "kernel": "opt_f1", "batch": 16, "r002": 1}),
    ("fb-metal-r002-b16-opt",  {"backend": "metal",  "kernel": "opt",    "batch": 16, "r002": 1}),
    ("fb-metal-r002-b32-opt",  {"backend": "metal",  "kernel": "opt",    "batch": 32, "r002": 1}),
]

INC_ENGINES = [
    ("fb-metal-r002-b16-f1",   {"backend": "metal", "kernel": "opt_f1", "batch": 16, "r002": 1}),
    ("fb-metal-r002-b16-opt",  {"backend": "metal", "kernel": "opt",    "batch": 16, "r002": 1}),
    ("fb-metal-r002-b32-opt",  {"backend": "metal", "kernel": "opt",    "batch": 32, "r002": 1}),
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
    try:
        p = subprocess.run(["ps", "-axo", "pid,pcpu,rss,comm,args"], capture_output=True, text=True, timeout=15)
        if p.returncode == 0:
            orb = 0.0
            svcs = []
            for ln in p.stdout.splitlines():
                if any(t in ln for t in ("llama-server", "acestep", "ollama", "gforth-fast", "mlx", "OrbStack Helper")):
                    svcs.append(ln[:160])
                    if "OrbStack Helper" in ln:
                        parts = ln.split()
                        if len(parts) > 1:
                            try:
                                orb += float(parts[1])
                            except ValueError:
                                pass
            snap["services"] = svcs
            snap["orbstack_cpu_pct"] = round(orb, 1)
    except Exception as e:
        snap["services_error"] = str(e)
    return snap


def parse_rss_bytes(text: str) -> int:
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    return int(m.group(1)) if m else 0


def parse_footprint_bytes(text: str) -> int:
    m = re.search(r"(\d+)\s+peak memory footprint", text)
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


def tokenize_model(mtag: str, model: str, texts: dict[str, str], ctx: int) -> dict[str, list[int]]:
    pdir = PROMPT_DIR / mtag
    pdir.mkdir(parents=True, exist_ok=True)
    tok_script = TMP / f"tokenize-{mtag}.fs"
    lines = [
        "require ../../../forthbrain.fs",
        f's" {model}" {ctx} fb-load',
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
        tp = pdir / f"{name}.txt"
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
        timeout=120, task=f"r003f2-tok-{mtag}",
    )
    assert code == 0, f"tokenize {mtag} failed:\n{out[-1200:]}"
    ids_map = {}
    for ln in out.splitlines():
        if ln.startswith("TOK "):
            parts = ln.split()
            name, count = parts[1], int(parts[2])
            ids = [int(x) for x in parts[3].split(",") if x]
            assert len(ids) == count
            ids_map[name] = ids
            (pdir / f"{name}.ids").write_text(" ".join(str(x) for x in ids) + "\n")
    return ids_map


def run_one(mtag: str, model: str, workers: int, engine: str, cfg: dict,
            workload: str, ids_file: Path, rep: int, max_new: int, ctx: int,
            reuse: int = 0, inc_file: Path | None = None, log_prefix: str = "bench") -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "B_MODEL": model,
        "B_PROMPT_FILE": str(ids_file),
        "B_BACKEND": cfg["backend"],
        "B_KERNEL": cfg["kernel"],
        "B_WORKERS": str(workers),
        "B_BATCH": str(cfg["batch"]),
        "B_CONTEXT": str(ctx),
        "B_MAX_NEW": str(max_new),
        "B_R002": str(cfg["r002"]),
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
        "FORTHBRAIN_METAL_KERNEL": cfg["kernel"] if cfg["backend"] == "metal" else "opt",
        "B_REUSE": str(reuse),
        "B_WARMUP": "1",
    })
    if inc_file:
        env["B_INC_FILE"] = str(inc_file)
    h_pre = host_snapshot()
    cmd = ["/usr/bin/time", "-l", GFORTH, str(EXP / "forth/bench-driver.fs")]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=900, task=f"r003f2-{log_prefix}-{mtag}-{engine}-{workload}-r{rep}",
    )
    wall_s = time.monotonic() - t0
    log_name = f"{log_prefix}-{mtag}-{engine}-{workload}-r{rep}.log"
    (EVIDENCE / log_name).write_text(out)
    res = {
        "model_tag": mtag,
        "engine": engine,
        "workload": workload,
        "rep": rep,
        "exit_code": code,
        "process_wall_s": round(wall_s, 3),
        "peak_rss_bytes": parse_rss_bytes(out),
        "peak_footprint_bytes": parse_footprint_bytes(out),
        "host_loadavg_pre": h_pre.get("loadavg"),
        "orbstack_cpu_pct_pre": h_pre.get("orbstack_cpu_pct"),
        "log_file": log_name,
        "meta": parse_kv(out, "META "),
        "warmup": parse_kv(out, "WARMUP "),
        "measured": parse_kv(out, "MEASURED "),
        "ok": (code == 0 and "BENCH_DONE" in out and bool(parse_kv(out, "MEASURED "))),
    }
    if inc_file:
        res["turn2"] = parse_kv(out, "TURN2 ")
    return res


def run_suite(mtag: str, model: str, workers: int, reps: int = 3, max_new: int = 48, ctx: int = 4096) -> None:
    workloads = ["w3_short", "card185", "long512"]
    print(f"\n=== Preparing workloads for {mtag} ===", flush=True)
    if mtag == "27b" and R003E_WORKLOADS.exists():
        r3e = json.loads(R003E_WORKLOADS.read_text())
        ids_map = {w: r3e["workloads"][w]["token_ids"] for w in workloads}
        pdir = PROMPT_DIR / mtag
        pdir.mkdir(parents=True, exist_ok=True)
        for w in workloads:
            (pdir / f"{w}.ids").write_text(" ".join(str(x) for x in ids_map[w]) + "\n")
        print("  Reused EXACT R003.E token IDs for 27B:", {w: len(ids_map[w]) for w in workloads}, flush=True)
    else:
        ids_map = tokenize_model(mtag, model, WORKLOAD_TEXTS, ctx)
        print(f"  Tokenized {mtag}:", {w: len(ids_map[w]) for w in workloads}, flush=True)

    before = host_snapshot()
    runs = []
    for rep in range(reps):
        order = ENGINES[rep % len(ENGINES):] + ENGINES[:rep % len(ENGINES)]
        print(f"  [{mtag}] Rep {rep} order: {[e[0] for e in order]}", flush=True)
        for ename, ecfg in order:
            for w in workloads:
                r = run_one(mtag, model, workers, ename, ecfg, w, PROMPT_DIR / mtag / f"{w}.ids", rep, max_new, ctx)
                m = r["measured"]
                pt = m.get("prefill_us", 0)
                dt = m.get("decode_us", 0)
                ds = m.get("decode_steps", 0)
                np_tok = m.get("prompt_tokens", 0)
                ptps = (np_tok / (pt / 1e6)) if pt > 0 else 0
                dtps = (ds / (dt / 1e6)) if dt > 0 else 0
                print(f"    {ename:22s} {w:9s} r{rep}: ok={r['ok']} "
                      f"prefill={ptps:6.2f} tok/s  decode={dtps:5.2f} tok/s  "
                      f"gpu_exec={m.get('gpu_exec_us',0)/1e3:6.1f}ms  orb={r.get('orbstack_cpu_pct_pre')}%", flush=True)
                runs.append(r)
    after = host_snapshot()
    doc = {
        "model_tag": mtag, "model": model, "workers": workers, "context": ctx,
        "max_new": max_new, "reps": reps,
        "workloads": {w: {"token_count": len(ids_map[w]), "token_ids": ids_map[w]} for w in workloads},
        "host_before": before, "host_after": after, "runs": runs,
    }
    (EVIDENCE / f"bench-{mtag}-raw.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Wrote evidence/bench-{mtag}-raw.json", flush=True)


def run_long_27b(reps: int = 2, max_new: int = 16, ctx: int = 4096) -> None:
    print("\n=== Preparing long1200 + inc27b workloads ===", flush=True)
    ids_map = tokenize_model("27b-ext", MODEL_27B, {
        "long1200": LONG1200_TEXT,
        "inc_suffix": INC_FOLLOWUP_SUFFIX,
    }, ctx)
    r3e = json.loads(R003E_WORKLOADS.read_text())
    card_ids = r3e["workloads"]["card185"]["token_ids"]
    t1_file = PROMPT_DIR / "27b-ext" / "card185_t1.ids"
    t1_file.write_text(" ".join(str(x) for x in card_ids) + "\n")
    t2_ids = card_ids + ids_map["inc_suffix"]
    t2_file = PROMPT_DIR / "27b-ext" / "card185_t2.ids"
    t2_file.write_text(" ".join(str(x) for x in t2_ids) + "\n")
    l_file = PROMPT_DIR / "27b-ext" / "long1200.ids"
    print(f"  long1200={len(ids_map['long1200'])} tok, inc_t1={len(card_ids)} tok, inc_t2={len(t2_ids)} tok", flush=True)

    before = host_snapshot()
    runs = []
    for rep in range(reps):
        order = ENGINES[rep % len(ENGINES):] + ENGINES[:rep % len(ENGINES)]
        for ename, ecfg in order:
            r = run_one("27b", MODEL_27B, 10, ename, ecfg, "long1200", l_file, rep, max_new, ctx, log_prefix="benchlong")
            m = r["measured"]
            ptps = (m.get("prompt_tokens", 0) / (m.get("prefill_us", 1) / 1e6)) if m.get("prefill_us", 0) > 0 else 0
            dtps = (m.get("decode_steps", 0) / (m.get("decode_us", 1) / 1e6)) if m.get("decode_us", 0) > 0 else 0
            print(f"    {ename:22s} long1200 r{rep}: prefill={ptps:6.2f} tok/s decode={dtps:5.2f} tok/s "
                  f"gpu_exec={m.get('gpu_exec_us',0)/1e3:6.1f}ms orb={r.get('orbstack_cpu_pct_pre')}%", flush=True)
            runs.append(r)
    after = host_snapshot()
    (EVIDENCE / "bench-27b-long-raw.json").write_text(json.dumps({
        "model_tag": "27b", "model": MODEL_27B, "workers": 10, "context": ctx,
        "max_new": max_new, "reps": reps,
        "workload": {"name": "long1200", "token_count": len(ids_map["long1200"]), "token_ids": ids_map["long1200"]},
        "host_before": before, "host_after": after, "runs": runs,
    }, indent=2) + "\n")

    inc_runs = []
    for ename, ecfg in INC_ENGINES:
        r = run_one("27b", MODEL_27B, 10, ename, ecfg, "inc_card", t1_file, 0, 16, ctx,
                    reuse=1, inc_file=t2_file, log_prefix="benchinc")
        t2 = r.get("turn2", {})
        ptps2 = (t2.get("new_prompt_tokens", 0) / (t2.get("prefill_us", 1) / 1e6)) if t2.get("prefill_us", 0) > 0 else 0
        print(f"    INC {ename:22s}: reused={t2.get('reused_tokens')} new={t2.get('new_prompt_tokens')} "
              f"reason={t2.get('reason')} t2_ttft={t2.get('ttft_us',0)/1e3:.1f}ms new_prefill={ptps2:.2f} tok/s", flush=True)
        inc_runs.append(r)
    (EVIDENCE / "bench-27b-incremental.json").write_text(json.dumps({
        "model_tag": "27b", "t1_tokens": len(card_ids), "t2_tokens": len(t2_ids),
        "new_tokens": len(ids_map["inc_suffix"]), "runs": inc_runs,
    }, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="08b,27b,long")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--context", type=int, default=4096)
    args = ap.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    targets = [t.strip() for t in args.models.split(",") if t.strip()]
    if "08b" in targets:
        run_suite("08b", MODEL_08B, 8, args.reps, args.max_new, args.context)
    if "27b" in targets:
        run_suite("27b", MODEL_27B, 10, args.reps, args.max_new, args.context)
    if "long" in targets:
        run_long_27b(reps=min(args.reps, 2), max_new=16, ctx=args.context)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
