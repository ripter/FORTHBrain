#!/usr/bin/env python3
"""Paired alternating whole-model benchmarks comparing:
  - native-r002 (best native R002 CPU, B=8)
  - metal-grouped-seq (grouped sequential Metal reference, B=1)
  - metal-grouped-b8 (grouped batched Metal, B=8)
  - metal-grouped-b16 (grouped batched Metal, B=16)

Uses 4 prompts with verified exact serialized token counts:
  short17 (~17 tok), medium55 (~55 tok), card185 (~185 tok), long512 (~512 tok).
"""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003d2"
PROMPT_DIR = TMP / "prompts"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)

PROMPTS = {
    "short17": "CPU and GPU have different execution costs. CPU and GPU have different execution costs. ",
    "medium55": (
        "In Forth, the programmer controls memory layout, stack discipline, and scheduling "
        "explicitly without hidden runtime abstractions. When pairing a Forth CPU controller "
        "with a Metal GPU backend, reducing synchronization boundaries allows independent "
        "projections to execute together in a single command buffer while keeping numerical "
        "contracts unchanged."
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
        "Immutable GGUF Q8_0 weight tensors are copied once into persistent shared Metal buffers keyed by "
        "brain generation, weight address, and shape. Mutable activation scratch buffers are pre-allocated "
        "and reused across projections with 256-byte sub-buffer alignment so consecutive ops sharing an "
        "input activation upload those bytes only once per command buffer. Every error or abort path drains "
        "any committed GPU command buffer before releasing handles or returning control, and invalidates "
        "affected recurrent and KV state so partial results can never silently feed subsequent tokens.\n\n"
        "4. Scheduling across hybrid blocks:\n"
        "Qwen3.5 combines Gated DeltaNet recurrent layers with periodic causal full-attention layers. "
        "Linear projections across prompt tokens can execute together as batched Q8_0 matrices, whereas "
        "depthwise convolution history updates, recurrent delta-rule state transitions, per-head RMSNorm, "
        "NEOX RoPE, KV cache writes, and causal grouped-query attention must advance strictly in causal "
        "token order. By overlapping independent Q8_0 GPU command buffers with CPU F16 projections within "
        "the same block, CPU and GPU work execute concurrently while preserving exact output ordering.\n\n"
        "5. Measurement methodology:\n"
        "Benchmarks alternate configurations sequentially inside a controlled single-repository workspace "
        "with identical model bytes, context capacity, worker count, sampler settings, and generation "
        "budgets. Summarize the key architectural tradeoffs in two sentences."
    ),
}

CONFIGS = [
    ("native-r002", "native", "", 8, True),
    ("metal-grouped-seq", "metal", "grouped", 1, False),
    ("metal-grouped-b8", "metal", "grouped", 8, False),
    ("metal-grouped-b16", "metal", "grouped", 16, False),
]


def host_snapshot() -> str:
    pieces = []
    for cmd in (["date", "-u"], ["sysctl", "vm.swapusage"], ["vm_stat"],
                ["ps", "-axo", "pid,rss,comm,args"]):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        lines = p.stdout.splitlines()
        if cmd[0] == "vm_stat":
            lines = lines[:15]
        if cmd[0] == "ps":
            lines = [ln for ln in lines if any(t in ln for t in ("llama-server", "acestep", "ollama", "gforth", "mlx"))]
        pieces.append("$ " + " ".join(cmd) + "\n" + "\n".join(lines))
    return "\n\n".join(pieces) + "\n"


def write_prompts() -> dict[str, str]:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k, v in PROMPTS.items():
        p = PROMPT_DIR / f"{k}.txt"
        p.write_text(v)
        paths[k] = str(p)
    return paths


def run_one(prompt_name: str, prompt_path: str, cfg_name: str, backend: str,
            mode: str, batch: int, r002: bool, rep: int, max_new: int,
            runs_per_proc: int, context: int) -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_WORKERS": "8",
        "FORTHBRAIN_BATCH_SIZE": str(batch),
        "R003_BACKEND": backend,
        "R003_METAL_MODE": mode,
        "R003_CONTEXT": str(context),
        "R003_MAX_NEW": str(max_new),
        "R003_RUNS": str(runs_per_proc),
        "R003_RELOAD": "0",
        "R003_SAMPLER": "greedy",
        "R003_PROMPT": "",
        "R003_PROMPT_FILE": prompt_path,
        "R003_LOGIT_DIR": "",
        "R003_NATIVE_ELEM": "1",
        "R003_NATIVE_R002": "1" if r002 else "0",
    })
    cmd = ["/usr/bin/time", "-l", GFORTH, str(EXP / "forth/inference-probe.fs")]
    t0 = time.monotonic()
    code, output = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=300, task=f"r003d2-bench-{cfg_name}-{prompt_name}-r{rep}",
    )
    wall_ms = (time.monotonic() - t0) * 1000.0
    if code != 0 or "R003_INFERENCE_OK" not in output:
        raise RuntimeError(f"bench {cfg_name}/{prompt_name}/r{rep} failed rc={code}:\n{output[-2000:]}")
    log_path = EVIDENCE / f"bench-{prompt_name}-{cfg_name}-r{rep}.log"
    log_path.write_text(
        f"# config={cfg_name} backend={backend} mode={mode} batch={batch} r002={int(r002)} "
        f"prompt={prompt_name} rep={rep} max_new={max_new} runs={runs_per_proc} context={context} "
        f"wall_ms={wall_ms:.3f}\n"
        f"# cmd={json.dumps(cmd)}\n# model={MODEL}\n"
        f"# prompt_file={prompt_path}\n" + output
    )
    m = re.search(r"prompt_tokens=(\d+)", output)
    pt = int(m.group(1)) if m else -1
    return {
        "config": cfg_name, "prompt": prompt_name, "prompt_tokens": pt,
        "rep": rep, "log": str(log_path.relative_to(EXP)), "wall_ms": wall_ms,
    }


def main() -> int:
    quick = "--quick" in sys.argv
    reps = 1 if quick else 3
    max_new = 4 if quick else 16
    runs_per_proc = 2  # run 0 warmup, run 1 warm measured
    context = 1024
    prompt_names = ("short17", "medium55") if quick else ("short17", "medium55", "card185", "long512")

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    prompt_paths = write_prompts()

    if not quick:
        (EVIDENCE / "host-resources-before-bench.txt").write_text(host_snapshot())

    entries = []
    for pname in prompt_names:
        for rep in range(reps):
            order = CONFIGS[rep % len(CONFIGS):] + CONFIGS[:rep % len(CONFIGS)]
            for cfg_name, backend, mode, bsz, r002 in order:
                print(f"running {pname} rep={rep} {cfg_name} (B={bsz}, max_new={max_new})", flush=True)
                ent = run_one(pname, prompt_paths[pname], cfg_name, backend, mode, bsz,
                              r002, rep, max_new, runs_per_proc, context)
                entries.append(ent)
                print(f"  done pt={ent['prompt_tokens']} wall={ent['wall_ms']:.0f}ms", flush=True)

    if not quick:
        (EVIDENCE / "host-resources-after-bench.txt").write_text(host_snapshot())
    assert bench_pids.verify_no_owned(PID_DIR), "owned benchmark process remains alive"

    manifest = {
        "ok": True, "quick": quick, "model": MODEL, "context": context,
        "reps": reps, "max_new": max_new, "runs_per_process": runs_per_proc,
        "prompts": PROMPTS, "entries": entries,
    }
    if not quick:
        (EVIDENCE / "bench-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"benchmarks complete: {len(entries)} invocations", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())