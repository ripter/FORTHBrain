#!/usr/bin/env python3
"""Collect Milestone A sequential prefill baseline measurements for Experiment 009I.4D."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build/009i4d"
SCRIPT = Path(__file__).resolve().parent / "bench-baseline-009i4d.fs"
OUT_JSON = Path(__file__).resolve().parents[1] / "baseline-performance.json"

GFORTH = shutil.which("gforth-fast") or "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast"


def parse_time_l(stderr: str) -> dict[str, int]:
    res: dict[str, int] = {}
    m_rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
    m_fp = re.search(r"(\d+)\s+peak memory footprint", stderr)
    if m_rss:
        res["max_rss_bytes"] = int(m_rss.group(1))
    if m_fp:
        res["peak_footprint_bytes"] = int(m_fp.group(1))
    return res


def run_case(kind: str, workers: int, np_toks: int, ngen: int = 8, reps: int = 3, cap: int = 320) -> dict:
    BUILD.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = f"/Users/<user>/local/gforth-1.0.2/bin:{env.get('PATH', '')}"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["FB_BASE_KIND"] = kind
    env["FB_BASE_WORKERS"] = str(workers)
    env["FB_BASE_CAP"] = str(cap)
    env["FB_BASE_NP"] = str(np_toks)
    env["FB_BASE_GEN"] = str(ngen)
    env["FB_BASE_REPS"] = str(reps)

    cmd = ["/usr/bin/time", "-l", GFORTH, str(SCRIPT)]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or "BASE_DONE" not in proc.stdout:
        raise RuntimeError(f"Baseline failed ({kind}, np={np_toks}):\n{proc.stdout}\n{proc.stderr}")

    samples = []
    for ln in proc.stdout.splitlines():
        if ln.startswith("SAMPLE "):
            rec = {}
            for kv in ln.split()[1:]:
                k, v = kv.split("=", 1)
                rec[k] = int(v)
            samples.append(rec)

    prefill_med = int(statistics.median(s["prefill_us"] for s in samples))
    ttft_med = int(statistics.median(s["ttft_us"] for s in samples))
    decode_med = int(statistics.median(s["decode_us"] for s in samples))
    ng = samples[0]["ng"]
    dec_steps = max(0, ng - 1)
    return {
        "kind": kind,
        "workers": workers,
        "batch_size": 1,
        "mode": "sequential",
        "cap": cap,
        "prompt_tokens": np_toks,
        "gen_tokens": ng,
        "reps": reps,
        "median_prefill_us": prefill_med,
        "prefill_tok_per_s": round(np_toks / (prefill_med / 1e6), 2),
        "median_ttft_us": ttft_med,
        "median_decode_us": decode_med,
        "decode_tok_per_s": round(dec_steps / (decode_med / 1e6), 2) if dec_steps > 0 and decode_med > 0 else None,
        "tok0": samples[0]["tok0"],
        "samples": samples,
        **parse_time_l(proc.stderr),
    }


def main() -> int:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    results = {
        "experiment": "009I.4D",
        "starting_commit": commit,
        "note": "Sequential prefill baseline (B=1) measured prior to engine modifications.",
        "qwen35_0_8b_nw8": [
            run_case("qwen08b", workers=8, np_toks=np_len, ngen=8, reps=3, cap=320)
            for np_len in (8, 32, 128, 256)
        ],
        "smollm2_135m_nw1": [
            run_case("smollm2", workers=1, np_toks=np_len, ngen=8, reps=3, cap=320)
            for np_len in (8, 32, 128)
        ],
        "historical_27b_reference_009i4a_009i4c": {
            "source_experiments": ["009I.4A", "009I.4C"],
            "workers": 10,
            "w2_13tok_prefill_tok_per_s": 3.91,
            "w3_55tok_prefill_tok_per_s": 3.94,
            "sustained_decode_tok_per_s": 3.61,
            "pinned_llama_cpp_w3_55tok_batch_prefill_tok_per_s": 8.05,
            "five_turn_incremental_sum_prefill_s": 41.318,
            "five_turn_incremental_turn5_ttft_s": 7.948,
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    for r in results["qwen35_0_8b_nw8"]:
        print(
            f"qwen08b np={r['prompt_tokens']:3d}: prefill={r['median_prefill_us']/1000:7.2f} ms "
            f"({r['prefill_tok_per_s']:6.2f} tok/s), decode={r['decode_tok_per_s']} tok/s, "
            f"RSS={r.get('max_rss_bytes', 0)/1e6:.1f} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
