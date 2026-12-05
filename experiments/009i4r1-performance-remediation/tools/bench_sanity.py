#!/usr/bin/env python3
"""Bounded built-in-path performance sanity check for 009I.4R.1.

Reuses the archived 009I.4D five-turn conversation benchmark without modifying
it, then compares median endpoint times with the archived 009I.4D results.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
BENCH = ROOT / "experiments/009i4d-batched-prefill/tools/bench-conversation-009i4d.fs"
ARCHIVED = ROOT / "experiments/009i4d-batched-prefill/incremental-conversation-benchmarks.json"
GFORTH = "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast"


def env(kind: str, mode: str, batch: int, chat_id: str | None = None) -> dict[str, str]:
    e = dict(os.environ)
    e.update(
        FORTHBRAIN_LIBDIR=str(ROOT / "build"),
        XDG_CACHE_HOME=str(ROOT / "build/gforth-cache-009"),
        OPENBLAS_NUM_THREADS="1",
        FB_BENCH_MODEL_KIND=kind,
        FB_BENCH_MODE=mode,
        FB_BENCH_BATCH=str(batch),
        FB_BENCH_CAP="256",
    )
    if chat_id:
        e["FB_BENCH_CHAT_ID"] = chat_id
    else:
        e.pop("FB_BENCH_CHAT_ID", None)
    e.pop("FORTHBRAIN_PORTABLE_CORE", None)
    e.pop("FORTHBRAIN_BATCH_SIZE", None)
    return e


def run(kind: str, mode: str, batch: int, reps: int = 3, chat_id: str | None = None) -> dict:
    samples = []
    meta = {}
    for rep in range(reps):
        proc = subprocess.run(
            [GFORTH, str(BENCH)],
            cwd=ROOT,
            env=env(kind, mode, batch, chat_id),
            capture_output=True,
            text=True,
            timeout=600,
        )
        out = proc.stdout + proc.stderr
        if proc.returncode != 0 or "BENCH_DONE" not in out:
            raise SystemExit(f"bench failed {kind} {mode} B={batch} rep={rep}\n{out[-6000:]}")
        for line in out.splitlines():
            if line.startswith("BENCH_META "):
                for tok in line.split()[1:]:
                    k, v = tok.split("=", 1)
                    meta[k] = v
            elif line.startswith("TURN "):
                body, marker, reply = line.partition(" reply=[")
                row = {"reply": reply[:-1] if marker and reply.endswith("]") else reply}
                for tok in body.split()[1:]:
                    k, v = tok.split("=", 1)
                    try:
                        row[k] = int(v)
                    except ValueError:
                        row[k] = v
                samples.append(row)
        if len(samples) != 5 * (rep + 1):
            raise SystemExit(f"unexpected turn count for {kind} rep={rep}: {len(samples)}")
    nturn = 5
    per_turn = []
    for turn in range(nturn):
        rows = [samples[r * nturn + turn] for r in range(reps)]
        per_turn.append({
            "turn": turn + 1,
            "median_prefill_us": int(statistics.median(r["prefill_us"] for r in rows)),
            "median_ttft_us": int(statistics.median(r["ttft_us"] for r in rows)),
            "median_decode_us": int(statistics.median(r["decode_us"] for r in rows)),
            "median_total_us": int(statistics.median(r["total_us"] for r in rows)),
            "effective_batch": sorted({r["eff_batch"] for r in rows}),
            "batch_fallback": sorted({r["batch_fb"] for r in rows}),
            "replay_reason": sorted({r["replay_reason"] for r in rows}),
            "reused_tokens": [r["reused_tokens"] for r in rows],
            "reply": rows[0]["reply"],
        })
    return {
        "kind": kind,
        "mode": mode,
        "batch_size": batch,
        "chat_id": chat_id,
        "reps": reps,
        "meta": meta,
        "median_sum_prefill_us": sum(t["median_prefill_us"] for t in per_turn),
        "median_sum_ttft_us": sum(t["median_ttft_us"] for t in per_turn),
        "median_sum_decode_us": sum(t["median_decode_us"] for t in per_turn),
        "median_sum_total_us": sum(t["median_total_us"] for t in per_turn),
        "median_turn5_ttft_us": per_turn[-1]["median_ttft_us"],
        "turn5_reply": per_turn[-1]["reply"],
        "effective_batches": sorted({b for t in per_turn for b in t["effective_batch"]}),
        "batch_fallbacks": sorted({r for t in per_turn for r in t["batch_fallback"]}),
        "replay_reasons": sorted({r for t in per_turn for r in t["replay_reason"]}),
        "per_turn": per_turn,
    }


def main() -> int:
    arch = json.loads(ARCHIVED.read_text())
    baseline = arch["qwen35_0_8b_nw8"]["inc_bat_b8"]
    results = {
        "experiment": "009I.4R.1",
        "purpose": "bounded sanity check of the ordinary built-in execution path",
        "archived_baseline": {
            "source": str(ARCHIVED.relative_to(ROOT)),
            "mode": baseline["mode"],
            "batch_size": baseline["batch_size"],
            "median_sum_prefill_us": baseline["median_sum_prefill_us"],
            "median_sum_ttft_us": baseline["median_sum_ttft_us"],
            "median_sum_decode_us": baseline["median_sum_decode_us"],
            "median_sum_total_us": baseline["median_sum_total_us"],
            "median_turn5_ttft_us": baseline["median_turn5_ttft_us"],
        },
        "runs": [],
    }
    for kind, mode, batch in [
        ("qwen08b", "incremental", 8),
        ("qwen08b", "forced", 8),
        ("smollm2", "incremental", 8),
    ]:
        chat_id = "qwen38-27b" if kind == "qwen08b" else None
        results["runs"].append(run(kind, mode, batch, chat_id=chat_id))
    current = results["runs"][0]
    ratios = {
        key: round(current[key] / results["archived_baseline"][key], 4)
        for key in (
            "median_sum_prefill_us",
            "median_sum_ttft_us",
            "median_sum_decode_us",
            "median_sum_total_us",
            "median_turn5_ttft_us",
        )
    }
    results["qwen08b_incremental_vs_archived_ratio"] = ratios
    results["material_regression"] = any(r > 1.35 for r in ratios.values())
    reused_after_first = [
        values for turn in current["per_turn"][1:] for values in turn["reused_tokens"]
    ]
    results["normal_batching_and_reuse"] = (
        current["effective_batches"] == [8]
        and current["batch_fallbacks"] == ["none"]
        and set(current["replay_reasons"]) <= {"empty-state", "none"}
        and bool(reused_after_first)
        and all(v > 0 for v in reused_after_first)
    )
    results["status"] = (
        "ok" if not results["material_regression"] and results["normal_batching_and_reuse"] else "review"
    )
    out = EXP / "performance-sanity-results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: results[k] for k in (
        "status",
        "qwen08b_incremental_vs_archived_ratio",
        "material_regression",
        "normal_batching_and_reuse",
    )}, indent=2))
    for r in results["runs"]:
        print(f"{r['kind']} {r['mode']} B={r['batch_size']} "
              f"prefill={r['median_sum_prefill_us']} ttft={r['median_sum_ttft_us']} "
              f"decode={r['median_sum_decode_us']} total={r['median_sum_total_us']} "
              f"eff={r['effective_batches']} fb={r['batch_fallbacks']} reasons={r['replay_reasons']}")
    return 0 if results["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
