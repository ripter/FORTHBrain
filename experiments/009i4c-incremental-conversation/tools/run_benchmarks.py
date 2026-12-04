#!/usr/bin/env python3
"""Controlled 5-turn conversation benchmark runner for Experiment 009I.4C."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build/009i4c"
BENCH_FS = Path(__file__).resolve().parent / "bench-conversation-009i4c.fs"

MODELS = {
    "smollm2": {
        "kind": "smollm2",
        "path": str(ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"),
        "workers": 1,
        "chat_id": "smollm2",
        "reps": 3,
    },
    "qwen08b": {
        "kind": "qwen08b",
        "path": "/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
        "workers": 8,
        "chat_id": "qwen38-27b",
        "reps": 3,
    },
    "qwen27b": {
        "kind": "qwen27b",
        "path": "/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf",
        "workers": 10,
        "chat_id": "qwen38-27b",
        "reps": 1,
    },
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_time_l(stderr: str) -> dict[str, int]:
    res: dict[str, int] = {}
    m_rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
    m_fp = re.search(r"(\d+)\s+peak memory footprint", stderr)
    if m_rss:
        res["max_rss_bytes"] = int(m_rss.group(1))
    if m_fp:
        res["peak_footprint_bytes"] = int(m_fp.group(1))
    return res


def parse_turns(stdout: str) -> list[dict]:
    turns = []
    for line in stdout.splitlines():
        if not line.startswith("TURN "):
            continue
        m_reply = re.search(r"reply=\[(.*)\]$", line)
        reply = m_reply.group(1) if m_reply else ""
        head = line[: m_reply.start()] if m_reply else line
        rec: dict = {"reply": reply}
        for tok in head.split()[1:]:
            k, v = tok.split("=", 1)
            if k in {"replay_reason", "ids"}:
                rec[k] = v
            else:
                rec[k] = int(v)
        dec_calls = rec["decode_fwd_calls"]
        dec_us = rec["decode_us"]
        rec["decode_tok_s"] = round(dec_calls / (dec_us / 1e6), 4) if dec_calls > 0 and dec_us > 0 else None
        turns.append(rec)
    return turns


def run_one(model_key: str, mode: str, rep: int, chat_id: str | None = None) -> dict:
    cfg = MODELS[model_key]
    tag = f"{model_key}_{chat_id or cfg['chat_id']}_{mode}_r{rep}"
    hid_p = BUILD / f"{tag}_hidden.bin"
    log_p = BUILD / f"{tag}_logits.bin"
    out_p = BUILD / f"{tag}.log"

    env = dict(os.environ)
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["FB_BENCH_MODEL_KIND"] = cfg["kind"]
    env["FB_BENCH_MODEL_PATH"] = cfg["path"]
    env["FB_BENCH_MODE"] = mode
    env["FB_BENCH_WORKERS"] = str(cfg["workers"])
    env["FB_BENCH_CAP"] = "256"
    env["FB_BENCH_CHAT_ID"] = chat_id or cfg["chat_id"]
    env["FB_DUMP_HIDDEN"] = str(hid_p)
    env["FB_DUMP_LOGITS"] = str(log_p)

    cmd = ["/usr/bin/time", "-l", "gforth-fast", str(BENCH_FS)]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    out_p.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
    if proc.returncode != 0 or "BENCH_DONE" not in proc.stdout:
        raise RuntimeError(f"Benchmark {tag} failed rc={proc.returncode}\n{proc.stderr[-2000:]}\n{proc.stdout[-2000:]}")

    turns = parse_turns(proc.stdout)
    assert len(turns) == 5, f"expected 5 turns, got {len(turns)} for {tag}"
    rss = parse_time_l(proc.stderr)
    return {
        "tag": tag,
        "mode": mode,
        "rep": rep,
        "chat_id": chat_id or cfg["chat_id"],
        "workers": cfg["workers"],
        "turns": turns,
        "sum_prompt_tokens": sum(t["prompt_tokens"] for t in turns),
        "sum_reused_tokens": sum(t["reused_tokens"] for t in turns),
        "sum_new_prompt_tokens": sum(t["new_prompt_tokens"] for t in turns),
        "sum_prefill_us": sum(t["prefill_us"] for t in turns),
        "sum_ttft_us": sum(t["ttft_us"] for t in turns),
        "sum_decode_us": sum(t["decode_us"] for t in turns),
        "sum_total_us": sum(t["total_us"] for t in turns),
        "turn5_hidden_sha256": sha256_file(hid_p),
        "turn5_logits_sha256": sha256_file(log_p),
        **rss,
    }


def summarize_runs(runs: list[dict]) -> dict:
    n_turns = 5
    per_turn = []
    for ti in range(n_turns):
        ts = [r["turns"][ti] for r in runs]
        med_prefill = int(statistics.median(t["prefill_us"] for t in ts))
        med_ttft = int(statistics.median(t["ttft_us"] for t in ts))
        med_decode = int(statistics.median(t["decode_us"] for t in ts))
        med_total = int(statistics.median(t["total_us"] for t in ts))
        dec_calls = ts[0]["decode_fwd_calls"]
        per_turn.append({
            "turn": ti + 1,
            "prompt_tokens": ts[0]["prompt_tokens"],
            "reused_tokens": ts[0]["reused_tokens"],
            "new_prompt_tokens": ts[0]["new_prompt_tokens"],
            "full_replay": bool(ts[0]["full_replay"]),
            "replay_reason": ts[0]["replay_reason"],
            "gen_tokens": ts[0]["gen_tokens"],
            "decode_fwd_calls": dec_calls,
            "median_prefill_us": med_prefill,
            "median_ttft_us": med_ttft,
            "median_decode_us": med_decode,
            "median_decode_tok_s": round(dec_calls / (med_decode / 1e6), 4) if dec_calls > 0 and med_decode > 0 else None,
            "median_total_us": med_total,
            "ids": ts[0]["ids"],
            "reply": ts[0]["reply"],
        })
    return {
        "reps": len(runs),
        "median_sum_prefill_us": int(statistics.median(r["sum_prefill_us"] for r in runs)),
        "median_sum_ttft_us": int(statistics.median(r["sum_ttft_us"] for r in runs)),
        "median_sum_decode_us": int(statistics.median(r["sum_decode_us"] for r in runs)),
        "median_sum_total_us": int(statistics.median(r["sum_total_us"] for r in runs)),
        "median_max_rss_bytes": int(statistics.median(r["max_rss_bytes"] for r in runs)),
        "sum_prompt_tokens": runs[0]["sum_prompt_tokens"],
        "sum_reused_tokens": runs[0]["sum_reused_tokens"],
        "sum_new_prompt_tokens": runs[0]["sum_new_prompt_tokens"],
        "turn5_hidden_sha256": runs[0]["turn5_hidden_sha256"],
        "turn5_logits_sha256": runs[0]["turn5_logits_sha256"],
        "per_turn": per_turn,
        "raw_runs": runs,
    }


def main() -> int:
    BUILD.mkdir(parents=True, exist_ok=True)
    keys = sys.argv[1:] or ["smollm2", "qwen08b", "qwen27b"]
    out_path = BUILD / "benchmark_raw.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for key in keys:
        cfg = MODELS[key]
        print(f"=== Benchmarking {key} ({cfg['workers']}w, chat={cfg['chat_id']}, reps={cfg['reps']}) ===", flush=True)
        forced_runs = [run_one(key, "forced", r + 1) for r in range(cfg["reps"])]
        inc_runs = [run_one(key, "incremental", r + 1) for r in range(cfg["reps"])]
        forced_sum = summarize_runs(forced_runs)
        inc_sum = summarize_runs(inc_runs)

        assert forced_sum["turn5_hidden_sha256"] == inc_sum["turn5_hidden_sha256"], (
            f"{key}: Turn-5 hidden SHA mismatch!"
        )
        assert forced_sum["turn5_logits_sha256"] == inc_sum["turn5_logits_sha256"], (
            f"{key}: Turn-5 logits SHA mismatch!"
        )
        for tf, ti in zip(forced_sum["per_turn"], inc_sum["per_turn"]):
            assert tf["ids"] == ti["ids"], f"{key} turn {tf['turn']} ids mismatch: {tf['ids']} != {ti['ids']}"

        speedup_prefill = round(forced_sum["median_sum_prefill_us"] / inc_sum["median_sum_prefill_us"], 3)
        speedup_ttft = round(forced_sum["median_sum_ttft_us"] / inc_sum["median_sum_ttft_us"], 3)
        speedup_total = round(forced_sum["median_sum_total_us"] / inc_sum["median_sum_total_us"], 3)
        t5_ttft_speedup = round(
            forced_sum["per_turn"][4]["median_ttft_us"] / inc_sum["per_turn"][4]["median_ttft_us"], 3
        )

        results[key] = {
            "model_path": cfg["path"],
            "workers": cfg["workers"],
            "chat_id": cfg["chat_id"],
            "forced": forced_sum,
            "incremental": inc_sum,
            "turn5_hidden_sha256_identical": True,
            "turn5_logits_sha256_identical": True,
            "all_turns_greedy_ids_identical": True,
            "cumulative_prefill_speedup": speedup_prefill,
            "cumulative_ttft_speedup": speedup_ttft,
            "cumulative_total_speedup": speedup_total,
            "turn5_ttft_speedup": t5_ttft_speedup,
        }
        print(
            f"  {key}: prefill {forced_sum['median_sum_prefill_us']/1e6:.3f}s -> "
            f"{inc_sum['median_sum_prefill_us']/1e6:.3f}s ({speedup_prefill}x), "
            f"Turn5 TTFT {t5_ttft_speedup}x, SHA-256 identical=True, "
            f"Turn5 reply={inc_sum['per_turn'][4]['reply']!r}",
            flush=True,
        )

    if "qwen08b" in keys:
        print("=== Checking native qwen35-0.8b template fallback ===", flush=True)
        fb_run = run_one("qwen08b", "incremental", 1, chat_id="qwen35-0.8b")
        results["qwen08b_native_template_fallback"] = fb_run
        print(
            f"  qwen35-0.8b Turn 2 reason={fb_run['turns'][1]['replay_reason']} "
            f"reused={fb_run['turns'][1]['reused_tokens']} "
            f"Turn5 reply={fb_run['turns'][4]['reply']!r}",
            flush=True,
        )

    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
