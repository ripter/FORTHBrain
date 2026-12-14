#!/usr/bin/env python3
"""FORTHBrain 011A — Bounded fair CPU benchmark orchestrator (Qwen3.8-27B).

Two-stage sequential measurement design:
  Stage 1: Thread screening across [8, 10, 12, 16] threads (1 warmup + 2 reps)
           for both 55-token W3 and 185-token CARD synthetic prompts.
  Stage 2: Confirmation runs (1 warmup + 5 reps) at matched 10 threads and at
           each engine's best Stage 1 thread count (deduplicated).

Ordering guarantees:
  All FORTHBrain runs execute BEFORE llama.cpp (repack=0), which executes BEFORE
  llama.cpp (repack=1, ~55.8 GiB RSS), preventing macOS memory-compressor
  carryover from biasing FORTHBrain or llama.cpp repack=0.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests import fb_config

_pids_spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_pids_spec)
_pids_spec.loader.exec_module(bench_pids)

OUT_DIR = ROOT / "experiments" / "011a-public-release-engineering"
LOG_DIR = OUT_DIR / "logs"
LLAMA_BIN = ROOT / "build" / "tmp" / "011a" / "llama-bench-011a"
FB_PROBE = ROOT / "experiments" / "011a-public-release-engineering" / "probes" / "forthbrain-bench-011a.fs"
THREADS = [8, 10, 12, 16]


def median(vals: list[float]) -> float:
    return float(statistics.median(vals))


def stdev(vals: list[float]) -> float:
    return float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0


def summarize_group(rows: list[dict], rss_bytes: int | None) -> dict:
    pf = [r["prefill_us"] / 1000.0 for r in rows]
    dfwd = [r["decode_fwd_us"] / 1000.0 for r in rows]
    de2e = [r["decode_us"] / 1000.0 for r in rows]
    ttft = [r["ttft_us"] / 1000.0 for r in rows]
    np_toks = rows[0]["np"]
    ng = rows[0]["gen"]
    fwd = rows[0]["fwd_calls"]

    def stats(xs: list[float]) -> dict:
        med = median(xs)
        mn = float(statistics.mean(xs))
        sd = stdev(xs)
        return {
            "n": len(xs),
            "values": [round(v, 3) for v in xs],
            "min": round(min(xs), 3),
            "median": round(med, 3),
            "max": round(max(xs), 3),
            "mean": round(mn, 3),
            "stdev": round(sd, 3),
            "cv_pct": round(100.0 * sd / mn, 3) if mn > 0 else 0.0,
        }

    med_pf_s = median(pf) / 1000.0
    med_dfwd_s = median(dfwd) / 1000.0
    med_de2e_s = median(de2e) / 1000.0
    return {
        "n": len(rows),
        "prompt_tokens": np_toks,
        "generated_tokens": ng,
        "committed_decode_steps": fwd,
        "prefill_ms": stats(pf),
        "ttft_ms": stats(ttft),
        "decode_fwd_ms": stats(dfwd),
        "decode_e2e_ms": stats(de2e),
        "prefill_tok_per_s_median": round(np_toks / med_pf_s, 3),
        "committed_decode_step_fwd_tok_s_median": round(fwd / med_dfwd_s, 3) if med_dfwd_s > 0 else 0.0,
        "committed_decode_step_e2e_tok_s_median": round(fwd / med_de2e_s, 3) if med_de2e_s > 0 else 0.0,
        "sampled_tok_per_decode_s_median": round(ng / med_de2e_s, 3) if med_de2e_s > 0 else 0.0,
        "max_rss_bytes": rss_bytes,
        "ids": sorted({r["ids"] for r in rows}),
    }


def run_tracked(tracker, cmd: list[str], env: dict[str, str], task_name: str, timeout: int = 1800) -> tuple[int, str, int | None]:
    wrapped = ["/usr/bin/time", "-l"] + cmd
    proc = subprocess.Popen(
        wrapped,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    tracker.record_child(proc.pid, task=task_name)
    try:
        out, err = proc.communicate(timeout=timeout)
    finally:
        tracker.cleanup_owned()
    combined = out + "\n" + err
    rss_match = re.search(r"(\d+)\s+maximum resident set size", err)
    rss_bytes = int(rss_match.group(1)) if rss_match else None
    if rss_bytes is None:
        m2 = re.search(r"BENCH_RSS.*?max_rss_bytes=(\d+)", out)
        if m2:
            rss_bytes = int(m2.group(1))
    return proc.returncode, combined, rss_bytes


def parse_bench_lines(text: str) -> tuple[list[dict], list[dict]]:
    loads = []
    runs = []
    for ln in text.splitlines():
        if ln.startswith("BENCH_LOAD "):
            rec = {}
            for tok in ln.split()[1:]:
                k, _, v = tok.partition("=")
                try:
                    rec[k] = int(v)
                except ValueError:
                    rec[k] = v
            loads.append(rec)
        elif ln.startswith("BENCH "):
            rec = {}
            for tok in ln.split()[1:]:
                k, _, v = tok.partition("=")
                if k in ("engine", "cfg", "prompt", "ids"):
                    rec[k] = v
                else:
                    rec[k] = int(v)
            runs.append(rec)
    return loads, runs


def pick_stage2_threads(stage1_rows: list[dict], cfg_key: str) -> list[int]:
    """Select matched 10 threads plus best Stage 1 W3 prefill / CARD prefill / decode threads (deduplicated)."""
    nts = {10}
    by_prompt: dict[str, list[tuple[float, float, int]]] = {}
    for nt in THREADS:
        for pr in ("W3", "CARD"):
            sub = [r for r in stage1_rows if r["nt"] == nt and r["prompt"] == pr]
            if sub:
                pf_med = median([r["prefill_us"] for r in sub])
                dc_med = median([r["decode_fwd_us"] for r in sub])
                by_prompt.setdefault(pr, []).append((pf_med, dc_med, nt))
    for pr, entries in by_prompt.items():
        best_pf_nt = min(entries, key=lambda x: x[0])[2]
        best_dc_nt = min(entries, key=lambda x: x[1])[2]
        nts.add(best_pf_nt)
        nts.add(best_dc_nt)
    return sorted(nts)


def capture_host_snapshot(path: Path) -> None:
    script = (
        'date -u +"%Y-%m-%dT%H:%M:%SZ"; '
        'uptime; sysctl vm.swapusage; memory_pressure | tail -n 12; vm_stat; '
        'pmset -g batt; ps aux | grep -E "llama|gforth|forth" | grep -v grep || true'
    )
    res = subprocess.run(["sh", "-c", script], cwd=ROOT, capture_output=True, text=True)
    path.write_text(res.stdout + res.stderr, encoding="utf-8")


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    model_path = fb_config.require_qwen27b()
    gforth_fast = fb_config.resolve_gforth(fast=True)
    if not LLAMA_BIN.is_file():
        raise FileNotFoundError(f"Missing {LLAMA_BIN}; compile llama-bench-011a first")

    pid_dir = bench_pids.pid_dir_for("011a", ROOT)
    tracker = bench_pids.OwnedProcessTracker(pid_dir, task="cpu-bench-011a")
    tracker.record_own()

    stage1_log_lines: list[str] = []
    stage2_log_lines: list[str] = []
    results: dict = {
        "assignment": "011A",
        "model_path_env": "FORTHBRAIN_QWEN38_27B / FORTHBRAIN_MODELS_DIR",
        "model_filename": model_path.name,
        "threads_tested": THREADS,
        "stage1": {},
        "stage2": {},
        "selected_stage2_threads": {},
        "load_timings": [],
        "raw_samples": [],
    }

    base_env = fb_config.default_env(cache_dir=ROOT / "build" / "gforth-cache", portable_core=False)
    base_env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    base_env["BENCH_MODEL"] = str(model_path)
    base_env["BENCH_CTX"] = "4096"
    base_env["BENCH_BATCH"] = "8"
    base_env["BENCH_WARMUP"] = "1"

    def run_fb(stage_name: str, reps: int, nts: list[int], log_acc: list[str]) -> tuple[list[dict], dict[int, int | None]]:
        all_rows: list[dict] = []
        rss_map: dict[int, int | None] = {}
        for nt in nts:
            env = dict(base_env)
            env["BENCH_WORKERS"] = str(nt)
            env["BENCH_REPS"] = str(reps)
            rc, out, rss = run_tracked(
                tracker, [gforth_fast, str(FB_PROBE)], env, f"fb-{stage_name}-nt{nt}", timeout=900
            )
            log_acc.append(f"=== FORTHBRAIN {stage_name} nt={nt} rc={rc} max_rss={rss} ===\n{out}")
            if rc != 0:
                raise RuntimeError(f"FORTHBrain {stage_name} nt={nt} failed (rc={rc}):\n{out[-1500:]}")
            loads, rows = parse_bench_lines(out)
            results["load_timings"].extend(loads)
            all_rows.extend(rows)
            rss_map[nt] = rss
        return all_rows, rss_map

    def run_llama(stage_name: str, repack: int, reps: int, nts: list[int], log_acc: list[str]) -> tuple[list[dict], int | None]:
        cmd = [str(LLAMA_BIN), str(model_path), "4096", str(repack), "1", str(reps)] + [str(n) for n in nts]
        rc, out, rss = run_tracked(
            tracker, cmd, dict(os.environ), f"llama-r{repack}-{stage_name}", timeout=1800
        )
        log_acc.append(f"=== LLAMA repack={repack} {stage_name} nts={nts} rc={rc} max_rss={rss} ===\n{out}")
        if rc != 0:
            raise RuntimeError(f"llama.cpp repack={repack} {stage_name} failed (rc={rc}):\n{out[-1500:]}")
        loads, rows = parse_bench_lines(out)
        results["load_timings"].extend(loads)
        return rows, rss

    try:
        # Phase 1 & 2: FORTHBrain FIRST (no 55.8 GB compressor pollution)
        print("[011A] Stage 1 FORTHBrain (threads 8,10,12,16; reps=2)...", flush=True)
        fb_s1, fb_s1_rss = run_fb("stage1", 2, THREADS, stage1_log_lines)
        fb_s2_nts = pick_stage2_threads(fb_s1, "forthbrain_r002_elem_native")
        results["selected_stage2_threads"]["forthbrain_r002_elem_native"] = fb_s2_nts
        print(f"[011A] Stage 2 FORTHBrain (threads {fb_s2_nts}; reps=5)...", flush=True)
        fb_s2, fb_s2_rss = run_fb("stage2", 5, fb_s2_nts, stage2_log_lines)

        # Phase 3: llama.cpp repack=0 BEFORE repack=1
        print("[011A] Stage 1 llama.cpp repack=0 (threads 8,10,12,16; reps=2)...", flush=True)
        l0_s1, l0_s1_rss = run_llama("stage1", 0, 2, THREADS, stage1_log_lines)
        l0_s2_nts = pick_stage2_threads(l0_s1, "llama_cpp_repack0")
        results["selected_stage2_threads"]["llama_cpp_repack0"] = l0_s2_nts
        print(f"[011A] Stage 2 llama.cpp repack=0 (threads {l0_s2_nts}; reps=5)...", flush=True)
        l0_s2, l0_s2_rss = run_llama("stage2", 0, 5, l0_s2_nts, stage2_log_lines)

        # Phase 4: llama.cpp repack=1 (55.8 GiB RSS) LAST
        print("[011A] Stage 1 llama.cpp repack=1 (threads 8,10,12,16; reps=2)...", flush=True)
        l1_s1, l1_s1_rss = run_llama("stage1", 1, 2, THREADS, stage1_log_lines)
        l1_s2_nts = pick_stage2_threads(l1_s1, "llama_cpp_repack1")
        results["selected_stage2_threads"]["llama_cpp_repack1"] = l1_s2_nts
        print(f"[011A] Stage 2 llama.cpp repack=1 (threads {l1_s2_nts}; reps=5)...", flush=True)
        l1_s2, l1_s2_rss = run_llama("stage2", 1, 5, l1_s2_nts, stage2_log_lines)
    finally:
        (LOG_DIR / "cpu-bench-stage1.log").write_text("\n".join(stage1_log_lines), encoding="utf-8")
        (LOG_DIR / "cpu-bench-stage2.log").write_text("\n".join(stage2_log_lines), encoding="utf-8")
        capture_host_snapshot(LOG_DIR / "host-state-bench-post.txt")

    def bucket_stage(rows: list[dict], rss_lookup) -> dict:
        out = {}
        for nt in sorted({r["nt"] for r in rows}):
            nt_key = str(nt)
            out[nt_key] = {}
            for pr in ("W3", "CARD"):
                sub = [r for r in rows if r["nt"] == nt and r["prompt"] == pr]
                if sub:
                    rss_val = rss_lookup[nt] if isinstance(rss_lookup, dict) else rss_lookup
                    out[nt_key][pr] = summarize_group(sub, rss_val)
        return out

    results["stage1"]["forthbrain_r002_elem_native"] = bucket_stage(fb_s1, fb_s1_rss)
    results["stage1"]["llama_cpp_repack0"] = bucket_stage(l0_s1, l0_s1_rss)
    results["stage1"]["llama_cpp_repack1"] = bucket_stage(l1_s1, l1_s1_rss)

    results["stage2"]["forthbrain_r002_elem_native"] = bucket_stage(fb_s2, fb_s2_rss)
    results["stage2"]["llama_cpp_repack0"] = bucket_stage(l0_s2, l0_s2_rss)
    results["stage2"]["llama_cpp_repack1"] = bucket_stage(l1_s2, l1_s2_rss)

    for tag, rows in (
        ("stage1_fb", fb_s1), ("stage2_fb", fb_s2),
        ("stage1_l0", l0_s1), ("stage2_l0", l0_s2),
        ("stage1_l1", l1_s1), ("stage2_l1", l1_s2),
    ):
        for r in rows:
            item = dict(r)
            item["stage"] = tag
            results["raw_samples"].append(item)

    all_w3_ids = {r["ids"] for r in results["raw_samples"] if r["prompt"] == "W3"}
    all_card_ids = {r["ids"] for r in results["raw_samples"] if r["prompt"] == "CARD"}
    results["token_sequence_agreement"] = {
        "W3_unique_sequences": sorted(all_w3_ids),
        "W3_all_identical": len(all_w3_ids) == 1,
        "CARD_unique_sequences": sorted(all_card_ids),
        "CARD_all_identical": len(all_card_ids) == 1,
    }

    (OUT_DIR / "cpu-thread-sweep-results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print("[011A] Benchmark complete. JSON written to", OUT_DIR / "cpu-thread-sweep-results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
