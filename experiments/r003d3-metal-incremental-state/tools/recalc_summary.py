#!/usr/bin/env python3
"""Independently recalculate R003.D.3 five-turn conversation metrics from raw logs."""
from __future__ import annotations
import json
from pathlib import Path
import re
import statistics

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"


def parse_stats_line(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def parse_rss_bytes(log_text: str) -> int:
    m = re.search(r"^\s*(\d+)\s+maximum resident set size\s*$", log_text, re.MULTILINE)
    if not m:
        raise ValueError("missing maximum resident set size in log")
    return int(m.group(1))


def main() -> int:
    manifest = json.loads((EVIDENCE / "bench-manifest.json").read_text())
    by_cfg: dict[str, list[dict]] = {}
    for entry in manifest["runs"]:
        cfg = entry["config"]
        jrec = json.loads((EXP / entry["json"]).read_text())
        log_text = (EXP / entry["log"]).read_text()
        rss_bytes = parse_rss_bytes(log_text)
        # Stats lines include warm-up (index 0), then turns 1..7 (indices 1..7)
        stats_raw = [parse_stats_line(ln) for ln in log_text.splitlines() if ln.startswith("[stats]")]
        assert len(stats_raw) == 8, f"expected 8 [stats] lines in {entry['log']}, got {len(stats_raw)}"
        turn_stats = stats_raw[1:]  # skip warm-up
        turns = []
        for idx, (jt, st) in enumerate(zip(jrec["turns"], turn_stats)):
            prompt = int(st["prompt"])
            reused = int(st["reused"])
            new_tok = int(st["new"])
            assert prompt == reused + new_tok, f"accounting mismatch in {entry['log']} turn {idx+1}"
            gen = int(st["gen"])
            prefill_ms = float(st["prefill_ms"])
            ttft_ms = float(st["ttft_ms"])
            total_ms = float(st["total_ms"])
            decode_tps = float(st["decode_tps"])
            turns.append({
                "label": jt["label"],
                "prompt_tokens": prompt,
                "reused_tokens": reused,
                "new_prompt_tokens": new_tok,
                "replay_reason": st["replay"],
                "eff_batch": int(st["batch"]),
                "prefill_ms": prefill_ms,
                "ttft_ms": ttft_ms,
                "decode_tps": decode_tps,
                "engine_total_ms": total_ms,
                "client_ttfc_ms": jt["client_ttfc_ms"],
                "client_wall_ms": jt["client_wall_ms"],
                "gen_tokens": gen,
                "content": jt["content"],
                "gpu_req_q8_calls": int(st.get("gpu_req_q8_calls", "0")),
                "gpu_req_gemm": int(st.get("gpu_req_gemm", "0")),
                "gpu_req_gemv": int(st.get("gpu_req_gemv", "0")),
                "gpu_req_tok_proj": int(st.get("gpu_req_tok_proj", "0")),
                "gpu_req_dispatches": int(st.get("gpu_req_dispatches", "0")),
                "gpu_req_cmd_buffers": int(st.get("gpu_req_cmd_buffers", "0")),
                "gpu_req_sync_waits": int(st.get("gpu_req_sync_waits", "0")),
                "gpu_req_exec_ms": float(st.get("gpu_req_exec_ms", "0")),
                "gpu_req_wait_ms": float(st.get("gpu_req_wait_ms", "0")),
            })
        conv5 = turns[:5]
        by_cfg.setdefault(cfg, []).append({
            "rep": entry["rep"],
            "peak_rss_mib": rss_bytes / (1024.0 * 1024.0),
            "conv5_prompt_tokens": sum(t["prompt_tokens"] for t in conv5),
            "conv5_reused_tokens": sum(t["reused_tokens"] for t in conv5),
            "conv5_new_tokens": sum(t["new_prompt_tokens"] for t in conv5),
            "conv5_prefill_ms": sum(t["prefill_ms"] for t in conv5),
            "conv5_engine_total_ms": sum(t["engine_total_ms"] for t in conv5),
            "conv5_client_wall_ms": sum(t["client_wall_ms"] for t in conv5),
            "conv5_gpu_proj": sum(t["gpu_req_q8_calls"] for t in conv5),
            "conv5_gpu_dispatches": sum(t["gpu_req_dispatches"] for t in conv5),
            "conv5_gpu_cmd_buffers": sum(t["gpu_req_cmd_buffers"] for t in conv5),
            "conv5_gpu_sync_waits": sum(t["gpu_req_sync_waits"] for t in conv5),
            "conv5_gpu_exec_ms": sum(t["gpu_req_exec_ms"] for t in conv5),
            "conv5_gpu_wait_ms": sum(t["gpu_req_wait_ms"] for t in conv5),
            "turns": turns,
        })

    # Verify identical outputs across all 3 configs on every turn
    ref_cfg = "native-r002-reuse-on"
    ref_contents = [t["content"] for t in by_cfg[ref_cfg][0]["turns"]]
    output_equality = {}
    summary = {}
    for cfg, reps in by_cfg.items():
        for r in reps:
            got = [t["content"] for t in r["turns"]]
            output_equality[f"{cfg}_r{r['rep']}"] = (got == ref_contents)
        per_turn = []
        for idx in range(7):
            ts = [r["turns"][idx] for r in reps]
            per_turn.append({
                "label": ts[0]["label"],
                "prompt_tokens": ts[0]["prompt_tokens"],
                "reused_tokens": ts[0]["reused_tokens"],
                "new_prompt_tokens": ts[0]["new_prompt_tokens"],
                "replay_reason": ts[0]["replay_reason"],
                "eff_batch": ts[0]["eff_batch"],
                "prefill_ms": round(statistics.median(t["prefill_ms"] for t in ts), 2),
                "ttft_ms": round(statistics.median(t["ttft_ms"] for t in ts), 2),
                "decode_tps": round(statistics.median(t["decode_tps"] for t in ts), 2),
                "engine_total_ms": round(statistics.median(t["engine_total_ms"] for t in ts), 2),
                "client_ttfc_ms": round(statistics.median(t["client_ttfc_ms"] for t in ts), 2),
                "client_wall_ms": round(statistics.median(t["client_wall_ms"] for t in ts), 2),
                "gen_tokens": ts[0]["gen_tokens"],
                "gpu_req_q8_calls": ts[0]["gpu_req_q8_calls"],
                "gpu_req_cmd_buffers": ts[0]["gpu_req_cmd_buffers"],
                "gpu_req_sync_waits": ts[0]["gpu_req_sync_waits"],
            })
        summary[cfg] = {
            "reps": len(reps),
            "peak_rss_mib": round(statistics.median(r["peak_rss_mib"] for r in reps), 1),
            "conv5_prompt_tokens": reps[0]["conv5_prompt_tokens"],
            "conv5_reused_tokens": reps[0]["conv5_reused_tokens"],
            "conv5_new_tokens": reps[0]["conv5_new_tokens"],
            "conv5_reuse_pct": round(100.0 * reps[0]["conv5_reused_tokens"] / reps[0]["conv5_prompt_tokens"], 2),
            "conv5_prefill_ms": round(statistics.median(r["conv5_prefill_ms"] for r in reps), 2),
            "conv5_engine_total_ms": round(statistics.median(r["conv5_engine_total_ms"] for r in reps), 2),
            "conv5_client_wall_ms": round(statistics.median(r["conv5_client_wall_ms"] for r in reps), 2),
            "conv5_gpu_proj": reps[0]["conv5_gpu_proj"],
            "conv5_gpu_dispatches": reps[0]["conv5_gpu_dispatches"],
            "conv5_gpu_cmd_buffers": reps[0]["conv5_gpu_cmd_buffers"],
            "conv5_gpu_sync_waits": reps[0]["conv5_gpu_sync_waits"],
            "conv5_gpu_exec_ms": round(statistics.median(r["conv5_gpu_exec_ms"] for r in reps), 2),
            "conv5_gpu_wait_ms": round(statistics.median(r["conv5_gpu_wait_ms"] for r in reps), 2),
            "turns": per_turn,
        }

    m_off = summary["metal-b16-reuse-off"]
    m_on = summary["metal-b16-reuse-on"]
    speedups = {
        "metal_conv5_prefill_speedup": round(m_off["conv5_prefill_ms"] / m_on["conv5_prefill_ms"], 3),
        "metal_conv5_engine_total_speedup": round(m_off["conv5_engine_total_ms"] / m_on["conv5_engine_total_ms"], 3),
        "metal_conv5_client_wall_speedup": round(m_off["conv5_client_wall_ms"] / m_on["conv5_client_wall_ms"], 3),
        "metal_t5_ttft_speedup": round(m_off["turns"][4]["ttft_ms"] / m_on["turns"][4]["ttft_ms"], 3),
        "metal_t5_client_ttfc_speedup": round(m_off["turns"][4]["client_ttfc_ms"] / m_on["turns"][4]["client_ttfc_ms"], 3),
        "metal_gpu_proj_reduction_pct": round(100.0 * (1.0 - m_on["conv5_gpu_proj"] / m_off["conv5_gpu_proj"]), 2),
        "metal_gpu_cmd_reduction_pct": round(100.0 * (1.0 - m_on["conv5_gpu_cmd_buffers"] / m_off["conv5_gpu_cmd_buffers"]), 2),
    }

    out = {
        "summary": summary,
        "speedups": speedups,
        "output_equality": output_equality,
        "all_outputs_identical": all(output_equality.values()),
    }
    (EVIDENCE / "performance-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"speedups": speedups, "all_outputs_identical": out["all_outputs_identical"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
