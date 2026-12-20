#!/usr/bin/env python3
"""Independently recalculate R003.D.2 medians from archived raw benchmark logs."""
from __future__ import annotations
import json
from pathlib import Path
import re
import statistics

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"


def parse_log(path: Path) -> dict:
    text = path.read_text()
    meas = {}
    for line in text.splitlines():
        if line.startswith("R003_MEASURE "):
            kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
            run_id = int(kv["run"])
            meas[run_id] = kv
    rss_m = re.search(r"(\d+)\s+maximum resident set size", text)
    peak_rss_mib = (int(rss_m.group(1)) / (1024 * 1024)) if rss_m else 0.0
    ids_m = re.findall(r"^ids=([0-9,]+)$", text, re.MULTILINE)
    return {"runs": meas, "peak_rss_mib": peak_rss_mib, "ids": ids_m}


def main() -> int:
    manifest = json.loads((EVIDENCE / "bench-manifest.json").read_text())
    grouped: dict[str, dict[str, list[dict]]] = {}
    token_counts: dict[str, int] = {}

    for ent in manifest["entries"]:
        p = ent["prompt"]
        c = ent["config"]
        parsed = parse_log(EXP / ent["log"])
        r0 = parsed["runs"][0]  # warmup run 0 (counters are cumulative per process)
        w = parsed["runs"][1]   # warm measured run 1
        pt = int(w["prompt_tokens"])
        gen = int(w["generated"])
        prefill_us = int(w["prefill_us"])
        decode_us = int(w["decode_us"])
        ttft_us = int(w["ttft_us"])
        total_us = int(w["total_us"])
        committed_gen = max(0, gen - 1)
        token_counts[p] = pt
        delta = lambda k: int(w[k]) - int(r0[k])
        # Verify zero skipped projections for Metal configs (delta for warm run 1)
        if w["backend"] == "metal":
            expected_tokp = 93 * (pt + committed_gen)
            actual_tokp = delta("tok_projections")
            assert actual_tokp == expected_tokp, (
                f"{ent['log']}: delta tok_projections={actual_tokp} != expected {expected_tokp}"
            )
        row = {
            "prompt_tokens": pt,
            "generated": gen,
            "prefill_tps": pt * 1e6 / prefill_us,
            "prefill_ms": prefill_us / 1000.0,
            "ttft_ms": ttft_us / 1000.0,
            "decode_tps": (committed_gen * 1e6 / decode_us) if committed_gen and decode_us else 0.0,
            "decode_ms": decode_us / 1000.0,
            "total_ms": total_us / 1000.0,
            "peak_rss_mib": parsed["peak_rss_mib"],
            "req_batch": int(w["req_batch"]),
            "eff_batch": int(w["eff_batch"]),
            "batch_fb": w["batch_fb"],
            "gemv_calls": delta("gemv_calls"),
            "gemm_calls": delta("gemm_calls"),
            "tok_projections": delta("tok_projections"),
            "projections": delta("projections"),
            "dispatches": delta("dispatches"),
            "cmd_buffers": delta("cmd_buffers"),
            "sync_waits": delta("sync_waits"),
            "grouped_cmds": delta("grouped_cmds"),
            "overlapped_cmds": delta("overlapped_cmds"),
            "input_uploads": delta("input_uploads"),
            "gpu_exec_ms": delta("gpu_exec_us") / 1000.0,
            "gpu_command_ms": delta("gpu_command_us") / 1000.0,
            "gpu_wait_ms": delta("gpu_wait_us") / 1000.0,
            "ids": parsed["ids"][-1] if parsed["ids"] else "",
        }
        grouped.setdefault(p, {}).setdefault(c, []).append(row)

    summary = {"model": manifest["model"], "context": manifest["context"], "token_counts": token_counts, "prompts": {}}
    for p, cfgs in grouped.items():
        # Verify all configs produced identical token sequences on this prompt
        all_ids = {r["ids"] for rows in cfgs.values() for r in rows}
        ids_agree = len(all_ids) == 1
        p_out = {"prompt_tokens": token_counts[p], "all_configs_same_ids": ids_agree, "configs": {}}
        for c, rows in cfgs.items():
            med = {k: statistics.median(r[k] for r in rows) for k in (
                "prefill_tps", "prefill_ms", "ttft_ms", "decode_tps", "decode_ms",
                "total_ms", "peak_rss_mib", "gpu_exec_ms", "gpu_command_ms", "gpu_wait_ms",
            )}
            exact_fields = {k: rows[0][k] for k in (
                "req_batch", "eff_batch", "batch_fb", "gemv_calls", "gemm_calls",
                "tok_projections", "projections", "dispatches", "cmd_buffers",
                "sync_waits", "grouped_cmds", "overlapped_cmds", "input_uploads",
            )}
            p_out["configs"][c] = {**exact_fields, **med, "reps": len(rows)}
        # Compute speedups vs metal-grouped-seq
        seq = p_out["configs"]["metal-grouped-seq"]
        for c in ("metal-grouped-b8", "metal-grouped-b16"):
            cur = p_out["configs"][c]
            cur["prefill_speedup_vs_seq"] = round(cur["prefill_tps"] / seq["prefill_tps"], 3)
            cur["total_speedup_vs_seq"] = round(seq["total_ms"] / cur["total_ms"], 3)
            cur["cmd_buffer_reduction_pct_vs_seq"] = round(
                100.0 * (seq["cmd_buffers"] - cur["cmd_buffers"]) / seq["cmd_buffers"], 2
            )
        summary["prompts"][p] = p_out

        print(f"\n=== {p} (prompt_tokens={token_counts[p]}, all_ids_agree={ids_agree}) ===")
        for c in ("native-r002", "metal-grouped-seq", "metal-grouped-b8", "metal-grouped-b16"):
            d = p_out["configs"][c]
            sp = f" ({d.get('prefill_speedup_vs_seq', 1.0):.2f}x seq)" if "prefill_speedup_vs_seq" in d else ""
            print(f"  {c:18s} prefill={d['prefill_tps']:6.2f} tok/s{sp:12s} ttft={d['ttft_ms']:7.2f}ms "
                  f"dec={d['decode_tps']:5.2f} tok/s tot={d['total_ms']:7.2f}ms "
                  f"eff={d['eff_batch']:2d} cmd={d['cmd_buffers']:5d} gemm={d['gemm_calls']:4d} "
                  f"gpu_exec={d['gpu_exec_ms']:6.1f}ms rss={d['peak_rss_mib']:6.1f}MiB")

    (EVIDENCE / "performance-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())